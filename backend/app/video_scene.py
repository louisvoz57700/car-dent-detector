"""
DentContext AI - Analyse de « scène » pendant le suivi vidéo des bosses.

Branché dans la boucle de video_tracker.py, il apporte :
  1. PANORAMA : reconstruction de la partie filmée (module panorama.py), avec les tags ArUco et les
     bosses suivies comme points d'ancrage collés à la tôle.
  2. RÉIDENTIFICATION GLOBALE : chaque bosse est projetée sur le panorama. Une bosse fixe sur la
     carrosserie garde la même position panorama même si elle sort du champ puis revient longtemps
     après → les identifiants différents d'une même bosse sont fusionnés (comptage unique fiable).
  3. PIÈCES DE CARROSSERIE : segmentation toutes les ~0,5 s (vote par bosse) ET sur le panorama
     (vue large = contexte que les gros plans n'ont pas). Cohérence gauche/droite sur toute la vidéo.
  4. QUALITÉ : dispersion des positions panorama d'une même bosse → indique si le panorama est
     aligné sur la tôle (fiable) ou sur le décor (à ne pas utiliser pour les positions).
"""

from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .car_parts import CAR_PARTS_METADATA, NAME_TO_META, NON_PANEL_KEYS, _swap_side, get_car_parts_segmenter
from .panorama import PanoramaBuilder

PARTS_EVERY_N_FRAMES = 15        # segmentation des pièces ~2 fois par seconde à 30 FPS
PANO_VOTE_WEIGHT = 2.0           # la vue panoramique (plus de contexte) compte double


class VideoSceneAnalyzer:
    def __init__(self, frame_w: int, frame_h: int, enable_panorama: bool = True, enable_parts: bool = True):
        self.w, self.h = frame_w, frame_h
        self.pb = PanoramaBuilder(frame_w, frame_h) if enable_panorama else None
        self.segmenter = get_car_parts_segmenter() if enable_parts else None
        if self.segmenter is not None and not self.segmenter.model_loaded:
            self.segmenter = None
        self.samples: Dict[int, List[Tuple[int, List[int]]]] = defaultdict(list)   # track → [(frame, box)]
        self.part_votes: Dict[int, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
        self.side_votes = {"left_": 0.0, "right_": 0.0}
        self.body_mask: Optional[np.ndarray] = None
        self.parts_runs = 0
        self.errors: List[str] = []

    # ------------------------------------------------------------------ pendant la vidéo
    def observe(self, frame: np.ndarray, frame_idx: int, boxes_data: List[Dict[str, Any]],
                aruco_tags: List[Dict[str, Any]]):
        for b in boxes_data:
            self.samples[b["track_id"]].append((frame_idx, list(b["box"])))

        if self.segmenter is not None and (frame_idx % PARTS_EVERY_N_FRAMES == 1):
            try:
                parts = self.segmenter.predict_parts(frame, conf=0.25, side_consistency=True)
                self.parts_runs += 1
                if parts:
                    self.body_mask = self.segmenter.body_mask(parts, self.h, self.w)
                    for p in parts:
                        for side in self.side_votes:
                            if p.class_name.startswith(side):
                                self.side_votes[side] += p.confidence
                    if boxes_data:
                        lm = self.segmenter.label_map(parts, self.h, self.w)
                        for b in boxes_data:
                            part, score = self.segmenter.part_for_box(b["box"], parts, lm)
                            if part is not None and score > 0:
                                self.part_votes[b["track_id"]][part.class_name] += score
                else:
                    self.body_mask = None
            except Exception as e:
                self.errors.append(f"parts: {e}")
                self.segmenter = None

        if self.pb is not None:
            anchors = [(f"tag{t['tag_id']}_c{j}", c[0], c[1])
                       for t in aruco_tags for j, c in enumerate(t.get("corners", []))]
            anchors += [(f"dent{b['track_id']}", (b["box"][0] + b["box"][2]) / 2.0, (b["box"][1] + b["box"][3]) / 2.0)
                        for b in boxes_data]
            try:
                self.pb.add_frame(frame, frame_idx, body_mask=self.body_mask, anchors=anchors)
            except Exception as e:
                self.errors.append(f"panorama: {e}")
                self.pb = None

    # ------------------------------------------------------------------ après la vidéo
    def _project_tracks(self) -> Dict[int, Dict[str, Any]]:
        """Position panorama de chaque track = médiane des centres projetés (robuste au bruit)."""
        out = {}
        for tid, samples in self.samples.items():
            centers, sizes, boxes = [], [], []
            for fidx, box in samples:
                pb = self.pb.project_box(fidx, box)
                if pb is None:
                    continue
                centers.append(((pb[0] + pb[2]) / 2.0, (pb[1] + pb[3]) / 2.0))
                sizes.append(max(pb[2] - pb[0], pb[3] - pb[1]))
                boxes.append(pb)
            if len(centers) < 2:
                continue
            c = np.array(centers)
            med = np.median(c, axis=0)
            spread = float(np.median(np.linalg.norm(c - med, axis=1)))
            size = float(np.median(sizes))
            bx = np.median(np.array(boxes), axis=0)
            # Boîte centrée sur la position médiane, de taille médiane
            hw, hh = (bx[2] - bx[0]) / 2.0, (bx[3] - bx[1]) / 2.0
            out[tid] = {
                "center": (float(med[0]), float(med[1])),
                "box": [float(med[0] - hw), float(med[1] - hh), float(med[0] + hw), float(med[1] + hh)],
                "size": size,
                "spread": spread,
                "frames": (samples[0][0], samples[-1][0]),
                "n": len(centers),
            }
        return out

    @staticmethod
    def _quality(proj: Dict[int, Dict[str, Any]]) -> Tuple[str, Optional[float]]:
        if not proj:
            return "inconnue", None
        ratios = [p["spread"] / max(8.0, p["size"]) for p in proj.values() if p["n"] >= 5]
        if not ratios:
            return "inconnue", None
        r = float(np.median(ratios))
        if r < 0.35:
            return "bonne", r
        if r < 1.0:
            return "moyenne", r
        return "faible", r

    @staticmethod
    def global_merge_groups(proj: Dict[int, Dict[str, Any]], max_overlap_frames: int = 5,
                            dist_ratio: float = 0.6) -> Dict[int, int]:
        """
        Regroupe les tracks d'une même bosse physique revue plusieurs fois.
        Affectation gloutonne par ordre d'apparition (pas de chaînage A~B~C) : un track rejoint un
        groupe seulement si
          • il est proche du CENTRE du groupe (pas d'un membre isolé), et
          • aucun membre du groupe n'était visible en même temps que lui (sinon ce sont 2 bosses).
        Retourne track → identifiant représentant du groupe.
        """
        ids = sorted(proj, key=lambda t: proj[t]["frames"][0])
        groups: List[Dict[str, Any]] = []
        out: Dict[int, int] = {}
        for t in ids:
            p = proj[t]
            best, best_d = None, None
            for g in groups:
                if any(min(p["frames"][1], proj[m]["frames"][1]) - max(p["frames"][0], proj[m]["frames"][0])
                       > max_overlap_frames for m in g["members"]):
                    continue
                d = float(np.hypot(p["center"][0] - g["cx"], p["center"][1] - g["cy"]))
                tol = dist_ratio * max(p["size"], g["size"]) + 0.5 * (p["spread"] + g["spread"])
                if d <= tol and (best_d is None or d < best_d):
                    best, best_d = g, d
            if best is None:
                groups.append({"rep": t, "members": [t], "cx": p["center"][0], "cy": p["center"][1],
                               "size": p["size"], "spread": p["spread"], "w": float(p["n"])})
                out[t] = t
            else:
                w0, w1 = best["w"], float(p["n"])
                best["cx"] = (best["cx"] * w0 + p["center"][0] * w1) / (w0 + w1)
                best["cy"] = (best["cy"] * w0 + p["center"][1] * w1) / (w0 + w1)
                best["size"] = (best["size"] * w0 + p["size"] * w1) / (w0 + w1)
                best["spread"] = max(best["spread"], p["spread"])
                best["w"] = w0 + w1
                best["members"].append(t)
                out[t] = best["rep"]
        return out

    def finalize(self, session_dir) -> Dict[str, Any]:
        result: Dict[str, Any] = {"panorama": None, "projections": {}, "merge_map": {}, "quality": "inconnue",
                                  "quality_ratio": None, "parts_runs": self.parts_runs, "errors": self.errors}
        pano = None
        if self.pb is not None:
            try:
                pano = self.pb.finalize()
            except Exception as e:
                self.errors.append(f"panorama finalize: {e}")
                pano = None
        pano_parts, pano_lm = [], None
        if pano is not None:
            proj = self._project_tracks()
            quality, ratio = self._quality(proj)
            result.update({"projections": proj, "quality": quality, "quality_ratio": ratio})
            if quality in ("bonne", "moyenne"):
                result["merge_map"] = self.global_merge_groups(proj)
            img = pano["image"]
            if self.segmenter is not None:
                try:
                    pano_parts = self.segmenter.predict_parts(img, conf=0.25, side_consistency=True)
                    pano_lm = self.segmenter.label_map(pano_parts, img.shape[0], img.shape[1]) if pano_parts else None
                    for p in pano_parts:
                        for side in self.side_votes:
                            if p.class_name.startswith(side):
                                self.side_votes[side] += PANO_VOTE_WEIGHT * p.confidence
                except Exception as e:
                    self.errors.append(f"parts panorama: {e}")
            # Votes de pièce depuis le panorama (seulement si les positions sont fiables)
            if pano_lm is not None and quality in ("bonne", "moyenne"):
                for tid, pr in proj.items():
                    part, score = self.segmenter.part_for_box(pr["box"], pano_parts, pano_lm)
                    if part is not None and score > 0:
                        self.part_votes[tid][part.class_name] += PANO_VOTE_WEIGHT * score
            cv2.imwrite(str(session_dir / "panorama.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            result["panorama"] = {k: v for k, v in pano.items() if k != "image"}
            result["panorama"]["url_name"] = "panorama.jpg"
            result["pano_parts"] = pano_parts
            result["pano_image"] = img
        return result

    def dominant_side(self) -> Optional[str]:
        tot = self.side_votes["left_"] + self.side_votes["right_"]
        if tot <= 0:
            return None
        major = max(self.side_votes, key=self.side_votes.get)
        return major if self.side_votes[major] / tot >= 0.65 else None

    def part_for_tracks(self, track_ids: List[int]) -> Optional[Dict[str, Any]]:
        """Pièce majoritaire pour une bosse (somme des votes de tous ses tracks fusionnés)."""
        votes: Dict[str, float] = defaultdict(float)
        side = self.dominant_side()
        for t in track_ids:
            for key, v in self.part_votes.get(t, {}).items():
                # Cohérence gauche/droite sur toute la vidéo
                if side and (key.startswith("left_") or key.startswith("right_")) and not key.startswith(side):
                    key = _swap_side(key)
                votes[key] += v
        total = sum(votes.values())
        # Trop peu d'observations solides (bosse vue brièvement, pièces non reconnues) : on ne devine pas
        if not votes or total < 0.3:
            return None
        key = max(votes, key=votes.get)
        meta = NAME_TO_META.get(key)
        if meta is None:
            return None
        return {"part_name": key, "part_name_fr": meta["name_fr"], "part_icon": meta["icon"],
                "part_confidence": round(votes[key] / total, 2) if total else None,
                "part_is_panel": key not in NON_PANEL_KEYS}


def draw_panorama_annotations(img: np.ndarray, dents: List[Dict[str, Any]], parts: list) -> np.ndarray:
    """Panorama annoté : contours des pièces + chaque bosse unique numérotée à sa position."""
    out = img.copy()
    overlay = img.copy()
    for p in parts or []:
        meta = CAR_PARTS_METADATA.get(p.class_id, {"color_bgr": (248, 189, 56)})
        if p.polygon and len(p.polygon) >= 3:
            pts = np.array(p.polygon, dtype=np.int32)
            cv2.fillPoly(overlay, [pts], meta["color_bgr"])
    cv2.addWeighted(overlay, 0.18, out, 0.82, 0, out)
    for p in parts or []:
        meta = CAR_PARTS_METADATA.get(p.class_id, {"color_bgr": (248, 189, 56)})
        if p.polygon and len(p.polygon) >= 3:
            pts = np.array(p.polygon, dtype=np.int32)
            cv2.polylines(out, [pts], True, meta["color_bgr"], 2, cv2.LINE_AA)
            cx, cy = int((p.box.x1 + p.box.x2) / 2), int((p.box.y1 + p.box.y2) / 2)
            cv2.putText(out, p.name_fr, (cx - 60, cy), cv2.FONT_HERSHEY_DUPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    scale = max(1.0, max(img.shape[:2]) / 1200.0)
    placed: List[Tuple[int, int, int, int]] = []      # étiquettes déjà posées (anti-chevauchement)
    # Bosses retenues d'abord, puis douteuses ; les plus grandes en premier
    order = sorted([d for d in dents if d.get("pano_box")],
                   key=lambda d: (bool(d.get("low_confidence")), -(d["pano_box"][2] - d["pano_box"][0])))
    for d in order:
        b = d["pano_box"]
        color = (148, 163, 184) if d.get("low_confidence") else (68, 68, 239)
        x1, y1, x2, y2 = [int(round(v)) for v in b]
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        r = max(int(4 * scale), (max(x2 - x1, y2 - y1)) // 2)
        cv2.circle(out, (cx, cy), r, color, max(2, int(2 * scale)), cv2.LINE_AA)
        label = str(d.get("display_id", d["track_id"]))
        fs = 0.5 * scale
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, fs, 1)
        lx, ly = cx + r + 2, cy - r - 2
        rect = (lx, ly - th - 3, lx + tw + 6, ly + 3)
        if any(not (rect[2] < p[0] or rect[0] > p[2] or rect[3] < p[1] or rect[1] > p[3]) for p in placed):
            continue      # zone dense : le cercle suffit, l'interface interactive donne le numéro au survol
        placed.append(rect)
        cv2.rectangle(out, rect[:2], rect[2:], (15, 23, 42), -1)
        cv2.putText(out, label, (lx + 3, ly), cv2.FONT_HERSHEY_DUPLEX, fs, (255, 255, 255), 1, cv2.LINE_AA)
    return out
