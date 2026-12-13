"""
DentContext AI - Module de Segmentation des Pièces Automobiles (Car Parts Segmentation)
Modèle : car_parts_seg.pt (YOLOv8/v11 Instance Segmentation, 33 classes)

Détecte les éléments de carrosserie (capot, portières, ailes, pavillon, pare-chocs, vitrages...)
et associe spatialement chaque bosse détectée à son élément précis par inclusion géométrique (point-in-polygon).
"""

import os
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from .schemas import BoundingBox, DentDetection, CarPartItem, CarPartSummaryItem


# Dictionnaire officiel des 33 classes du modèle car-parts-segmentation
CAR_PARTS_METADATA: Dict[int, Dict[str, Any]] = {
    0: {"key": "back-bumper", "name_fr": "Pare-chocs arrière", "icon": "🛡️", "color_hex": "#06b6d4", "color_bgr": (212, 182, 6)},
    1: {"key": "back-windshield", "name_fr": "Lunette arrière", "icon": "🪟", "color_hex": "#38bdf8", "color_bgr": (248, 189, 56)},
    2: {"key": "front-bumper", "name_fr": "Pare-chocs avant", "icon": "🛡️", "color_hex": "#10b981", "color_bgr": (129, 185, 16)},
    3: {"key": "grille", "name_fr": "Calandre", "icon": "🏁", "color_hex": "#94a3b8", "color_bgr": (184, 163, 148)},
    4: {"key": "hood", "name_fr": "Capot", "icon": "🚙", "color_hex": "#3b82f6", "color_bgr": (246, 130, 59)},
    5: {"key": "left_back-door", "name_fr": "Portière arrière gauche", "icon": "🚪", "color_hex": "#eab308", "color_bgr": (8, 179, 234)},
    6: {"key": "left_back-wheel", "name_fr": "Roue arrière gauche", "icon": "🛞", "color_hex": "#64748b", "color_bgr": (139, 116, 100)},
    7: {"key": "left_back-window", "name_fr": "Vitre arrière gauche", "icon": "🪟", "color_hex": "#7dd3fc", "color_bgr": (252, 211, 125)},
    8: {"key": "left_fender", "name_fr": "Aile avant gauche", "icon": "🚗", "color_hex": "#6366f1", "color_bgr": (241, 102, 99)},
    9: {"key": "left_front-door", "name_fr": "Portière avant gauche", "icon": "🚪", "color_hex": "#f59e0b", "color_bgr": (11, 158, 245)},
    10: {"key": "left_front-wheel", "name_fr": "Roue avant gauche", "icon": "🛞", "color_hex": "#64748b", "color_bgr": (139, 116, 100)},
    11: {"key": "left_front-window", "name_fr": "Vitre avant gauche", "icon": "🪟", "color_hex": "#7dd3fc", "color_bgr": (252, 211, 125)},
    12: {"key": "left_headlight", "name_fr": "Phare avant gauche", "icon": "💡", "color_hex": "#fde047", "color_bgr": (71, 224, 253)},
    13: {"key": "left_mirror", "name_fr": "Rétroviseur gauche", "icon": "🪞", "color_hex": "#84cc16", "color_bgr": (22, 204, 132)},
    14: {"key": "left_quarter-panel", "name_fr": "Aile arrière gauche", "icon": "🚗", "color_hex": "#8b5cf6", "color_bgr": (246, 92, 139)},
    15: {"key": "left_rocker-panel", "name_fr": "Bas de caisse gauche", "icon": "📏", "color_hex": "#64748b", "color_bgr": (139, 116, 100)},
    16: {"key": "left_tail-light", "name_fr": "Feu arrière gauche", "icon": "🚨", "color_hex": "#ef4444", "color_bgr": (68, 68, 239)},
    17: {"key": "license-plate", "name_fr": "Plaque d'immatriculation", "icon": "🏷️", "color_hex": "#cbd5e1", "color_bgr": (225, 213, 203)},
    18: {"key": "right_back-door", "name_fr": "Portière arrière droite", "icon": "🚪", "color_hex": "#d97706", "color_bgr": (6, 119, 217)},
    19: {"key": "right_back-wheel", "name_fr": "Roue arrière droite", "icon": "🛞", "color_hex": "#64748b", "color_bgr": (139, 116, 100)},
    20: {"key": "right_back-window", "name_fr": "Vitre arrière droite", "icon": "🪟", "color_hex": "#7dd3fc", "color_bgr": (252, 211, 125)},
    21: {"key": "right_fender", "name_fr": "Aile avant droite", "icon": "🚗", "color_hex": "#a855f7", "color_bgr": (247, 85, 168)},
    22: {"key": "right_front-door", "name_fr": "Portière avant droite", "icon": "🚪", "color_hex": "#f97316", "color_bgr": (22, 115, 249)},
    23: {"key": "right_front-wheel", "name_fr": "Roue avant droite", "icon": "🛞", "color_hex": "#64748b", "color_bgr": (139, 116, 100)},
    24: {"key": "right_front-window", "name_fr": "Vitre avant droite", "icon": "🪟", "color_hex": "#7dd3fc", "color_bgr": (252, 211, 125)},
    25: {"key": "right_headlight", "name_fr": "Phare avant droit", "icon": "💡", "color_hex": "#fde047", "color_bgr": (71, 224, 253)},
    26: {"key": "right_mirror", "name_fr": "Rétroviseur droit", "icon": "🪞", "color_hex": "#65a30d", "color_bgr": (13, 163, 101)},
    27: {"key": "right_quarter-panel", "name_fr": "Aile arrière droite", "icon": "🚗", "color_hex": "#a21caf", "color_bgr": (175, 28, 162)},
    28: {"key": "right_rocker-panel", "name_fr": "Bas de caisse droit", "icon": "📏", "color_hex": "#475569", "color_bgr": (105, 85, 71)},
    29: {"key": "right_tail-light", "name_fr": "Feu arrière droit", "icon": "🚨", "color_hex": "#dc2626", "color_bgr": (38, 38, 220)},
    30: {"key": "roof", "name_fr": "Pavillon / Toit", "icon": "🏠", "color_hex": "#ec4899", "color_bgr": (153, 72, 236)},
    31: {"key": "trunk", "name_fr": "Coffre / Hayon", "icon": "🧳", "color_hex": "#f43f5e", "color_bgr": (94, 63, 244)},
    32: {"key": "windshield", "name_fr": "Pare-brise", "icon": "🪟", "color_hex": "#0284c7", "color_bgr": (199, 132, 2)}
}

NAME_TO_META: Dict[str, Dict[str, Any]] = {
    v["key"]: {**v, "class_id": k} for k, v in CAR_PARTS_METADATA.items()
}

# Familles de pièces : une bosse se trouve sur la TÔLE, presque jamais sur une vitre, une roue ou un phare.
GLASS_KEYS = {"back-windshield", "windshield", "left_back-window", "left_front-window", "right_back-window", "right_front-window"}
NON_PANEL_KEYS = GLASS_KEYS | {"left_back-wheel", "left_front-wheel", "right_back-wheel", "right_front-wheel",
                               "left_headlight", "right_headlight", "left_tail-light", "right_tail-light",
                               "license-plate", "grille", "left_mirror", "right_mirror"}
NON_PANEL_WEIGHT = 0.25      # poids d'un pixel « non-tôle » quand on attribue une bosse


def _swap_side(key: str) -> str:
    if key.startswith("left_"):
        return "right_" + key[5:]
    if key.startswith("right_"):
        return "left_" + key[6:]
    return key


_SEGMENTER_SINGLETON: Optional["CarPartsSegmenter"] = None


def get_car_parts_segmenter() -> "CarPartsSegmenter":
    """Instance partagée (photo + vidéo) : le modèle n'est chargé qu'une fois."""
    global _SEGMENTER_SINGLETON
    if _SEGMENTER_SINGLETON is None:
        _SEGMENTER_SINGLETON = CarPartsSegmenter()
    return _SEGMENTER_SINGLETON


class CarPartsSegmenter:
    """Gestionnaire de segmentation et d'assignation spatiale des pièces automobiles."""

    def __init__(self, model_path: Optional[str] = None):
        # Détection du matériel d'accélération
        if torch.backends.mps.is_available():
            self.device = "mps"
        elif torch.cuda.is_available():
            self.device = "cuda"
        else:
            self.device = "cpu"

        if model_path is None:
            candidates = [
                Path(__file__).parent.parent / "models" / "car_parts_seg.pt",
                Path("backend/models/car_parts_seg.pt"),
                Path(__file__).parent.parent.parent / "car_parts_seg.pt",
            ]
            for c in candidates:
                if c.exists():
                    self.model_path = str(c.resolve())
                    break
            else:
                self.model_path = "backend/models/car_parts_seg.pt"
        else:
            self.model_path = model_path

        self.model: Optional[YOLO] = None
        self.model_loaded = False
        self.train_imgsz = 768
        self._load_model()

    def _load_model(self):
        """Charge le modèle de segmentation d'éléments de carrosserie."""
        try:
            if os.path.exists(self.model_path):
                print(f"[CarPartsSegmenter] Chargement de {self.model_path} sur {self.device}...")
                self.model = YOLO(self.model_path, task="segment")
                self.model_loaded = True
                # Résolution d'entraînement du modèle (768 px pour car_parts_seg.pt) : l'utiliser à
                # 1024 px dégradait les résultats (moins de pièces trouvées, confiances plus basses).
                try:
                    ta = (self.model.ckpt or {}).get("train_args", {}) if hasattr(self.model, "ckpt") else {}
                    self.train_imgsz = int(ta.get("imgsz") or 768)
                except Exception:
                    self.train_imgsz = 768
                print(f"[CarPartsSegmenter] Modèle chargé avec succès ({len(self.model.names)} classes).")
            else:
                print(f"[CarPartsSegmenter] Avertissement : {self.model_path} introuvable.")
                self.model_loaded = False
        except Exception as e:
            print(f"[CarPartsSegmenter] Erreur chargement modèle : {e}")
            self.model_loaded = False

    def predict_parts(
        self,
        img_bgr: np.ndarray,
        conf: float = 0.25,
        imgsz: Optional[int] = None,
        tta_fallback: bool = True,
        side_consistency: bool = True,
    ) -> List[CarPartItem]:
        """
        Segmentation des éléments de carrosserie (image OpenCV BGR).
          • résolution d'entraînement du modèle par défaut (768 px) ;
          • si rien n'est trouvé (gros plan…) : 2e passe à une autre échelle avec un seuil plus bas ;
          • cohérence gauche / droite : une photo montre un seul côté de la voiture.
        """
        parts = self._predict_once(img_bgr, conf, imgsz or self.train_imgsz, augment=False)
        if not parts and tta_fallback:
            # 2e passe (le modèle de segmentation ne supporte pas le TTA) : autre échelle, seuil plus bas
            parts = self._predict_once(img_bgr, max(0.15, conf * 0.6), 640, augment=False)
        if side_consistency:
            self.enforce_side_consistency(parts)
        return parts

    def _predict_once(self, img_bgr: np.ndarray, conf: float, imgsz: int, augment: bool) -> List[CarPartItem]:
        if not self.model_loaded or self.model is None:
            return []

        h, w = img_bgr.shape[:2]
        parts: List[CarPartItem] = []

        try:
            results = self.model.predict(
                source=img_bgr,
                conf=conf,
                imgsz=imgsz,
                device=self.device,
                augment=augment,
                retina_masks=True,
                verbose=False
            )

            if len(results) > 0 and results[0].boxes is not None and len(results[0].boxes) > 0:
                r = results[0]
                has_masks = (r.masks is not None and len(r.masks.xy) > 0)

                for i in range(len(r.boxes)):
                    box = r.boxes[i]
                    cls_id = int(box.cls[0].cpu().numpy()) if hasattr(box, "cls") and box.cls is not None else 0
                    conf_val = float(box.conf[0].cpu().numpy()) if hasattr(box, "conf") and box.conf is not None else 0.5
                    coords = box.xyxy[0].cpu().numpy()

                    x1 = max(0.0, min(float(w), float(coords[0])))
                    y1 = max(0.0, min(float(h), float(coords[1])))
                    x2 = max(0.0, min(float(w), float(coords[2])))
                    y2 = max(0.0, min(float(h), float(coords[3])))
                    bw = max(1.0, x2 - x1)
                    bh = max(1.0, y2 - y1)

                    poly_pts: List[List[float]] = []
                    poly_norm: List[List[float]] = []

                    if has_masks and i < len(r.masks.xy):
                        pts = r.masks.xy[i]
                        if pts is not None and len(pts) >= 3:
                            poly_pts = [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in pts]
                            poly_norm = [[round(float(p[0]) / w, 4), round(float(p[1]) / h, 4)] for p in pts]

                    meta = CAR_PARTS_METADATA.get(cls_id, {
                        "key": self.model.names.get(cls_id, f"part_{cls_id}"),
                        "name_fr": self.model.names.get(cls_id, f"Élément #{cls_id}").replace("-", " ").title(),
                        "icon": "🚗",
                        "color_hex": "#38bdf8",
                        "color_bgr": (248, 189, 56)
                    })

                    part_item = CarPartItem(
                        id=i + 1,
                        class_id=cls_id,
                        class_name=meta["key"],
                        name_fr=meta["name_fr"],
                        icon=meta["icon"],
                        confidence=round(conf_val, 2),
                        box=BoundingBox(
                            x1=round(x1, 1),
                            y1=round(y1, 1),
                            x2=round(x2, 1),
                            y2=round(y2, 1),
                            width=round(bw, 1),
                            height=round(bh, 1)
                        ),
                        box_normalized=BoundingBox(
                            x1=round(x1 / w, 4),
                            y1=round(y1 / h, 4),
                            x2=round(x2 / w, 4),
                            y2=round(y2 / h, 4),
                            width=round(bw / w, 4),
                            height=round(bh / h, 4)
                        ),
                        polygon=poly_pts,
                        polygon_normalized=poly_norm,
                        color_hex=meta["color_hex"],
                        dents_count=0
                    )
                    parts.append(part_item)

        except Exception as e:
            print(f"[CarPartsSegmenter] Erreur lors de la prédiction : {e}")

        # Nettoyage mémoire MPS Apple Silicon
        if self.device == "mps" and torch.backends.mps.is_available():
            try:
                torch.mps.empty_cache()
            except Exception:
                pass

        return parts

    # ------------------------------------------------------------------ cohérence & cartes
    @staticmethod
    def enforce_side_consistency(parts: List[CarPartItem], min_majority: float = 0.65) -> int:
        """
        Le modèle confond parfois gauche/droite (ex. « vitre arrière gauche » au milieu de pièces droites).
        Une image ne montre qu'un côté : si un côté domine (≥ 65 % du poids confiance × √surface),
        les pièces de l'autre côté sont réétiquetées. Retourne le nombre de pièces corrigées.
        """
        weights = {"left_": 0.0, "right_": 0.0}
        for p in parts:
            for side in weights:
                if p.class_name.startswith(side):
                    weights[side] += p.confidence * np.sqrt(max(1.0, p.box.width * p.box.height))
        total = weights["left_"] + weights["right_"]
        if total <= 0:
            return 0
        major = max(weights, key=weights.get)
        if weights[major] / total < min_majority:
            return 0
        minor = "right_" if major == "left_" else "left_"
        fixed = 0
        for p in parts:
            if p.class_name.startswith(minor):
                meta = NAME_TO_META.get(_swap_side(p.class_name))
                if meta:
                    p.class_id = meta["class_id"]
                    p.class_name = meta["key"]
                    p.name_fr = meta["name_fr"]
                    p.icon = meta["icon"]
                    p.color_hex = meta["color_hex"]
                    fixed += 1
        return fixed

    @staticmethod
    def label_map(parts: List[CarPartItem], h: int, w: int) -> np.ndarray:
        """Carte pixel → index de pièce (-1 = fond), sans chevauchement : la pièce la plus sûre gagne."""
        lm = np.full((h, w), -1, np.int16)
        for idx in sorted(range(len(parts)), key=lambda i: parts[i].confidence):
            p = parts[idx]
            if p.polygon and len(p.polygon) >= 3:
                cv2.fillPoly(lm, [np.array(p.polygon, dtype=np.int32)], int(idx))
            else:
                b = p.box
                lm[int(b.y1):int(b.y2), int(b.x1):int(b.x2)] = idx
        return lm

    @staticmethod
    def body_mask(parts: List[CarPartItem], h: int, w: int) -> Optional[np.ndarray]:
        """Masque binaire de la carrosserie (sans les vitres, qui reflètent le décor)."""
        m = np.zeros((h, w), np.uint8)
        for p in parts:
            if p.class_name in GLASS_KEYS:
                continue
            if p.polygon and len(p.polygon) >= 3:
                cv2.fillPoly(m, [np.array(p.polygon, dtype=np.int32)], 255)
        return m if m.any() else None

    @staticmethod
    def part_for_box(box: List[float], parts: List[CarPartItem], lm: np.ndarray,
                     margin_px: float = 35.0) -> Tuple[Optional[CarPartItem], float]:
        """
        Pièce qui porte une bosse : vote des pixels de la boîte de la bosse sur la carte des pièces,
        les pixels de tôle comptant 4× plus que vitres / roues / phares. Repli : pièce la plus proche.
        Retourne (pièce, score de confiance 0..1).
        """
        h, w = lm.shape
        x1, y1 = max(0, int(box[0])), max(0, int(box[1]))
        x2, y2 = min(w, int(np.ceil(box[2]))), min(h, int(np.ceil(box[3])))
        if x2 > x1 and y2 > y1:
            sub = lm[y1:y2, x1:x2]
            ids, counts = np.unique(sub[sub >= 0], return_counts=True)
            if len(ids):
                scores = {int(i): float(c) * (NON_PANEL_WEIGHT if parts[int(i)].class_name in NON_PANEL_KEYS else 1.0)
                          for i, c in zip(ids, counts)}
                best = max(scores, key=scores.get)
                frac = counts[list(ids).index(best)] / float(sub.size)
                return parts[best], float(min(1.0, frac * 1.5)) * parts[best].confidence
        # Repli : contour le plus proche (bosse au bord d'un panneau)
        cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
        best, best_d = None, -1e9
        for p in parts:
            if p.polygon and len(p.polygon) >= 3:
                d = cv2.pointPolygonTest(np.array(p.polygon, dtype=np.float32), (float(cx), float(cy)), True)
                if p.class_name in NON_PANEL_KEYS:
                    d -= 20.0
                if d > best_d:
                    best, best_d = p, d
        if best is not None and best_d >= -margin_px:
            return best, 0.3 * best.confidence
        return None, 0.0

    def assign_dents_to_parts(
        self,
        dents: List[DentDetection],
        parts: List[CarPartItem],
        img_shape: Optional[Tuple[int, int]] = None,
    ) -> None:
        """
        Associe chaque bosse à sa pièce par vote des pixels de sa boîte sur la carte des pièces
        (tôle prioritaire sur vitres/roues/phares), avec repli sur la pièce la plus proche.
        """
        for p in parts:
            p.dents_count = 0
        if not parts:
            for dent in dents:
                dent.part_name, dent.part_name_fr, dent.part_icon = "carrosserie", "Élément carrosserie", "🚗"
            return
        if img_shape is None:
            img_shape = (int(max(max(p.box.y2 for p in parts), max((d.box.y2 for d in dents), default=1))) + 1,
                         int(max(max(p.box.x2 for p in parts), max((d.box.x2 for d in dents), default=1))) + 1)
        lm = self.label_map(parts, img_shape[0], img_shape[1])
        for dent in dents:
            part, _ = self.part_for_box([dent.box.x1, dent.box.y1, dent.box.x2, dent.box.y2], parts, lm)
            if part is not None:
                dent.part_name = part.class_name
                dent.part_name_fr = part.name_fr
                dent.part_icon = part.icon
                part.dents_count += 1
            else:
                dent.part_name = "carrosserie"
                dent.part_name_fr = "Élément carrosserie"
                dent.part_icon = "🚗"

    def assign_dents_to_parts_legacy(
        self,
        dents: List[DentDetection],
        parts: List[CarPartItem]
    ) -> None:
        """
        Associe chaque bosse détectée à son élément de carrosserie :
        1. Test Point-in-Polygon direct du centre de la boîte englobante de la bosse.
        2. Si multiple ou limite, sélection par distance signée maximale ou surface la plus fine.
        3. Si extérieur proche (< 30px du contour), association de proximité.
        4. Si aucun polygone ne correspond, test d'inclusion dans la boîte englobante de la pièce.
        """
        # Réinitialiser les compteurs des pièces
        for p in parts:
            p.dents_count = 0

        # Préparer les tableaux numpy des polygones pour accélération cv2
        parts_polys: List[Tuple[CarPartItem, Optional[np.ndarray], float]] = []
        for p in parts:
            if p.polygon and len(p.polygon) >= 3:
                np_poly = np.array(p.polygon, dtype=np.float32)
                area = float(cv2.contourArea(np_poly))
                parts_polys.append((p, np_poly, area))
            else:
                parts_polys.append((p, None, p.box.width * p.box.height))

        for dent in dents:
            cx = (dent.box.x1 + dent.box.x2) / 2.0
            cy = (dent.box.y1 + dent.box.y2) / 2.0

            best_part: Optional[CarPartItem] = None
            best_score = -999999.0

            # 1. Test géométrique de confinement dans le polygone
            for p, np_poly, area in parts_polys:
                if np_poly is not None:
                    dist = cv2.pointPolygonTest(np_poly, (cx, cy), True)
                    if dist >= 0:
                        # Le point est strictement à l'intérieur
                        # Priorité à la pièce la plus ajustée (surface plus petite évite de capturer par un masque englobant)
                        score = 10000.0 + dist - (area * 0.0001)
                        if score > best_score:
                            best_score = score
                            best_part = p

            # 2. Si pas trouvé strictement dedans, chercher si à proximité immédiate (bordure < 35px)
            if best_part is None:
                for p, np_poly, area in parts_polys:
                    if np_poly is not None:
                        dist = cv2.pointPolygonTest(np_poly, (cx, cy), True)
                        if dist >= -35.0:  # Légèrement à l'extérieur mais touche le panneau
                            score = 1000.0 + dist
                            if score > best_score:
                                best_score = score
                                best_part = p

            # 3. Repli sur l'inclusion de boîte englobante
            if best_part is None:
                for p in parts:
                    bx = p.box
                    if (bx.x1 <= cx <= bx.x2) and (bx.y1 <= cy <= bx.y2):
                        b_area = bx.width * bx.height
                        score = 500.0 - (b_area * 0.0001)
                        if score > best_score:
                            best_score = score
                            best_part = p

            # Affectation des métadonnées à la bosse
            if best_part is not None:
                dent.part_name = best_part.class_name
                dent.part_name_fr = best_part.name_fr
                dent.part_icon = best_part.icon
                best_part.dents_count += 1
            else:
                dent.part_name = "carrosserie"
                dent.part_name_fr = "Élément carrosserie"
                dent.part_icon = "🚗"

    def get_parts_summary(self, dents: List[DentDetection]) -> List[CarPartSummaryItem]:
        """
        Calcule la synthèse consolidée du nombre de bosses par élément.
        """
        summary_map: Dict[str, Dict[str, Any]] = {}

        for d in dents:
            p_name = d.part_name or "carrosserie"
            p_fr = d.part_name_fr or "Élément carrosserie"
            p_icon = d.part_icon or "🚗"

            if p_fr not in summary_map:
                summary_map[p_fr] = {
                    "part_name": p_name,
                    "name_fr": p_fr,
                    "icon": p_icon,
                    "count": 0
                }
            summary_map[p_fr]["count"] += 1

        items = [
            CarPartSummaryItem(
                part_name=data["part_name"],
                name_fr=data["name_fr"],
                icon=data["icon"],
                count=data["count"]
            )
            for data in summary_map.values()
        ]
        # Trier par nombre de bosses décroissant
        items.sort(key=lambda x: x.count, reverse=True)
        return items

    def draw_parts_overlay(
        self,
        img_bgr: np.ndarray,
        parts: List[CarPartItem],
        alpha: float = 0.28
    ) -> np.ndarray:
        """
        Génère une image avec les masques polygonaux semi-transparents et contours
        des éléments de carrosserie.
        """
        overlay = img_bgr.copy()
        output = img_bgr.copy()
        h, w = img_bgr.shape[:2]

        # 1. Remplissage des polygones de pièces
        for p in parts:
            meta = CAR_PARTS_METADATA.get(p.class_id, {"color_bgr": (248, 189, 56)})
            color = meta["color_bgr"]

            if p.polygon and len(p.polygon) >= 3:
                pts = np.array(p.polygon, dtype=np.int32)
                cv2.fillPoly(overlay, [pts], color)
            else:
                x1, y1 = int(p.box.x1), int(p.box.y1)
                x2, y2 = int(p.box.x2), int(p.box.y2)
                cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)

        cv2.addWeighted(overlay, alpha, output, 1.0 - alpha, 0, output)

        # 2. Contours nets et badges des pièces
        for p in parts:
            meta = CAR_PARTS_METADATA.get(p.class_id, {"color_bgr": (248, 189, 56)})
            color = meta["color_bgr"]

            if p.polygon and len(p.polygon) >= 3:
                pts = np.array(p.polygon, dtype=np.int32)
                cv2.polylines(output, [pts], True, color, 2, cv2.LINE_AA)

            # Badge textuel discret au centre de la pièce
            cx = int((p.box.x1 + p.box.x2) / 2)
            cy = int((p.box.y1 + p.box.y2) / 2)
            label = f"{p.name_fr}"
            if p.dents_count > 0:
                label += f" ({p.dents_count} bosse{'s' if p.dents_count > 1 else ''})"

            f_scale = 0.45
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, f_scale, 1)
            bx1 = max(0, cx - tw // 2 - 6)
            by1 = max(0, cy - th // 2 - 4)
            bx2 = min(w, bx1 + tw + 12)
            by2 = min(h, by1 + th + 8)

            cv2.rectangle(output, (bx1, by1), (bx2, by2), (15, 23, 42), -1)
            cv2.rectangle(output, (bx1, by1), (bx2, by2), color, 1, cv2.LINE_AA)
            cv2.putText(output, label, (bx1 + 6, by2 - 4), cv2.FONT_HERSHEY_DUPLEX, f_scale, (255, 255, 255), 1, cv2.LINE_AA)

        return output

