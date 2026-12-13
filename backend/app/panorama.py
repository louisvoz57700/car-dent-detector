"""
DentContext AI - Reconstruction panoramique d'une partie de carrosserie à partir d'une vidéo.

Principe (mosaïque par estimation de mouvement caméra) :
  1. Pour chaque frame, on estime le mouvement de la tôle par flux optique (Lucas-Kanade) entre la
     frame et la dernière image-clé, avec un modèle de similitude (translation + rotation + échelle)
     robuste (RANSAC). Le modèle « homographie » est disponible pour les panneaux plats filmés de biais.
  2. Points d'ANCRAGE prioritaires : coins des tags ArUco et centres des bosses suivies. Eux sont
     forcément collés à la tôle ; quand ils sont visibles, ils imposent le mouvement (les autres
     points ne servent qu'à l'affiner). Indispensable quand le fond (plafond imprimé, garage) est
     plus texturé que la peinture.
     Les autres points qui ne sont PAS fixés sur la tôle sont écartés :
       • zones surexposées (lampe PDR et ses reflets : ils bougent avec la caméra, pas avec la tôle) ;
       • incrustations fixes à l'écran (texte « Done PDR », logos) détectées automatiquement ;
       • hors carrosserie quand un masque de carrosserie est fourni (fond, plafond, vitres).
  3. Images-clés : une nouvelle dès que la vue s'est assez déplacée ; on garde la plus NETTE des
     dernières frames (moins de flou de bougé).
  4. Fusion : chaque pixel du panorama vient de l'image-clé qui le voit le plus « au centre »
     (pas de fantômes ni de reflets moyennés), puis un fondu multi-bandes efface les raccords.
  5. Chaque frame garde sa transformation → n'importe quel point (bosse) peut être projeté sur
     le panorama : position globale de chaque bosse, réidentification d'une bosse qui revient.
"""

from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

WORK_LONG_SIDE = 640          # résolution du calcul de mouvement
PANO_LONG_SIDE = 1080         # résolution des images-clés utilisées pour le rendu
MAX_CANVAS_PIXELS = 40_000_000
KEYFRAME_SHIFT_RATIO = 0.18   # nouvelle image-clé après un déplacement de 18 % du côté de l'image
MIN_INLIERS = 18
LOST_BREAK_FRAMES = 20        # au-delà, le suivi est perdu → nouveau segment de panorama
SHARPNESS_BUFFER = 6          # frames candidates pour choisir l'image-clé la plus nette


def _to3(A: np.ndarray) -> np.ndarray:
    return np.vstack([A, [0.0, 0.0, 1.0]]) if A.shape == (2, 3) else A


class _OverlayDetector:
    """Repère les incrustations fixes à l'écran : cellules dont les points restent immobiles
    alors que le reste de l'image bouge, de façon répétée."""

    def __init__(self, w: int, h: int, grid: int = 16):
        self.w, self.h, self.g = w, h, grid
        self.static_votes = np.zeros((grid, grid), np.float32)
        self.moving_votes = np.zeros((grid, grid), np.float32)

    def update(self, pts0: np.ndarray, pts1: np.ndarray, global_shift: float):
        if global_shift < 4.0 or len(pts0) == 0:     # caméra immobile : rien à apprendre
            return
        d = np.linalg.norm(pts1 - pts0, axis=1)
        gx = np.clip((pts0[:, 0] / self.w * self.g).astype(int), 0, self.g - 1)
        gy = np.clip((pts0[:, 1] / self.h * self.g).astype(int), 0, self.g - 1)
        static = d < 0.6
        np.add.at(self.static_votes, (gy[static], gx[static]), 1.0)
        np.add.at(self.moving_votes, (gy[~static], gx[~static]), 1.0)

    def mask(self) -> Optional[np.ndarray]:
        tot = self.static_votes + self.moving_votes
        bad = (self.static_votes >= 6) & (self.static_votes > 0.7 * tot)
        if not bad.any():
            return None
        m = np.where(bad, 0, 255).astype(np.uint8)
        return cv2.resize(m, (self.w, self.h), interpolation=cv2.INTER_NEAREST)


class PanoramaBuilder:
    """
    Construit le panorama au fil de la lecture de la vidéo.

    Usage :
        pb = PanoramaBuilder(frame_w, frame_h)
        for each frame: pb.add_frame(frame_bgr, frame_idx, body_mask=None)
        result = pb.finalize()
        pb.project_points(frame_idx, [(x, y), ...])  # → coordonnées panorama (ou None)
    """

    def __init__(self, frame_w: int, frame_h: int, model: str = "similarity", step: int = 1):
        self.W, self.H = frame_w, frame_h
        self.s_work = WORK_LONG_SIDE / max(frame_w, frame_h)
        self.s_pano = min(1.0, PANO_LONG_SIDE / max(frame_w, frame_h))
        self.ww, self.wh = int(round(frame_w * self.s_work)), int(round(frame_h * self.s_work))
        self.pw, self.ph = int(round(frame_w * self.s_pano)), int(round(frame_h * self.s_pano))
        self.model = model
        self.step = max(1, step)

        self.overlay = _OverlayDetector(self.ww, self.wh)
        self.segments: List[Dict[str, Any]] = []
        self._new_segment()
        self.frame_seg: Dict[int, int] = {}            # frame_idx → segment
        self.frame_G: Dict[int, np.ndarray] = {}       # frame_idx → transform (frame travail → global du segment)
        self.stats = {"frames": 0, "lost": 0, "keyframes": 0, "overlay_masked": False, "anchored_frames": 0}

    # ------------------------------------------------------------------ état interne
    def _new_segment(self):
        self.segments.append({"keyframes": [], "frames": []})
        self.kf_gray = None
        self.kf_pts = None
        self.kf_G = np.eye(3)
        self.kf_anchors: Dict[Any, Tuple[float, float]] = {}
        self.lost_run = 0
        self.candidates: List[Tuple[float, np.ndarray, np.ndarray, int]] = []

    def _feature_mask(self, small_bgr: np.ndarray, body_mask: Optional[np.ndarray]) -> np.ndarray:
        hsv = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2HSV)
        # Lampe PDR / reflets saturés : exclus (ils suivent la caméra, pas la tôle)
        bright = ((hsv[..., 2] > 235) & (hsv[..., 1] < 60)).astype(np.uint8) * 255
        bright = cv2.dilate(bright, np.ones((9, 9), np.uint8))
        m = cv2.bitwise_not(bright)
        ov = self.overlay.mask()
        if ov is not None:
            m = cv2.bitwise_and(m, ov)
            self.stats["overlay_masked"] = True
        if body_mask is not None:
            bm = cv2.resize(body_mask, (self.ww, self.wh), interpolation=cv2.INTER_NEAREST)
            # Le masque n'est utilisé que s'il couvre une part suffisante de l'image
            if (bm > 0).mean() > 0.15:
                m = cv2.bitwise_and(m, bm)
        return m

    def _detect(self, gray: np.ndarray, mask: np.ndarray) -> Optional[np.ndarray]:
        pts = cv2.goodFeaturesToTrack(gray, 900, 0.008, 7, mask=mask, blockSize=7)
        if pts is None or len(pts) < MIN_INLIERS:
            pts = cv2.goodFeaturesToTrack(gray, 900, 0.004, 5, mask=mask, blockSize=5)
        return pts

    def _estimate(self, p_kf: np.ndarray, p_cur: np.ndarray):
        if self.model == "homography" and len(p_kf) >= 12:
            M, inl = cv2.findHomography(p_cur, p_kf, cv2.RANSAC, 2.5)
        else:
            M, inl = cv2.estimateAffinePartial2D(p_cur, p_kf, method=cv2.RANSAC, ransacReprojThreshold=2.0,
                                                 maxIters=3000, confidence=0.995)
        if M is None or inl is None:
            return None, None
        M = _to3(M)
        # Garde-fous : rejeter les transformations aberrantes (zoom/rotation brutale)
        sx = np.sqrt(abs(np.linalg.det(M[:2, :2])))
        if not (0.7 < sx < 1.4) or not np.all(np.isfinite(M)):
            return None, None
        return M, inl.ravel().astype(bool)

    def _estimate_anchored(self, anchors_cur: Dict[Any, Tuple[float, float]], p0g, p1g):
        """Mouvement imposé par les ancres (tags / bosses) puis affiné avec les points LK compatibles."""
        common = [k for k in anchors_cur if k in self.kf_anchors]
        if len(common) < 2:
            return None, None
        a_kf = np.array([self.kf_anchors[k] for k in common], np.float32)
        a_cur = np.array([anchors_cur[k] for k in common], np.float32)
        Ma, _ = cv2.estimateAffinePartial2D(a_cur, a_kf, method=cv2.RANSAC, ransacReprojThreshold=4.0)
        if Ma is None:
            return None, None
        Ma = _to3(Ma)
        sx = np.sqrt(abs(np.linalg.det(Ma[:2, :2])))
        if not (0.7 < sx < 1.4):
            return None, None
        agree = np.zeros(0, bool)
        if p0g is not None and len(p0g):
            proj = (Ma[:2, :2] @ p1g.T).T + Ma[:2, 2]
            agree = np.linalg.norm(proj - p0g, axis=1) < 3.0
        if agree.sum() >= 6:
            # Ancres répétées : elles gardent la priorité dans l'ajustement final
            src = np.vstack([np.repeat(a_cur, 10, 0), p1g[agree]])
            dst = np.vstack([np.repeat(a_kf, 10, 0), p0g[agree]])
            Mr, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
            if Mr is not None:
                Ma = _to3(Mr)
        self.stats["anchored_frames"] += 1
        inl = np.ones(max(MIN_INLIERS * 2, int(agree.sum()) + len(common)), bool)
        return Ma, inl

    def _anchors_work(self, anchors) -> Dict[Any, Tuple[float, float]]:
        return {k: (x * self.s_work, y * self.s_work) for k, x, y in (anchors or [])}

    def _push_keyframe(self, seg: Dict[str, Any], img_pano: np.ndarray, G: np.ndarray, fidx: int):
        seg["keyframes"].append({"img": img_pano, "G": G.copy(), "frame_idx": fidx})
        self.stats["keyframes"] += 1

    # ------------------------------------------------------------------ API
    def add_frame(self, frame_bgr: np.ndarray, frame_idx: int, body_mask: Optional[np.ndarray] = None,
                  anchors: Optional[List[Tuple[Any, float, float]]] = None):
        """anchors : points fixés sur la tôle [(identifiant, x, y)] en pixels de la frame originale
        (coins de tags ArUco « tag3_c0 », centres de bosses suivies « dent12 »...)."""
        if frame_idx % self.step:
            return
        anchors_cur = self._anchors_work(anchors)
        self.stats["frames"] += 1
        seg = self.segments[-1]
        small = cv2.resize(frame_bgr, (self.ww, self.wh), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        sharp = float(cv2.Laplacian(gray, cv2.CV_32F).var())

        if self.kf_gray is None:
            fmask = self._feature_mask(small, body_mask)
            self.kf_gray, self.kf_pts, self.kf_G = gray, self._detect(gray, fmask), np.eye(3)
            self.kf_anchors = anchors_cur
            self._push_keyframe(seg, cv2.resize(frame_bgr, (self.pw, self.ph), interpolation=cv2.INTER_AREA), self.kf_G, frame_idx)
            self._register(frame_idx, self.kf_G)
            return

        M = inl = None
        p0g = p1g = None
        if self.kf_pts is not None and len(self.kf_pts) >= 4:
            p1, st, _ = cv2.calcOpticalFlowPyrLK(self.kf_gray, gray, self.kf_pts, None, winSize=(21, 21), maxLevel=4,
                                                 criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
            ok = st.ravel() == 1
            p0g, p1g = self.kf_pts[ok].reshape(-1, 2), p1[ok].reshape(-1, 2)
        # 1) Ancres (tags ArUco, bosses) si au moins 2 sont communes avec l'image-clé
        M, inl = self._estimate_anchored(anchors_cur, p0g, p1g)
        if M is not None:
            # Nouvelles ancres apparues depuis l'image-clé : on les y rapporte (mouvement fiable ici)
            for k, (x, y) in anchors_cur.items():
                if k not in self.kf_anchors:
                    q = M @ np.array([x, y, 1.0])
                    self.kf_anchors[k] = (float(q[0] / q[2]), float(q[1] / q[2]))
        # 2) Sinon, points de texture filtrés
        if M is None and p0g is not None and len(p0g) >= MIN_INLIERS:
            M, inl = self._estimate(p0g, p1g)
        if M is not None and p0g is not None and len(p0g):
            self.overlay.update(p0g, p1g, float(np.hypot(M[0, 2], M[1, 2])))

        if M is None or inl.sum() < MIN_INLIERS:
            self.lost_run += 1
            self.stats["lost"] += 1
            if self.lost_run >= LOST_BREAK_FRAMES:
                # Suivi perdu (mouvement trop rapide, scène changée) : nouveau morceau de panorama
                self._new_segment()
                self.add_frame(frame_bgr, frame_idx, body_mask)
            return
        self.lost_run = 0

        G = self.kf_G @ M
        self._register(frame_idx, G)

        # Candidates pour la prochaine image-clé (on gardera la plus nette)
        self.candidates.append((sharp, frame_bgr, G, frame_idx))
        if len(self.candidates) > SHARPNESS_BUFFER:
            self.candidates.pop(0)

        shift = float(np.hypot(M[0, 2], M[1, 2]))
        rot_scale_change = abs(np.sqrt(abs(np.linalg.det(M[:2, :2]))) - 1.0)
        inlier_ratio = float(inl.mean())   # (vaut 1 en mode ancré)
        need_kf = (shift > KEYFRAME_SHIFT_RATIO * max(self.ww, self.wh)
                   or rot_scale_change > 0.08 or inlier_ratio < 0.45 or inl.sum() < 2 * MIN_INLIERS)
        if need_kf:
            best = max(self.candidates, key=lambda c: c[0])
            _, bimg, bG, bidx = best
            self._push_keyframe(seg, cv2.resize(bimg, (self.pw, self.ph), interpolation=cv2.INTER_AREA), bG, bidx)
            # Le suivi repart de la frame courante (points frais, transformation exacte)
            fmask = self._feature_mask(small, body_mask)
            self.kf_gray, self.kf_pts, self.kf_G = gray, self._detect(gray, fmask), G
            self.kf_anchors = anchors_cur
            self.candidates = []

    def _register(self, frame_idx: int, G: np.ndarray):
        seg_id = len(self.segments) - 1
        self.frame_seg[frame_idx] = seg_id
        self.frame_G[frame_idx] = G.copy()
        self.segments[-1]["frames"].append(frame_idx)

    def best_segment(self) -> int:
        """Le morceau de panorama le plus long (en frames suivies)."""
        return int(np.argmax([len(s["frames"]) for s in self.segments]))

    def _canvas_transform(self, seg_id: int):
        """Transformation global(segment, coords travail) → pixels du canevas panorama."""
        seg = self.segments[seg_id]
        k = self.s_pano / self.s_work
        S = np.diag([k, k, 1.0])             # travail → résolution panorama
        Sinv = np.diag([1 / k, 1 / k, 1.0])
        corners = []
        for kf in seg["keyframes"]:
            Gp = S @ kf["G"] @ Sinv
            c = np.array([[0, 0, 1], [self.pw, 0, 1], [self.pw, self.ph, 1], [0, self.ph, 1]], float).T
            pc = Gp @ c
            corners.append((pc[:2] / pc[2]).T)
        allc = np.vstack(corners)
        mn, mx = allc.min(0), allc.max(0)
        cw, ch = int(np.ceil(mx[0] - mn[0])) + 1, int(np.ceil(mx[1] - mn[1])) + 1
        T = np.array([[1, 0, -mn[0]], [0, 1, -mn[1]], [0, 0, 1]], float)
        return T, S, Sinv, cw, ch

    def finalize(self, seg_id: Optional[int] = None) -> Optional[Dict[str, Any]]:
        """Assemble le panorama du segment (par défaut le plus long). Retourne None si impossible."""
        if seg_id is None:
            seg_id = self.best_segment()
        seg = self.segments[seg_id]
        kfs = seg["keyframes"]
        if len(kfs) < 2:
            return None
        T, S, Sinv, cw, ch = self._canvas_transform(seg_id)
        if cw * ch > MAX_CANVAS_PIXELS:
            # Dérive / transformation explosive : on réduit l'échelle du rendu
            f = np.sqrt(MAX_CANVAS_PIXELS / (cw * ch))
            T = np.diag([f, f, 1.0]) @ T
            cw, ch = int(cw * f) + 1, int(ch * f) + 1

        # 1) Projection de chaque image-clé + carte « distance au bord » (plus c'est au centre, mieux c'est)
        warped, masks, dists = [], [], []
        base_mask = np.full((self.ph, self.pw), 255, np.uint8)
        for kf in kfs:
            Mc = T @ S @ kf["G"] @ Sinv
            if self.model == "homography":
                wi = cv2.warpPerspective(kf["img"], Mc, (cw, ch), flags=cv2.INTER_LINEAR)
                wm = cv2.warpPerspective(base_mask, Mc, (cw, ch), flags=cv2.INTER_NEAREST)
            else:
                wi = cv2.warpAffine(kf["img"], Mc[:2], (cw, ch), flags=cv2.INTER_LINEAR)
                wm = cv2.warpAffine(base_mask, Mc[:2], (cw, ch), flags=cv2.INTER_NEAREST)
            wm = cv2.erode(wm, np.ones((5, 5), np.uint8))
            d = cv2.distanceTransform((wm > 0).astype(np.uint8), cv2.DIST_L2, 5)
            warped.append(wi)
            masks.append(wm)
            dists.append(d)

        # 2) Raccords : chaque pixel → l'image-clé qui le voit le plus au centre
        D = np.stack(dists, 0)
        owner = np.argmax(D, axis=0)
        covered = D.max(0) > 0

        # 3) Fondu multi-bandes le long des raccords
        try:
            blender = cv2.detail_MultiBandBlender(0, 5)
            blender.prepare((0, 0, cw, ch))
            for i, wi in enumerate(warped):
                m = ((owner == i) & covered).astype(np.uint8) * 255
                if not m.any():
                    continue
                m = cv2.dilate(m, np.ones((7, 7), np.uint8)) & masks[i]
                blender.feed(wi.astype(np.int16), m, (0, 0))
            pano, pmask = blender.blend(None, None)
            pano = np.clip(pano, 0, 255).astype(np.uint8)
        except Exception:
            pano = np.zeros((ch, cw, 3), np.uint8)
            for i, wi in enumerate(warped):
                sel = (owner == i) & covered
                pano[sel] = wi[sel]
        pano[~covered] = 0

        # Recadrage sur la zone utile
        ys, xs = np.where(covered)
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        pano = pano[y0:y1, x0:x1]
        T = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], float) @ T

        self._final = {"seg_id": seg_id, "T": T, "S": S, "Sinv": Sinv}
        return {
            "image": pano,
            "segment": seg_id,
            "segments_count": len(self.segments),
            "keyframes": len(kfs),
            "frames_covered": len(seg["frames"]),
            "keyframe_frames": [kf["frame_idx"] for kf in kfs],
            "size": [int(pano.shape[1]), int(pano.shape[0])],
        }

    def frame_to_pano_matrix(self, frame_idx: int) -> Optional[np.ndarray]:
        """Matrice 3x3 : pixels de la frame ORIGINALE → pixels du panorama final (None si hors segment)."""
        if not hasattr(self, "_final"):
            return None
        f = self._final
        if self.frame_seg.get(frame_idx) != f["seg_id"]:
            return None
        Sw = np.diag([self.s_work, self.s_work, 1.0])        # pixels originaux → pixels « travail »
        # travail →(G) global →(S) échelle panorama →(T) canevas recadré
        return f["T"] @ f["S"] @ self.frame_G[frame_idx] @ Sw

    def project_points(self, frame_idx: int, pts: List[Tuple[float, float]]) -> Optional[np.ndarray]:
        M = self.frame_to_pano_matrix(frame_idx)
        if M is None or not pts:
            return None
        p = np.hstack([np.asarray(pts, float), np.ones((len(pts), 1))]).T
        q = M @ p
        return (q[:2] / q[2]).T

    def project_box(self, frame_idx: int, box: List[float]) -> Optional[List[float]]:
        q = self.project_points(frame_idx, [(box[0], box[1]), (box[2], box[1]), (box[2], box[3]), (box[0], box[3])])
        if q is None:
            return None
        return [float(q[:, 0].min()), float(q[:, 1].min()), float(q[:, 0].max()), float(q[:, 1].max())]

    def global_position(self, frame_idx: int, x: float, y: float) -> Optional[Tuple[int, float, float]]:
        """Position d'un point dans le repère global de son segment (en pixels « travail »)."""
        seg = self.frame_seg.get(frame_idx)
        if seg is None:
            return None
        G = self.frame_G[frame_idx]
        p = G @ np.array([x * self.s_work, y * self.s_work, 1.0])
        return seg, float(p[0] / p[2]), float(p[1] / p[2])
