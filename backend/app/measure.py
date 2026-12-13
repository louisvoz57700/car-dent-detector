"""
DentContext AI - Mesure métrique des bosses à partir d'un tag ArUco (30 mm).

Ancienne méthode : taille = max(largeur_px, hauteur_px) × mm_par_pixel moyen du tag.
  → Fausse dès que la caméra n'est pas parfaitement de face (perspective) et
    d'autant plus fausse que la bosse est loin du tag.

Nouvelle méthode :
  1. Homographie image → plan du tag (en mm) calculée à partir des 4 coins du tag.
     Les coins de la boîte de la bosse sont projetés dans ce plan : la perspective
     est corrigée si la bosse est dans (ou proche du) plan du tag.
  2. La mesure n'est déclarée « fiable » que si la bosse est à une distance
     raisonnable du tag (MAX_DIST_TAG_SIDES côtés de tag). Au-delà, la courbure
     de la tôle rend l'hypothèse de plan invalide : la taille est marquée « estimée ».
"""

from typing import Any, Dict, List, Optional, Sequence

import cv2
import numpy as np

TAG_SIZE_MM_DEFAULT = 30.0
# Au-delà de cette distance (en nombre de côtés de tag), l'hypothèse « bosse dans le plan du tag » n'est plus fiable
MAX_DIST_TAG_SIDES = 4.0  # ≈ 12 cm pour un tag de 30 mm : erreur simulée < ~7 % (au-delà : 10-30 %)
# Garde-fou : une homographie trop déformée (tag vu très en biais / mal détecté) est rejetée
MAX_PERSPECTIVE_RATIO = 4.0


def _tag_homography(corners: Sequence[Sequence[float]], tag_size_mm: float) -> Optional[np.ndarray]:
    """Homographie image (px) → plan du tag (mm). Ordre des coins ArUco : TL, TR, BR, BL."""
    if corners is None or len(corners) != 4:
        return None
    src = np.array(corners, dtype=np.float32).reshape(4, 2)
    dst = np.array([[0, 0], [tag_size_mm, 0], [tag_size_mm, tag_size_mm], [0, tag_size_mm]], dtype=np.float32)
    try:
        H = cv2.getPerspectiveTransform(src, dst)
    except cv2.error:
        return None
    if H is None or not np.all(np.isfinite(H)):
        return None
    return H


def _side_px(corners: Sequence[Sequence[float]]) -> float:
    c = np.array(corners, dtype=np.float32).reshape(4, 2)
    return float(np.mean([np.linalg.norm(c[(i + 1) % 4] - c[i]) for i in range(4)]))


def measure_box_mm(
    box_xyxy: Sequence[float],
    tags: List[Dict[str, Any]],
    tag_size_mm: float = TAG_SIZE_MM_DEFAULT,
) -> Dict[str, Any]:
    """
    Mesure une boîte [x1, y1, x2, y2] (px) en mm à l'aide du tag ArUco le plus proche.

    Retourne :
      real_size_mm / real_size_cm : diamètre (plus grande dimension) dans le plan du tag
      width_mm / height_mm        : dimensions de la bosse dans le plan du tag
      measure_method              : "homography" | "scale" | None
      measure_reliable            : True si la bosse est assez proche du tag pour que la mesure soit fiable
      calibration_tag_id          : id du tag utilisé
      distance_tag_sides          : distance bosse ↔ tag exprimée en côtés de tag
    """
    out: Dict[str, Any] = {
        "real_size_mm": None,
        "real_size_cm": None,
        "width_mm": None,
        "height_mm": None,
        "measure_method": None,
        "measure_reliable": False,
        "calibration_tag_id": None,
        "distance_tag_sides": None,
        "scale_calibrated": False,
    }
    if not tags:
        return out

    x1, y1, x2, y2 = [float(v) for v in box_xyxy[:4]]
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    tag = min(tags, key=lambda t: (cx - t["center_x"]) ** 2 + (cy - t["center_y"]) ** 2)
    corners = tag.get("corners")
    side = _side_px(corners) if corners and len(corners) == 4 else float(tag.get("side_pixels") or 0.0)
    if side <= 0:
        return out

    dist_sides = float(np.hypot(cx - tag["center_x"], cy - tag["center_y"]) / side)
    out["calibration_tag_id"] = tag.get("tag_id")
    out["distance_tag_sides"] = round(dist_sides, 2)
    out["scale_calibrated"] = True

    width_mm = height_mm = None
    H = _tag_homography(corners, tag_size_mm) if corners else None
    if H is not None:
        pts = np.array([[[x1, y1]], [[x2, y1]], [[x2, y2]], [[x1, y2]]], dtype=np.float32)
        try:
            p = cv2.perspectiveTransform(pts, H).reshape(4, 2)
            top, right = np.linalg.norm(p[1] - p[0]), np.linalg.norm(p[2] - p[1])
            bottom, left = np.linalg.norm(p[2] - p[3]), np.linalg.norm(p[3] - p[0])
            w_mm = float((top + bottom) / 2.0)
            h_mm = float((left + right) / 2.0)
            # Rejette les projections aberrantes (bosse hors du plan, tag très déformé)
            ratio = max(top, bottom) / max(1e-6, min(top, bottom))
            ratio_v = max(left, right) / max(1e-6, min(left, right))
            if np.isfinite(w_mm) and np.isfinite(h_mm) and w_mm > 0 and h_mm > 0 \
                    and ratio < MAX_PERSPECTIVE_RATIO and ratio_v < MAX_PERSPECTIVE_RATIO:
                width_mm, height_mm = w_mm, h_mm
                out["measure_method"] = "homography"
        except cv2.error:
            pass

    if width_mm is None:
        # Repli : échelle moyenne du tag (ancienne méthode)
        mm_per_px = tag_size_mm / side
        width_mm, height_mm = (x2 - x1) * mm_per_px, (y2 - y1) * mm_per_px
        out["measure_method"] = "scale"

    diam_mm = round(max(width_mm, height_mm), 1)
    out.update({
        "real_size_mm": diam_mm,
        "real_size_cm": round(diam_mm / 10.0, 1),
        "width_mm": round(width_mm, 1),
        "height_mm": round(height_mm, 1),
        "measure_reliable": bool(out["measure_method"] == "homography" and dist_sides <= MAX_DIST_TAG_SIDES),
    })
    return out
