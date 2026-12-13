"""
DentContext AI - Serveur FastAPI SAM (Segment Anything)
Assiste le détourage de bosses par segmentation d'instance Ultralytics SAM (mobile_sam / sam2).
"""

import io
import os
import sys
import base64
import hashlib
from pathlib import Path
from typing import List, Optional, Dict, Any

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from ultralytics import SAM

# Configuration de l'application
app = FastAPI(
    title="DentContext SAM Segmentation Server",
    description="Backend local d'assistance SAM pour le détourage et la segmentation de bosses",
    version="1.0.0"
)

# Configuration CORS pour autoriser l'accès depuis n'importe quelle page HTML locale
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Chargement robuste du modèle SAM (mobile_sam.pt léger et rapide)
ROOT_DIR = Path(__file__).resolve().parent.parent  # racine du projet (ce script est dans scripts/)
_sam_candidate = ROOT_DIR / "backend" / "models" / "sam" / "mobile_sam.pt"
if not _sam_candidate.exists():
    _sam_candidate = ROOT_DIR / "mobile_sam.pt"

MODEL_PATH = _sam_candidate if _sam_candidate.exists() else Path("mobile_sam.pt")
MODEL_NAME = str(MODEL_PATH)
print(f"[SAM Server] Chargement du modèle {MODEL_NAME}...")
model = SAM(str(MODEL_PATH))
print(f"[SAM Server] Modèle {MODEL_NAME} chargé avec succès.")

# Cache mémoire pour éviter de re-décoder l'image si plusieurs prompts sont envoyés sur la même image
_image_cache: Dict[str, np.ndarray] = {}


class SegmentRequest(BaseModel):
    image_base64: Optional[str] = Field(None, description="Image encodée en Base64 (data URI ou raw)")
    image_path: Optional[str] = Field(None, description="Chemin absolu ou relatif de l'image sur le disque")
    image_name: Optional[str] = Field(None, description="Nom de fichier dans dataset/raw_images ou samples")
    points: Optional[List[List[float]]] = Field(None, description="Coordonnées de clics en pixels [[x, y], ...]")
    labels: Optional[List[int]] = Field(None, description="Labels des points (1 = positif / bosse, 0 = négatif)")
    bboxes: Optional[List[List[float]]] = Field(None, description="Boîtes englobantes en pixels [[x1, y1, x2, y2], ...]")
    simplify_epsilon: Optional[float] = Field(1.2, description="Seuil d'approximation Ramer-Douglas-Peucker (en px)")


class SegmentResponse(BaseModel):
    status: str
    canvas_points: List[List[float]]
    yolo_polygon: List[List[float]]
    num_points: int
    message: Optional[str] = None


def decode_image_from_base64(b64_str: str) -> np.ndarray:
    """Décode une chaîne base64 en image BGR OpenCV."""
    if "," in b64_str:
        b64_str = b64_str.split(",", 1)[1]
    raw_data = base64.b64decode(b64_str)
    np_arr = np.frombuffer(raw_data, np.uint8)
    img_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError("Impossible de décoder l'image base64 fournie.")
    return img_bgr


@app.get("/health")
def health_check():
    """Vérification de l'état du serveur SAM."""
    return {
        "status": "healthy",
        "model": MODEL_NAME,
        "service": "SAM Segmentation Server",
        "cors": "enabled (*)"
    }


@app.delete("/api/v1/studio/images/{filename}")
@app.delete("/images/{filename}")
def delete_image_endpoint(filename: str):
    """Supprime définitivement une photo du dossier raw_images et ses labels associés."""
    stem = Path(filename).stem
    deleted = []
    raw_images_dir = ROOT_DIR / "dataset" / "raw_images"
    raw_labels_dir = ROOT_DIR / "dataset" / "raw_labels"

    # 1. Suppression dans raw_images
    candidates = [
        raw_images_dir / filename,
        *[f for f in raw_images_dir.glob(f"{stem}.*")]
    ]
    for c in candidates:
        if c.exists() and c.is_file():
            c.unlink()
            deleted.append(f"raw_images/{c.name}")

    # 2. Suppression dans raw_labels
    lbl_candidates = [
        raw_labels_dir / f"{stem}.txt",
        raw_labels_dir / f"{Path(filename).name}.txt"
    ]
    for c in lbl_candidates:
        if c.exists() and c.is_file():
            c.unlink()
            deleted.append(f"raw_labels/{c.name}")

    # 3. Suppression dans train/val si existant
    for split in ["train", "val"]:
        split_img = ROOT_DIR / "dataset" / "images" / split / filename
        split_lbl = ROOT_DIR / "dataset" / "labels" / split / f"{stem}.txt"
        if split_img.exists():
            split_img.unlink()
            deleted.append(f"images/{split}/{filename}")
        if split_lbl.exists():
            split_lbl.unlink()
            deleted.append(f"labels/{split}/{stem}.txt")

    return {
        "status": "success",
        "message": f"Photo {filename} et annotations supprimées avec succès.",
        "deleted": deleted
    }


def prune_isthmus_bridges(pts: np.ndarray, max_bridge_dist: float = 38.0, neg_points: Optional[List[List[float]]] = None) -> np.ndarray:
    """
    Détecte et supprime les ponts étroits / lignes parasites qui relient la bosse
    principale à une excroissance ou zone satellite sur le côté.
    Racommode directement l'encadrement sur le corps principal de la bosse.
    """
    current_pts = pts
    for _ in range(4):
        N = len(current_pts)
        if N < 8:
            break

        best_bridge = None
        best_score = -1.0

        for i in range(N):
            for step in range(4, N - 4):
                j = (i + step) % N
                if j <= i:
                    continue
                dx = float(current_pts[i][0] - current_pts[j][0])
                dy = float(current_pts[i][1] - current_pts[j][1])
                d = (dx * dx + dy * dy) ** 0.5
                if d <= max_bridge_dist:
                    loop1 = np.vstack([current_pts[j:], current_pts[:i+1]])
                    loop2 = current_pts[i:j+1]
                    area1 = cv2.contourArea(loop1.astype(np.float32)) if len(loop1) >= 3 else 0
                    area2 = cv2.contourArea(loop2.astype(np.float32)) if len(loop2) >= 3 else 0

                    if area1 <= 0 or area2 <= 0:
                        continue

                    min_a, max_a = min(area1, area2), max(area1, area2)
                    ratio = min_a / max_a

                    score = (1.0 - ratio) * 100.0 / (1.0 + d)

                    # Si un point négatif d'exclusion est dans l'une des boucles, priorité maximale à la coupure
                    if neg_points:
                        for np_pt in neg_points:
                            in2 = cv2.pointPolygonTest(loop2.astype(np.float32), (float(np_pt[0]), float(np_pt[1])), False) >= 0
                            in1 = cv2.pointPolygonTest(loop1.astype(np.float32), (float(np_pt[0]), float(np_pt[1])), False) >= 0
                            if in2 and not in1:
                                score += 5000.0
                            elif in1 and not in2:
                                score += 5000.0

                    if score > best_score and (ratio < 0.45 or (neg_points and score > 1000.0)):
                        best_score = score
                        best_bridge = (loop1, loop2, area1, area2)

        if not best_bridge:
            break

        loop1, loop2, area1, area2 = best_bridge
        if neg_points:
            drop2 = any(cv2.pointPolygonTest(loop2.astype(np.float32), (float(p[0]), float(p[1])), False) >= 0 for p in neg_points)
            if drop2:
                current_pts = loop1
                continue
            drop1 = any(cv2.pointPolygonTest(loop1.astype(np.float32), (float(p[0]), float(p[1])), False) >= 0 for p in neg_points)
            if drop1:
                current_pts = loop2
                continue

        current_pts = loop1 if area1 >= area2 else loop2

    return current_pts


@app.post("/segment", response_model=SegmentResponse)
async def segment_dent(req: SegmentRequest):
    """
    Exécute la segmentation SAM sur l'image à partir d'un point ou d'une boîte englobante.
    Nettoie automatiquement les ponts et reflets parasites, isole la bosse principale
    et racommode l'encadrement.
    """
    # 1. Récupération ou décodage de l'image
    img_bgr = None
    if req.image_name:
        root_dir = ROOT_DIR
        candidates = [
            root_dir / "dataset" / "raw_images" / req.image_name,
            root_dir / "dataset" / "images" / "train" / req.image_name,
            root_dir / "dataset" / "images" / "val" / req.image_name,
            root_dir / "samples" / req.image_name,
            root_dir / req.image_name
        ]
        for c in candidates:
            if c.exists():
                img_bgr = cv2.imread(str(c))
                if img_bgr is not None:
                    break
        if img_bgr is None and not req.image_base64 and not req.image_path:
            raise HTTPException(status_code=404, detail=f"Image {req.image_name} introuvable sur le serveur.")

    if img_bgr is None and req.image_base64:
        cache_key = hashlib.md5(req.image_base64[:4000].encode()).hexdigest() + str(len(req.image_base64))
        if cache_key in _image_cache:
            img_bgr = _image_cache[cache_key]
        else:
            try:
                img_bgr = decode_image_from_base64(req.image_base64)
                if len(_image_cache) > 3:
                    _image_cache.clear()
                _image_cache[cache_key] = img_bgr
            except Exception as e:
                raise HTTPException(status_code=400, detail=f"Erreur de décodage base64 : {str(e)}")
    elif img_bgr is None and req.image_path:
        p = Path(req.image_path)
        if not p.exists():
            raise HTTPException(status_code=404, detail=f"Fichier image introuvable : {req.image_path}")
        img_bgr = cv2.imread(str(p))
        if img_bgr is None:
            raise HTTPException(status_code=400, detail=f"Échec de lecture OpenCV pour : {req.image_path}")
    elif img_bgr is None:
        raise HTTPException(status_code=400, detail="Veuillez fournir image_name, image_base64 ou image_path.")

    h, w = img_bgr.shape[:2]

    # 2. Construction des arguments de prompt SAM
    predict_kwargs: Dict[str, Any] = {
        "source": img_bgr,
        "verbose": False,
        "device": "cpu"
    }

    has_prompt = False
    if req.points and len(req.points) > 0:
        predict_kwargs["points"] = req.points
        predict_kwargs["labels"] = req.labels if (req.labels and len(req.labels) == len(req.points)) else [1] * len(req.points)
        has_prompt = True

    if req.bboxes and len(req.bboxes) > 0:
        predict_kwargs["bboxes"] = req.bboxes
        has_prompt = True

    if not has_prompt:
        raise HTTPException(
            status_code=400,
            detail="Au moins un prompt (points=[[x, y]] ou bboxes=[[x1, y1, x2, y2]]) doit être fourni."
        )

    # 3. Inférence SAM
    try:
        results = model.predict(**predict_kwargs)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur lors de l'inférence SAM : {str(e)}")

    if not results or results[0].masks is None or len(results[0].masks.xy) == 0:
        return SegmentResponse(
            status="empty",
            canvas_points=[],
            yolo_polygon=[],
            num_points=0,
            message="Aucun masque généré par SAM pour ce prompt."
        )

    # 4. Traitement haute précision du masque binaire pour éliminer les lignes de coupure et zones parasites
    raw_poly = None
    if hasattr(results[0].masks, "data") and len(results[0].masks.data) > 0:
        mask_idx = 0
        if len(results[0].masks.data) > 1:
            areas = [float(m.sum()) for m in results[0].masks.data]
            mask_idx = int(np.argmax(areas))

        mask_tensor = results[0].masks.data[mask_idx]
        mask_u8 = (mask_tensor.cpu().numpy() * 255).astype(np.uint8)
        if mask_u8.shape[:2] != (h, w):
            mask_u8 = cv2.resize(mask_u8, (w, h), interpolation=cv2.INTER_NEAREST)

        # 4.1 Exclusion ferme autour des points négatifs (label 0)
        neg_pts = [p for p, l in zip(req.points, req.labels) if l == 0] if (req.points and req.labels) else []
        for pt in neg_pts:
            cv2.circle(mask_u8, (int(round(pt[0])), int(round(pt[1]))), 32, 0, -1)

        # 4.2 Coupure nette des ponts fins et étranglements parasites (morphological opening)
        kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        opened = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, kernel_open)

        # 4.3 Isolation de la composante connexe principale (la bosse ciblée)
        num_labels, labels_im, stats, centroids = cv2.connectedComponentsWithStats(opened)
        if num_labels > 1:
            pos_pts = [p for p, l in zip(req.points, req.labels) if l == 1] if (req.points and req.labels) else []
            ref_x, ref_y = (pos_pts[0][0], pos_pts[0][1]) if pos_pts else (w / 2, h / 2)

            best_lbl = 1
            best_score = -1.0
            for lbl in range(1, num_labels):
                area = stats[lbl, cv2.CC_STAT_AREA]
                if area < 15:
                    continue
                cx, cy = centroids[lbl]
                dist = np.hypot(cx - ref_x, cy - ref_y)
                score = float(area) / (1.0 + dist * 1.2)
                ix, iy = int(round(ref_x)), int(round(ref_y))
                if 0 <= ix < w and 0 <= iy < h and labels_im[iy, ix] == lbl:
                    score += 50000.0
                if score > best_score:
                    best_score = score
                    best_lbl = lbl

            clean_mask = (labels_im == best_lbl).astype(np.uint8) * 255
        else:
            clean_mask = opened

        # 4.4 Fermeture morphologique pour lisser le contour et racommoder l'encadrement
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        clean_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_CLOSE, kernel_close)

        cnts, _ = cv2.findContours(clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_TC89_KCOS)
        if cnts:
            cnts = sorted(cnts, key=cv2.contourArea, reverse=True)
            raw_poly = cnts[0].reshape((-1, 2))

    if raw_poly is None or len(raw_poly) < 3:
        raw_poly = results[0].masks.xy[0]

    if len(raw_poly) < 3:
        return SegmentResponse(
            status="empty",
            canvas_points=[],
            yolo_polygon=[],
            num_points=0,
            message="Masque dégénéré (moins de 3 points)."
        )

    # 5. Approximation douce (Ramer-Douglas-Peucker) pour rendre les sommets éditables, fluides et non croisés
    eps = req.simplify_epsilon if req.simplify_epsilon and req.simplify_epsilon > 0 else 2.5
    pts_int = np.array(raw_poly, dtype=np.float32).reshape((-1, 1, 2))
    approx = cv2.approxPolyDP(pts_int, epsilon=eps, closed=True).reshape((-1, 2))

    # Sécurité supplémentaire : si trop de sommets résiduels (> 45 sommets), relisser légèrement
    if len(approx) > 45:
        approx = cv2.approxPolyDP(pts_int, epsilon=eps * 1.6, closed=True).reshape((-1, 2))

    if len(approx) < 3:
        approx = raw_poly

    canvas_points = [[round(float(pt[0]), 2), round(float(pt[1]), 2)] for pt in approx]
    yolo_polygon = [[round(float(pt[0]) / w, 6), round(float(pt[1]) / h, 6)] for pt in approx]

    return SegmentResponse(
        status="success",
        canvas_points=canvas_points,
        yolo_polygon=yolo_polygon,
        num_points=len(canvas_points),
        message=f"Bosse segmentée et raccommodée avec succès ({len(canvas_points)} sommets)."
    )


if __name__ == "__main__":
    port = int(os.environ.get("SAM_PORT", 8000))
    print(f"[SAM Server] Démarrage du serveur FastAPI SAM sur http://0.0.0.0:{port}...")
    uvicorn.run(app, host="0.0.0.0", port=port)
