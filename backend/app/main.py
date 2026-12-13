"""
DentContext AI - Serveur FastAPI Principal
API de détection de bosses par vision (YOLO26s, 1024 px) et de mesure de leur taille par tag ArUco.
"""

import os
import sys
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional, List
import cv2

from fastapi import FastAPI, File, UploadFile, Query, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from .schemas import AnalysisResponse, BatchAnalysisResponse, HealthResponse, DentDetection, ModelComparisonData, InferenceTimingDetail, ArucoTagInfo
from .detector import DentDetectorYOLO26s
from .car_parts import CarPartsSegmenter, get_car_parts_segmenter
from .studio import studio_router
from .video_routes import video_router
from .model_registry import get_model_info
from .benchmark_routes import benchmark_router


# Configuration de l'application FastAPI
app = FastAPI(
    title="DentContext AI API",
    description="Détection de bosses de carrosserie et estimation de leur taille par tag ArUco",
    version="1.0.0"
)

# Configuration CORS (l'API peut être appelée depuis une autre page du réseau local)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Inclusion du Studio d'annotation & fine-tuning et du module Vidéo 30 FPS
app.include_router(studio_router)
app.include_router(video_router)
app.include_router(benchmark_router)

# Répertoires statiques et échantillons
WORKSPACE_ROOT = Path(__file__).parent.parent.parent
SAMPLES_DIR = WORKSPACE_ROOT / "samples"
STORAGE_DIR = Path(__file__).parent.parent / "storage" / "analyses"
TEMPLATES_DIR = Path(__file__).parent / "templates"
STORAGE_DIR.mkdir(parents=True, exist_ok=True)

# Route de segmentation SAM intégrée
for _p in (WORKSPACE_ROOT / "scripts", WORKSPACE_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

try:
    from server_sam import SegmentRequest, SegmentResponse, segment_dent
    app.post("/segment", response_model=SegmentResponse, tags=["SAM Segmentation"])(segment_dent)
    print("[Main API] Module SAM intégré avec succès sur /segment.")
except Exception as _e:
    print(f"[Main API] Module SAM non chargé : {_e}")

# Initialisation unique du détecteur et du segmenteur de pièces
print("[FastAPI] Chargement du moteur YOLO26s DentContext AI & Segmenter Pièces...")
detector = DentDetectorYOLO26s()
car_parts_segmenter = get_car_parts_segmenter()   # instance partagée avec le module vidéo


def save_analysis(folder: Path, analysis: AnalysisResponse, image_bytes: bytes) -> None:
    """Garde la photo envoyée et le résultat (JSON, sans les images en base64) dans backend/storage/."""
    (folder / "original.jpg").write_bytes(image_bytes)
    (folder / "analysis.json").write_text(
        analysis.model_dump_json(indent=2, exclude={"annotated_image_base64", "raw_image_base64"}),
        encoding="utf-8",
    )


@app.get("/", response_class=HTMLResponse)
def index_page():
    """Sert l'interface interactive mobile & web de DentContext AI."""
    html_file = TEMPLATES_DIR / "index.html"
    if html_file.exists():
        with open(html_file, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse("<h1>DentContext AI Backend API Running</h1><p>Visit <a href='/docs'>/docs</a> for Swagger API.</p>")


@app.get("/studio", response_class=HTMLResponse)
def studio_page():
    """Sert le Studio d'annotation et d'entraînement personnalisé."""
    html_file = TEMPLATES_DIR / "studio.html"
    if html_file.exists():
        with open(html_file, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse("<h1>Studio Template missing</h1>")



@app.get("/health", response_model=HealthResponse)
def health_check():
    """Vérifie la disponibilité de l'API et l'état du modèle YOLO."""
    model_name = Path(detector.model_path).name if detector.model_path else "new_train.pt"
    return HealthResponse(
        status="healthy",
        model_name=f"{model_name} (YOLO Détection)",
        model_loaded=detector.model_loaded,
        imgsz=1024,
        conf=0.20,
        device=detector.device
    )


@app.post("/api/v1/analyze", response_model=AnalysisResponse)
async def analyze_image(
    image: UploadFile = File(..., description="Image de carrosserie haute résolution"),
    conf: float = Form(default=0.20, description="Seuil de confiance YOLO"),
    iou: float = Form(default=0.45, description="Seuil IoU de suppression des doublons (NMS)"),
    imgsz: int = Form(default=1024, description="Résolution d'inférence fixe"),
    model: Optional[str] = Form(default=None, description="Modèle IA spécifique dans /models"),
    compare_model: Optional[str] = Form(default=None, description="Second modèle pour analyse comparative")
):
    """
    Analyse une photo d'élément de carrosserie :
    1. Détection et localisation des bosses avec YOLO Détection (1024px Bounding Box)
    2. Support du choix du modèle et mode comparatif 2 modèles (Model A vs Model B)
    3. Mesure de la taille réelle si un tag ArUco de 30 mm est visible
    4. Génération de l'image annotée et du comparatif
    """
    try:
        content_type = image.content_type or ""
        if not (content_type.startswith("image/") or image.filename.lower().endswith(('.jpg', '.jpeg', '.png', '.webp'))):
            raise HTTPException(status_code=400, detail="Le fichier fourni doit être une image (JPEG, PNG, WebP).")

        img_bytes = await image.read()
        if len(img_bytes) == 0:
            raise HTTPException(status_code=400, detail="Fichier image vide.")

        analysis_id = f"AN-{datetime.now().strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"
        timestamp_str = datetime.now().isoformat()
        analysis_folder = STORAGE_DIR / analysis_id
        analysis_folder.mkdir(parents=True, exist_ok=True)

        comparison_data = None
        infer_time_ms = 0.0
        timing_detail = None
        if compare_model and compare_model.strip():
            dual_res = detector.predict_dual_compare(
                img_bytes, conf=conf, iou=iou, imgsz=imgsz, model_a=model, model_b=compare_model
            )
            detections = dual_res["dets_a"]
            img_bgr = dual_res["img_bgr"]
            infer_time_ms = dual_res.get("total_inference_time_ms", 0.0)
            timing_detail = InferenceTimingDetail(**dual_res["timing_a"]) if dual_res.get("timing_a") else None
            detection_engine = f"{dual_res['engine_a']} ⚡ VS ⚡ {dual_res['engine_b']}"
            cv2.imwrite(str(analysis_folder / "dual_comparison.jpg"), dual_res["dual_comp_bgr"], [int(cv2.IMWRITE_JPEG_QUALITY), 98])
            comparison_data = ModelComparisonData(
                model_a=dual_res["name_a"],
                model_b=dual_res["name_b"],
                total_a=len(dual_res["dets_a"]),
                total_b=len(dual_res["dets_b"]),
                common_count=dual_res["common_count"],
                exclusive_a_count=dual_res["exclusive_a_count"],
                exclusive_b_count=dual_res["exclusive_b_count"],
                detections_b=dual_res["dets_b"],
                dual_comparison_image_url=f"/api/v1/analyses/{analysis_id}/dual_comparison.jpg",
                inference_time_a_ms=dual_res.get("inference_time_a_ms"),
                inference_time_b_ms=dual_res.get("inference_time_b_ms"),
                timing_a=InferenceTimingDetail(**dual_res["timing_a"]) if dual_res.get("timing_a") else None,
                timing_b=InferenceTimingDetail(**dual_res["timing_b"]) if dual_res.get("timing_b") else None
            )
        else:
            detections, img_bgr, detection_engine = detector.predict(img_bytes, conf=conf, iou=iou, imgsz=imgsz, model_name=model)
            infer_time_ms = getattr(detector, "last_inference_time_ms", 0.0)
            raw_t = getattr(detector, "last_timing", None)
            timing_detail = InferenceTimingDetail(**raw_t) if raw_t else None

        h, w = img_bgr.shape[:2]

        # 1. Segmentation des éléments de carrosserie et assignation spatiale des bosses
        car_parts = car_parts_segmenter.predict_parts(img_bgr, conf=0.25)
        car_parts_segmenter.assign_dents_to_parts(detections, car_parts, img_bgr.shape[:2])
        if comparison_data and comparison_data.detections_b:
            car_parts_segmenter.assign_dents_to_parts(comparison_data.detections_b, car_parts, img_bgr.shape[:2])
        parts_summary = car_parts_segmenter.get_parts_summary(detections)

        # Génération des images (brute, annotée et masques de pièces)
        raw_b64 = detector.to_base64_jpeg(img_bgr, quality=88)
        annotated_bgr = detector.annotate(img_bgr, detections)
        annotated_b64 = detector.to_base64_jpeg(annotated_bgr, quality=88)

        # Sauvegarde locale des images
        cv2.imwrite(str(analysis_folder / "raw.jpg"), img_bgr)
        annotated_img_path = analysis_folder / "annotated.jpg"
        cv2.imwrite(str(annotated_img_path), annotated_bgr)
        comparison_bgr = detector.create_comparison_image(img_bgr, annotated_bgr, detections)
        cv2.imwrite(str(analysis_folder / "comparison.jpg"), comparison_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 98])

        # Sauvegarde du calque des pièces
        parts_bgr = car_parts_segmenter.draw_parts_overlay(img_bgr, car_parts)
        cv2.imwrite(str(analysis_folder / "annotated_parts.jpg"), parts_bgr)

        # Données de calibration ArUco
        aruco_list = getattr(detector, "last_aruco_tags", [])
        scale_val = aruco_list[0]["mm_per_pixel"] if aruco_list else None

        response_data = AnalysisResponse(
            analysis_id=analysis_id,
            status="success",
            timestamp=timestamp_str,
            image_width=w,
            image_height=h,
            total_dents=len(detections),
            detections=detections,
            car_parts=car_parts,
            parts_summary=parts_summary,
            detection_engine=detection_engine,
            annotated_image_url=f"/api/v1/analyses/{analysis_id}/annotated.jpg",
            annotated_image_base64=annotated_b64,
            annotated_parts_image_url=f"/api/v1/analyses/{analysis_id}/annotated_parts.jpg",
            raw_image_url=f"/api/v1/analyses/{analysis_id}/raw.jpg",
            raw_image_base64=raw_b64,
            comparison_image_url=f"/api/v1/analyses/{analysis_id}/comparison.jpg",
            comparison=comparison_data,
            inference_time_ms=infer_time_ms,
            timing=timing_detail,
            aruco_calibrated=len(aruco_list) > 0,
            aruco_tags=[ArucoTagInfo(**t) for t in aruco_list],
            scale_mm_per_pixel=scale_val
        )

        save_analysis(analysis_folder, response_data, img_bytes)

        return response_data

    except HTTPException:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Erreur d'analyse : {str(e)}")


@app.post("/api/v1/analyze-batch", response_model=BatchAnalysisResponse)
async def analyze_batch_images(
    images: List[UploadFile] = File(..., description="Liste d'images de carrosserie haute résolution"),
    conf: float = Form(default=0.20, description="Seuil de confiance YOLO"),
    iou: float = Form(default=0.45, description="Seuil IoU de suppression des doublons (NMS)"),
    imgsz: int = Form(default=1024, description="Résolution d'inférence"),
    model: Optional[str] = Form(default=None, description="Modèle IA spécifique dans /models"),
    compare_model: Optional[str] = Form(default=None, description="Second modèle pour analyse comparative")
):
    """
    Analyse un lot (batch) de photos de carrosserie :
    1. Détection et localisation des bosses par YOLO Détection (1024px) pour chaque photo.
    2. Support du choix du modèle et mode comparatif 2 modèles (Model A vs Model B)
    3. Mesure de la taille réelle si un tag ArUco de 30 mm est visible.
    4. Génération des visuels annotés.
    """
    try:
        if not images or len(images) == 0:
            raise HTTPException(status_code=400, detail="Aucune image fournie.")

        batch_id = f"BATCH-{datetime.now().strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"
        timestamp_str = datetime.now().isoformat()

        analyses: List[AnalysisResponse] = []
        all_detections: List[DentDetection] = []
        detection_engine_name = "YOLO Détection"

        import cv2

        for img_idx, img_file in enumerate(images):
            if not img_file.filename:
                continue

            content_type = img_file.content_type or ""
            if not (content_type.startswith("image/") or img_file.filename.lower().endswith(('.jpg', '.jpeg', '.png', '.webp', '.avif'))):
                continue

            img_bytes = await img_file.read()
            if len(img_bytes) == 0:
                continue

            analysis_id = f"AN-{datetime.now().strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"
            analysis_folder = STORAGE_DIR / analysis_id
            analysis_folder.mkdir(parents=True, exist_ok=True)

            comparison_data = None
            infer_time_ms = 0.0
            timing_detail = None
            if compare_model and compare_model.strip():
                dual_res = detector.predict_dual_compare(
                    img_bytes, conf=conf, iou=iou, imgsz=imgsz, model_a=model, model_b=compare_model
                )
                detections = dual_res["dets_a"]
                img_bgr = dual_res["img_bgr"]
                infer_time_ms = dual_res.get("total_inference_time_ms", 0.0)
                timing_detail = InferenceTimingDetail(**dual_res["timing_a"]) if dual_res.get("timing_a") else None
                detection_engine = f"{dual_res['engine_a']} ⚡ VS ⚡ {dual_res['engine_b']}"
                cv2.imwrite(str(analysis_folder / "dual_comparison.jpg"), dual_res["dual_comp_bgr"], [int(cv2.IMWRITE_JPEG_QUALITY), 98])
                comparison_data = ModelComparisonData(
                    model_a=dual_res["name_a"],
                    model_b=dual_res["name_b"],
                    total_a=len(dual_res["dets_a"]),
                    total_b=len(dual_res["dets_b"]),
                    common_count=dual_res["common_count"],
                    exclusive_a_count=dual_res["exclusive_a_count"],
                    exclusive_b_count=dual_res["exclusive_b_count"],
                    detections_b=dual_res["dets_b"],
                    dual_comparison_image_url=f"/api/v1/analyses/{analysis_id}/dual_comparison.jpg",
                    inference_time_a_ms=dual_res.get("inference_time_a_ms"),
                    inference_time_b_ms=dual_res.get("inference_time_b_ms"),
                    timing_a=InferenceTimingDetail(**dual_res["timing_a"]) if dual_res.get("timing_a") else None,
                    timing_b=InferenceTimingDetail(**dual_res["timing_b"]) if dual_res.get("timing_b") else None
                )
            else:
                detections, img_bgr, detection_engine = detector.predict(img_bytes, conf=conf, iou=iou, imgsz=imgsz, model_name=model)
                infer_time_ms = getattr(detector, "last_inference_time_ms", 0.0)
                raw_t = getattr(detector, "last_timing", None)
                timing_detail = InferenceTimingDetail(**raw_t) if raw_t else None

            detection_engine_name = detection_engine
            h, w = img_bgr.shape[:2]


            # 1. Segmentation des éléments de carrosserie et assignation spatiale des bosses
            car_parts = car_parts_segmenter.predict_parts(img_bgr, conf=0.25)
            car_parts_segmenter.assign_dents_to_parts(detections, car_parts, img_bgr.shape[:2])
            if comparison_data and comparison_data.detections_b:
                car_parts_segmenter.assign_dents_to_parts(comparison_data.detections_b, car_parts, img_bgr.shape[:2])
            parts_summary = car_parts_segmenter.get_parts_summary(detections)

            raw_b64 = detector.to_base64_jpeg(img_bgr, quality=88)
            annotated_bgr = detector.annotate(img_bgr, detections)
            annotated_b64 = detector.to_base64_jpeg(annotated_bgr, quality=88)

            cv2.imwrite(str(analysis_folder / "raw.jpg"), img_bgr)
            annotated_img_path = analysis_folder / "annotated.jpg"
            cv2.imwrite(str(annotated_img_path), annotated_bgr)
            comparison_bgr = detector.create_comparison_image(img_bgr, annotated_bgr, detections)
            cv2.imwrite(str(analysis_folder / "comparison.jpg"), comparison_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 98])

            # Sauvegarde du calque des pièces
            parts_bgr = car_parts_segmenter.draw_parts_overlay(img_bgr, car_parts)
            cv2.imwrite(str(analysis_folder / "annotated_parts.jpg"), parts_bgr)

            aruco_list = getattr(detector, "last_aruco_tags", [])
            scale_val = aruco_list[0]["mm_per_pixel"] if aruco_list else None

            response_data = AnalysisResponse(
                analysis_id=analysis_id,
                status="success",
                timestamp=timestamp_str,
                image_width=w,
                image_height=h,
                total_dents=len(detections),
                detections=detections,
                car_parts=car_parts,
                parts_summary=parts_summary,
                detection_engine=detection_engine,
                annotated_image_url=f"/api/v1/analyses/{analysis_id}/annotated.jpg",
                annotated_image_base64=annotated_b64,
                annotated_parts_image_url=f"/api/v1/analyses/{analysis_id}/annotated_parts.jpg",
                raw_image_url=f"/api/v1/analyses/{analysis_id}/raw.jpg",
                raw_image_base64=raw_b64,
                comparison_image_url=f"/api/v1/analyses/{analysis_id}/comparison.jpg",
                comparison=comparison_data,
                inference_time_ms=infer_time_ms,
                timing=timing_detail,
                aruco_calibrated=len(aruco_list) > 0,
                aruco_tags=[ArucoTagInfo(**t) for t in aruco_list],
                scale_mm_per_pixel=scale_val
            )

            save_analysis(analysis_folder, response_data, img_bytes)

            analyses.append(response_data)
            all_detections.extend(detections)

        if not analyses:
            raise HTTPException(status_code=400, detail="Aucune image valide n'a pu être traitée.")


        total_infer_ms = round(sum(a.inference_time_ms or 0.0 for a in analyses), 1)
        avg_infer_ms = round(total_infer_ms / max(1, len(analyses)), 1)
        n_a = max(1, len(analyses))
        avg_prep = round(sum((a.timing.preprocess_ms if a.timing else 0.0) for a in analyses) / n_a, 1)
        avg_infer = round(sum((a.timing.inference_ms if a.timing else (a.inference_time_ms or 0.0)) for a in analyses) / n_a, 1)
        avg_post = round(sum((a.timing.postprocess_ms if a.timing else 0.0) for a in analyses) / n_a, 1)
        timing_sum = InferenceTimingDetail(
            preprocess_ms=avg_prep,
            inference_ms=avg_infer,
            postprocess_ms=avg_post,
            total_ms=round(avg_prep + avg_infer + avg_post, 1),
            fps=round(1000.0 / max(1.0, avg_infer), 1)
        )

        return BatchAnalysisResponse(
            batch_id=batch_id,
            status="success",
            timestamp=timestamp_str,
            total_images=len(analyses),
            total_dents=len(all_detections),
            detection_engine=detection_engine_name,
            total_inference_time_ms=total_infer_ms,
            average_inference_time_ms=avg_infer_ms,
            timing_summary=timing_sum,
            aruco_calibrated=any(getattr(a, "aruco_calibrated", False) for a in analyses),
            analyses=analyses
        )

    except HTTPException:
        raise
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Erreur d'analyse batch : {str(e)}")



@app.get("/api/v1/analyses/{analysis_id}/original.jpg")
def get_original_image(analysis_id: str):
    """Renvoie le fichier envoyé par l'utilisateur (sert à relancer l'analyse avec un autre modèle)."""
    img_path = STORAGE_DIR / analysis_id / "original.jpg"
    if not img_path.exists():
        raise HTTPException(status_code=404, detail="Image originale introuvable.")
    return FileResponse(path=str(img_path), media_type="image/jpeg")


@app.get("/api/v1/analyses/{analysis_id}/annotated.jpg")
def get_annotated_image(analysis_id: str):
    """Renvoie l'image avec les boîtes de détection annotées."""
    img_path = STORAGE_DIR / analysis_id / "annotated.jpg"
    if not img_path.exists():
        raise HTTPException(status_code=404, detail="Image annotée introuvable.")
    return FileResponse(path=str(img_path), media_type="image/jpeg")


@app.get("/api/v1/analyses/{analysis_id}/annotated_parts.jpg")
def get_annotated_parts_image(analysis_id: str):
    """Renvoie l'image avec la segmentation des pièces de carrosserie."""
    img_path = STORAGE_DIR / analysis_id / "annotated_parts.jpg"
    if not img_path.exists():
        raise HTTPException(status_code=404, detail="Image des pièces annotées introuvable.")
    return FileResponse(path=str(img_path), media_type="image/jpeg")


@app.get("/api/v1/analyses/{analysis_id}/raw.jpg")
def get_raw_image(analysis_id: str):
    """Renvoie l'image originale sans annotations de détection."""
    img_path = STORAGE_DIR / analysis_id / "raw.jpg"
    if not img_path.exists():
        img_path = STORAGE_DIR / analysis_id / "annotated.jpg"
    if not img_path.exists():
        raise HTTPException(status_code=404, detail="Image originale introuvable.")
    return FileResponse(path=str(img_path), media_type="image/jpeg")


@app.get("/api/v1/analyses/{analysis_id}/comparison.jpg")
def get_comparison_image(analysis_id: str, download: bool = False):
    """
    Renvoie la photo comparative côte-à-côte haute définition :
    - À GAUCHE : Photo avec bosses détectées et détourées
    - À DROITE : Photo originale brute sans rien
    """
    comp_path = STORAGE_DIR / analysis_id / "comparison.jpg"
    if not comp_path.exists():
        # Génération à la volée si le fichier n'a pas encore été sauvegardé
        raw_path = STORAGE_DIR / analysis_id / "raw.jpg"
        ann_path = STORAGE_DIR / analysis_id / "annotated.jpg"
        if raw_path.exists() and ann_path.exists():
            raw_bgr = cv2.imread(str(raw_path))
            ann_bgr = cv2.imread(str(ann_path))
            if raw_bgr is not None and ann_bgr is not None:
                comp_bgr = detector.create_comparison_image(raw_bgr, ann_bgr, [])
                cv2.imwrite(str(comp_path), comp_bgr)
    if not comp_path.exists():
        raise HTTPException(status_code=404, detail="Photo comparative introuvable.")

    headers = {}
    if download:
        headers["Content-Disposition"] = f'attachment; filename="Comparatif_Bosses_{analysis_id}.jpg"'
    return FileResponse(path=str(comp_path), media_type="image/jpeg", headers=headers)


@app.get("/api/v1/analyses/{analysis_id}/dual_comparison.jpg")
def get_dual_comparison_image(analysis_id: str, download: bool = False):
    """
    Renvoie la photo comparative côte-à-côte entre 2 modèles IA :
    - À GAUCHE : Détections Modèle A
    - À DROITE : Détections Modèle B
    """
    comp_path = STORAGE_DIR / analysis_id / "dual_comparison.jpg"
    if not comp_path.exists():
        raise HTTPException(status_code=404, detail="Photo comparative 2 modèles introuvable.")

    headers = {}
    if download:
        headers["Content-Disposition"] = f'attachment; filename="Comparatif_2_Modeles_{analysis_id}.jpg"'
    return FileResponse(path=str(comp_path), media_type="image/jpeg", headers=headers)


@app.get("/api/v1/models")
def list_models():
    """Fournit la liste des modèles .pt disponibles dans /models pour le choix et la comparaison."""
    models = detector.list_available_models()
    # Seuil calibré + métriques du test figé (benchmark_models.py ou fiche Colab), si disponibles
    for m in models:
        m.update(get_model_info(m["filename"]))
    return {"models": models, "default": detector.default_model_name}


@app.get("/api/v1/samples")
def list_samples():
    """Fournit la liste des échantillons de véhicules pour démonstration immédiate."""
    sample_files = [
        {
            "filename": "bmw_grele.jpeg",
            "title": "Capot BMW Grêlé (Multi-Impacts)",
            "description": "Capot noir criblé de micro-bosses S — Idéal pour tester la sensibilité / Mode Grêle",
            "thumbnail_url": "/api/v1/samples/bmw_grele.jpeg"
        },
        {
            "filename": "degat_porte.jpg",
            "title": "Portière Enfoncée & Impacts Multiples",
            "description": "Portière de véhicule avec multiples déformations (Grêle / Choc latéral)",
            "thumbnail_url": "/api/v1/samples/degat_porte.jpg"
        },
        {
            "filename": "coup_de_portiere_pdr.jpg",
            "title": "Coup de Portière (Reflet PDR)",
            "description": "Micro-impact visible dans la ligne de reflet carrosserie",
            "thumbnail_url": "/api/v1/samples/coup_de_portiere_pdr.jpg"
        },
        {
            "filename": "voiture_bosse.png",
            "title": "Enfoncement Aile / Portière",
            "description": "Gros impact L sur élément de carrosserie",
            "thumbnail_url": "/api/v1/samples/voiture_bosse.png"
        },
        {
            "filename": "voiture_saine_bleue.jpg",
            "title": "Portière Bleue Saine",
            "description": "Véhicule témoin sans impact (0 bosse)",
            "thumbnail_url": "/api/v1/samples/voiture_saine_bleue.jpg"
        }
    ]
    # Les photos de démonstration ne sont pas dans le dépôt : on ne propose que celles présentes sur le disque
    return {"samples": [s for s in sample_files if (SAMPLES_DIR / s["filename"]).exists()]}


@app.get("/api/v1/samples/{filename}")
def get_sample_file(filename: str):
    """Sert un fichier échantillon depuis le dossier samples/."""
    file_path = SAMPLES_DIR / filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Échantillon introuvable.")
    media_type = "image/png" if filename.lower().endswith(".png") else "image/jpeg"
    return FileResponse(path=str(file_path), media_type=media_type)


@app.post("/api/v1/analyze-sample", response_model=AnalysisResponse)
def analyze_sample(
    filename: str = Query(..., description="Nom de l'échantillon à analyser"),
    conf: float = Query(default=0.20, description="Seuil de confiance YOLO"),
    iou: float = Query(default=0.45, description="Seuil IoU de suppression des doublons (NMS)"),
    imgsz: int = Query(default=1024, description="Résolution d'inférence"),
    model: Optional[str] = Query(default=None, description="Modèle IA spécifique"),
    compare_model: Optional[str] = Query(default=None, description="Second modèle pour comparaison")
):
    """Analyse directement un échantillon sans upload multipart (avec support multi-modèles et comparatif)."""
    file_path = SAMPLES_DIR / filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Fichier échantillon introuvable.")

    with open(file_path, "rb") as f:
        img_bytes = f.read()

    analysis_id = f"AN-{datetime.now().strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"
    timestamp_str = datetime.now().isoformat()
    analysis_folder = STORAGE_DIR / analysis_id
    analysis_folder.mkdir(parents=True, exist_ok=True)

    comparison_data = None
    infer_time_ms = 0.0
    timing_detail = None
    if compare_model and compare_model.strip():
        dual_res = detector.predict_dual_compare(
            img_bytes, conf=conf, iou=iou, imgsz=imgsz, model_a=model, model_b=compare_model
        )
        detections = dual_res["dets_a"]
        img_bgr = dual_res["img_bgr"]
        infer_time_ms = dual_res.get("total_inference_time_ms", 0.0)
        timing_detail = InferenceTimingDetail(**dual_res["timing_a"]) if dual_res.get("timing_a") else None
        detection_engine = f"{dual_res['engine_a']} ⚡ VS ⚡ {dual_res['engine_b']}"
        cv2.imwrite(str(analysis_folder / "dual_comparison.jpg"), dual_res["dual_comp_bgr"], [int(cv2.IMWRITE_JPEG_QUALITY), 98])
        comparison_data = ModelComparisonData(
            model_a=dual_res["name_a"],
            model_b=dual_res["name_b"],
            total_a=len(dual_res["dets_a"]),
            total_b=len(dual_res["dets_b"]),
            common_count=dual_res["common_count"],
            exclusive_a_count=dual_res["exclusive_a_count"],
            exclusive_b_count=dual_res["exclusive_b_count"],
            detections_b=dual_res["dets_b"],
            dual_comparison_image_url=f"/api/v1/analyses/{analysis_id}/dual_comparison.jpg",
            inference_time_a_ms=dual_res.get("inference_time_a_ms"),
            inference_time_b_ms=dual_res.get("inference_time_b_ms"),
            timing_a=InferenceTimingDetail(**dual_res["timing_a"]) if dual_res.get("timing_a") else None,
            timing_b=InferenceTimingDetail(**dual_res["timing_b"]) if dual_res.get("timing_b") else None
        )
    else:
        detections, img_bgr, detection_engine = detector.predict(img_bytes, conf=conf, iou=iou, imgsz=imgsz, model_name=model)
        infer_time_ms = getattr(detector, "last_inference_time_ms", 0.0)
        raw_t = getattr(detector, "last_timing", None)
        timing_detail = InferenceTimingDetail(**raw_t) if raw_t else None

    h, w = img_bgr.shape[:2]

    raw_b64 = detector.to_base64_jpeg(img_bgr, quality=88)
    annotated_bgr = detector.annotate(img_bgr, detections)
    annotated_b64 = detector.to_base64_jpeg(annotated_bgr, quality=88)

    cv2.imwrite(str(analysis_folder / "raw.jpg"), img_bgr)
    annotated_img_path = analysis_folder / "annotated.jpg"
    cv2.imwrite(str(annotated_img_path), annotated_bgr)
    comparison_bgr = detector.create_comparison_image(img_bgr, annotated_bgr, detections)
    cv2.imwrite(str(analysis_folder / "comparison.jpg"), comparison_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 98])

    aruco_list = getattr(detector, "last_aruco_tags", [])
    scale_val = aruco_list[0]["mm_per_pixel"] if aruco_list else None

    response_data = AnalysisResponse(
        analysis_id=analysis_id,
        status="success",
        timestamp=timestamp_str,
        image_width=w,
        image_height=h,
        total_dents=len(detections),
        detections=detections,
        detection_engine=detection_engine,
        annotated_image_url=f"/api/v1/analyses/{analysis_id}/annotated.jpg",
        annotated_image_base64=annotated_b64,
        raw_image_url=f"/api/v1/analyses/{analysis_id}/raw.jpg",
        raw_image_base64=raw_b64,
        comparison_image_url=f"/api/v1/analyses/{analysis_id}/comparison.jpg",
        comparison=comparison_data,
        inference_time_ms=infer_time_ms,
        timing=timing_detail,
        aruco_calibrated=len(aruco_list) > 0,
        aruco_tags=[ArucoTagInfo(**t) for t in aruco_list],
        scale_mm_per_pixel=scale_val
    )

    save_analysis(analysis_folder, response_data, img_bytes)

    return response_data
