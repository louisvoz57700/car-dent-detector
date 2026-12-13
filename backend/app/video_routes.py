"""
DentContext AI - Routes API pour la Détection & Tracking Vidéo 30 FPS
"""

import os
import time
import json
import uuid
import asyncio
import base64 as _base64
import threading
import numpy as _np
import cv2 as _cv2
from pathlib import Path
from typing import Optional, List

from fastapi import APIRouter, File, UploadFile, Form, Query, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse, JSONResponse
from starlette.concurrency import run_in_threadpool

from .video_tracker import (
    DentVideoTrackerEngine,
    convert_video_to_30fps,
    generate_demo_video,
    STORAGE_VIDEOS_DIR,
    WORKSPACE_ROOT
)

video_router = APIRouter(prefix="/api/v1/video", tags=["Video Tracking"])

# Instance unique du moteur de tracking vidéo
video_engine = DentVideoTrackerEngine()

# Le modèle YOLO n'est pas thread-safe : une seule inférence webcam à la fois
_frame_infer_lock = threading.Lock()

ALLOWED_SESSION_FILES = {"input_30fps.mp4", "annotated_30fps.mp4", "panorama.jpg", "panorama_annotated.jpg"}

from .detector import NO_MODEL_MESSAGE
from .measure import measure_box_mm
from .model_registry import get_model_info


# ---------------------------------------------------------------------------
# Modèle du direct : CoreML (Apple Neural Engine) si un export .mlpackage à jour existe
# ---------------------------------------------------------------------------
# Mesuré sur ce Mac : NEW.mlpackage à 1024 px ≈ 31 ms/frame contre ≈ 61 ms pour NEW.pt sur MPS,
# avec des détections identiques. Un .mlpackage a une taille d'entrée FIXE (lue dans ses métadonnées).
_live_frame_counter = [0]
_live_coreml = {"checked": False, "model": None, "imgsz": None, "path": None}


def _coreml_candidate():
    pt_path = Path(video_engine.model_path)
    ml_path = pt_path.with_suffix(".mlpackage")
    if not ml_path.exists():
        return None
    # Export plus ancien que les poids .pt → il ne correspond plus au modèle actuel
    if ml_path.stat().st_mtime < pt_path.stat().st_mtime:
        print(f"[Live] {ml_path.name} plus ancien que {pt_path.name} : CoreML ignoré (ré-exporte le modèle).")
        return None
    return ml_path


def _get_live_coreml():
    """Charge (une seule fois) le modèle CoreML du direct. Retourne (model, imgsz) ou (None, None)."""
    if _live_coreml["checked"]:
        return _live_coreml["model"], _live_coreml["imgsz"]
    _live_coreml["checked"] = True
    if os.environ.get("DENT_LIVE_DISABLE_COREML") == "1":
        return None, None
    ml_path = _coreml_candidate()
    if ml_path is None:
        return None, None
    try:
        import coremltools as ct
        meta = ct.models.MLModel(str(ml_path), skip_model_load=True).user_defined_metadata
        raw = meta.get("imgsz", "[1024, 1024]")
        imgsz = int(json.loads(raw.replace("'", '"'))[0]) if raw.strip().startswith("[") else int(raw)
        from ultralytics import YOLO
        model = YOLO(str(ml_path), task="detect")
        _live_coreml.update({"model": model, "imgsz": imgsz, "path": str(ml_path)})
        print(f"[Live] Inférence directe via CoreML ({ml_path.name}, {imgsz}px, Neural Engine).")
    except Exception as e:
        print(f"[Live] CoreML indisponible, repli sur {video_engine.device} : {e}")
    return _live_coreml["model"], _live_coreml["imgsz"]


@video_router.get("/live-info")
def live_info():
    """Infos pour l'interface du direct : CoreML disponible et à quelle résolution."""
    _, coreml_imgsz = _get_live_coreml()
    model_name = Path(video_engine.model_path).name
    return {
        "model": model_name,
        "recommended_conf": get_model_info(model_name).get("recommended_conf"),
        "device": video_engine.device,
        "coreml_available": coreml_imgsz is not None,
        "coreml_imgsz": coreml_imgsz,
    }


def _safe_session_dir(session_id: str) -> Path:
    """Empêche toute traversée de répertoire via l'identifiant de session."""
    if not session_id or "/" in session_id or "\\" in session_id or session_id.startswith("."):
        raise HTTPException(status_code=400, detail="Identifiant de session invalide.")
    return STORAGE_VIDEOS_DIR / session_id


@video_router.post("/upload")
async def upload_video_for_tracking(
    video: Optional[UploadFile] = File(None, description="Fichier vidéo (MP4, MOV, AVI, WebM)"),
    is_demo: bool = Form(default=False, description="Utiliser la vidéo de démonstration 30 FPS")
):
    """
    Téléverse et convertit automatiquement la vidéo automobile en 30 FPS constants (CBR).
    Initialise une session de tracking vidéo.
    """
    try:
        session_id = f"VID-{uuid.uuid4().hex[:8].upper()}"
        session_dir = STORAGE_VIDEOS_DIR / session_id
        session_dir.mkdir(parents=True, exist_ok=True)

        input_30fps_path = session_dir / "input_30fps.mp4"

        if is_demo or video is None or not video.filename:
            # Mode démonstration : génère la vidéo de démo si nécessaire
            demo_source = WORKSPACE_ROOT / "samples" / "demo_inspection_30fps.mp4"
            if not demo_source.exists() or demo_source.stat().st_size < 1000:
                generate_demo_video(demo_source)
            
            import shutil
            shutil.copyfile(demo_source, input_30fps_path)
            meta = convert_video_to_30fps(demo_source, input_30fps_path)
            filename = "demo_inspection_30fps.mp4"
        else:
            # Fichier utilisateur
            filename = video.filename
            raw_input_path = session_dir / f"raw_{filename}"
            content = await video.read()
            if len(content) == 0:
                raise HTTPException(status_code=400, detail="Fichier vidéo vide.")

            with open(raw_input_path, "wb") as f:
                f.write(content)

            # Conversion obligatoire en 30 FPS constants
            meta = convert_video_to_30fps(raw_input_path, input_30fps_path)

        # Sauvegarde du manifeste de session
        manifest = {
            "session_id": session_id,
            "filename": filename,
            "metadata": meta,
            "status": "ready_for_tracking"
        }
        with open(session_dir / "manifest.json", "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        return {
            "session_id": session_id,
            "filename": filename,
            "width": meta["width"],
            "height": meta["height"],
            "fps": 30.0,
            "total_frames": meta["total_frames"],
            "duration_sec": meta["duration_sec"],
            "video_url": f"/api/v1/video/sessions/{session_id}/input_30fps.mp4",
            "message": "Vidéo standardisée à 30 FPS avec succès."
        }

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Erreur lors du traitement vidéo : {str(e)}")


@video_router.get("/models")
def get_video_default_model():
    """Nom du modèle utilisé par défaut pour le tracking vidéo."""
    return {"default": Path(video_engine.model_path).name}


@video_router.get("/demo")
def get_or_prepare_demo():
    """Prépare directement une session avec la vidéo de démonstration 30 FPS."""
    demo_source = WORKSPACE_ROOT / "samples" / "demo_inspection_30fps.mp4"
    if not demo_source.exists() or demo_source.stat().st_size < 1000:
        try:
            generate_demo_video(demo_source)
        except Exception as e:
            raise HTTPException(status_code=404, detail=f"Vidéo de démonstration absente de samples/ : importe ta propre vidéo. ({e})")

    session_id = f"DEMO-{uuid.uuid4().hex[:6].upper()}"
    session_dir = STORAGE_VIDEOS_DIR / session_id
    session_dir.mkdir(parents=True, exist_ok=True)

    input_30fps_path = session_dir / "input_30fps.mp4"
    import shutil
    shutil.copyfile(demo_source, input_30fps_path)

    import cv2
    cap = cv2.VideoCapture(str(input_30fps_path))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_sec = round(total_frames / 30.0, 2)
    cap.release()

    return {
        "session_id": session_id,
        "filename": "demo_inspection_30fps.mp4",
        "width": w,
        "height": h,
        "fps": 30.0,
        "total_frames": total_frames,
        "duration_sec": duration_sec,
        "video_url": f"/api/v1/video/sessions/{session_id}/input_30fps.mp4"
    }


@video_router.get("/stream/{session_id}")
async def stream_video_tracking(
    session_id: str,
    conf: float = Query(default=0.18, description="Seuil de confiance YOLO"),
    imgsz: int = Query(default=1024, description="Résolution d'inférence (1024px)"),
    trail_length: int = Query(default=35, description="Longueur des tracs de trajectoire"),
    min_persistence_frames: int = Query(default=3, description="Persistance minimale (frames) requise avant affichage"),
    model: Optional[str] = Query(default=None, description="Fichier modèle .pt à utiliser (ex. NEW.pt). Défaut : modèle vidéo par défaut"),
    panorama: bool = Query(default=True, description="Reconstruire le panorama de la partie filmée"),
    parts: bool = Query(default=True, description="Identifier les pièces de carrosserie de chaque bosse")
):
    """
    Flux Server-Sent Events (SSE) :
    Transmet en direct chaque frame analysée avec ses boîtes de bosses et trajectoires ("tracs")
    tout en encodant en tâche de fond le fichier vidéo annoté final à 30 FPS.
    """
    session_dir = _safe_session_dir(session_id)
    input_video = session_dir / "input_30fps.mp4"
    if not input_video.exists():
        raise HTTPException(status_code=404, detail="Session vidéo introuvable ou vidéo 30 FPS manquante.")

    output_annotated = session_dir / "annotated_30fps.mp4"

    try:
        model_path = video_engine.resolve_model_path(model)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    def sse_event_generator():
        for event in video_engine.process_video_generator(
            video_30fps_path=input_video,
            output_annotated_path=output_annotated,
            conf=conf,
            imgsz=imgsz,
            trail_length=trail_length,
            min_persistence_frames=min_persistence_frames,
            model_path=model_path,
            panorama=panorama,
            parts=parts
        ):
            if event["type"] == "complete":
                event["annotated_video_url"] = f"/api/v1/video/sessions/{session_id}/annotated_30fps.mp4"
                event["download_url"] = f"/api/v1/video/sessions/{session_id}/download"
                if event.get("panorama"):
                    base = f"/api/v1/video/sessions/{session_id}"
                    event["panorama"]["url"] = f"{base}/panorama.jpg"
                    if event["panorama"].get("has_annotated"):
                        event["panorama"]["annotated_url"] = f"{base}/panorama_annotated.jpg"
                
                # Sauvegarder le bilan complet dans la session
                try:
                    with open(session_dir / "results.json", "w", encoding="utf-8") as f:
                        json.dump(event, f, indent=2, default=str)
                except Exception:
                    pass

            payload = json.dumps(event, default=str)
            yield f"data: {payload}\n\n"

    return StreamingResponse(
        sse_event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )


@video_router.get("/sessions/{session_id}/download")
def download_annotated_video(session_id: str):
    """Téléchargement direct du fichier MP4 annoté à 30 FPS."""
    file_path = _safe_session_dir(session_id) / "annotated_30fps.mp4"
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Vidéo annotée introuvable.")

    return FileResponse(
        path=str(file_path),
        media_type="video/mp4",
        filename=f"DentContext_Tracking_{session_id}_30fps.mp4"
    )


@video_router.get("/sessions/{session_id}/{filename}")
def get_session_video(session_id: str, filename: str, request: Request):
    """
    Sert les vidéos (originale 30 FPS ou annotée) avec support du streaming HTTP Range (code 206)
    pour lecture fluide, pause et recherche (scrubbing) instantanés dans le navigateur.
    """
    if filename not in ALLOWED_SESSION_FILES:
        raise HTTPException(status_code=404, detail="Fichier inconnu.")
    file_path = _safe_session_dir(session_id) / filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Vidéo introuvable dans cette session.")

    return FileResponse(
        path=str(file_path),
        media_type="image/jpeg" if filename.endswith(".jpg") else "video/mp4",
        headers={"Accept-Ranges": "bytes", "Cache-Control": "no-cache"}
    )


@video_router.post("/frame")
async def infer_single_frame(request: Request):
    """
    Inférence YOLO sur une frame webcam unique (base64 JPEG).
    Exécuté directement sur la puce IA locale (Apple Silicon MPS / GPU).
    Retourne les boîtes détectées, l'étalonnage ArUco et la frame annotée.
    """
    try:
        content_type = request.headers.get("content-type", "")
        if content_type.startswith("image/"):
            # Format rapide : JPEG binaire brut, paramètres en query string (~33 % plus léger que base64)
            img_bytes = await request.body()
            q = request.query_params
            conf = float(q.get("conf", 0.18))
            imgsz = int(q.get("imgsz", 640))
            return_annotated = q.get("return_annotated", "false").lower() in ("1", "true", "yes")
        else:
            body = await request.json()
            image_b64 = body.get("image", "")
            conf = float(body.get("conf", 0.18))
            imgsz = int(body.get("imgsz", 640))
            return_annotated = bool(body.get("return_annotated", True))

            # Décoder base64 → numpy array BGR
            if "," in image_b64:
                image_b64 = image_b64.split(",", 1)[1]
            try:
                img_bytes = _base64.b64decode(image_b64)
            except Exception:
                raise HTTPException(status_code=400, detail="Image base64 invalide.")
        if not img_bytes:
            raise HTTPException(status_code=400, detail="Image vide.")
        conf = min(max(conf, 0.01), 0.99)
        imgsz = min(max(imgsz, 160), 1536)

        # Tout le travail lourd tourne dans un thread : la boucle asyncio reste libre
        # (sinon chaque frame webcam bloquait le serveur entier, flux SSE compris).
        return await run_in_threadpool(_infer_frame_sync, img_bytes, conf, imgsz, return_annotated)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur inférence frame : {str(e)}")


def _infer_frame_sync(img_bytes: bytes, conf: float, imgsz: int, return_annotated: bool):
    try:
        arr = _np.frombuffer(img_bytes, dtype=_np.uint8)
        frame = _cv2.imdecode(arr, _cv2.IMREAD_COLOR)

        if frame is None:
            raise HTTPException(status_code=400, detail="Image invalide.")

        h, w = frame.shape[:2]

        with _frame_infer_lock:
            # 1. Étalonnage ArUco métrique direct
            # Recherche ArUco complète 1 frame sur 8 seulement (≈100 ms) ; sinon passe rapide (≈12 ms)
            _live_frame_counter[0] += 1
            aruco_tags = video_engine.detect_aruco_tags(frame, full_search=(_live_frame_counter[0] % 8 == 1))
            current_scale = aruco_tags[0]["mm_per_pixel"] if aruco_tags else None

            # 2. Inférence YOLO sur puce IA locale (MPS / Metal)
            coreml_model, coreml_imgsz = _get_live_coreml()
            use_coreml = coreml_model is not None and imgsz == coreml_imgsz
            t_start = time.perf_counter()
            if use_coreml:
                res = coreml_model.predict(
                    source=frame, conf=conf, imgsz=coreml_imgsz, verbose=False,
                    augment=False, agnostic_nms=True, max_det=200
                )
            elif video_engine.model is None:
                raise HTTPException(status_code=503, detail=NO_MODEL_MESSAGE)
            else:
                res = video_engine.model.predict(
                    source=frame,
                    conf=conf,
                    imgsz=imgsz,
                    device=video_engine.device,
                    verbose=False,
                    augment=False,
                    agnostic_nms=True,
                    max_det=200
                )
            infer_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
        fps = round(1000.0 / max(1.0, infer_ms), 1)
        
        boxes = []
        annotated = frame.copy() if return_annotated else None
        
        # Dessiner ArUco si présent
        if annotated is not None and aruco_tags:
            for tag in aruco_tags:
                c = tag.get("corners", [])
                if len(c) == 4:
                    pts = _np.array(c, dtype=_np.int32).reshape((-1, 1, 2))
                    _cv2.polylines(annotated, [pts], isClosed=True, color=(16, 185, 129), thickness=2, lineType=_cv2.LINE_AA)
                    tag_lbl = f"ArUco #{tag['tag_id']} [30mm]"
                    _cv2.putText(annotated, tag_lbl, (int(tag["center_x"]), int(tag["center_y"])),
                                 _cv2.FONT_HERSHEY_SIMPLEX, 0.48, (52, 211, 153), 1, _cv2.LINE_AA)

        if res and len(res) > 0 and res[0].boxes is not None:
            for idx, box in enumerate(res[0].boxes):
                coords = box.xyxy[0].cpu().numpy().astype(int)
                b_conf = float(box.conf[0].cpu().numpy())
                x1, y1, x2, y2 = int(coords[0]), int(coords[1]), int(coords[2]), int(coords[3])
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2
                bw = max(1, x2 - x1)
                bh = max(1, y2 - y1)

                m = measure_box_mm([x1, y1, x2, y2], aruco_tags, video_engine.TAG_PHYSICAL_SIZE_MM)
                real_size_mm = m["real_size_mm"]
                real_size_cm = m["real_size_cm"]

                boxes.append({
                    "id": idx + 1,
                    "box": [x1, y1, x2, y2],
                    "conf": round(b_conf, 3),
                    "cx": cx,
                    "cy": cy,
                    "width": bw,
                    "height": bh,
                    "real_size_mm": real_size_mm,
                    "real_size_cm": real_size_cm,
                    "scale_calibrated": current_scale is not None,
                    "measure_reliable": m["measure_reliable"]
                })

                if annotated is not None:
                    # Boîte rouge vif néon
                    _cv2.rectangle(annotated, (x1, y1), (x2, y2), (68, 68, 239), 2, _cv2.LINE_AA)
                    lbl = f"Bosse #{idx+1} • {int(b_conf*100)}%"
                    if real_size_mm:
                        lbl += f" • Ø{real_size_mm}mm"
                    _cv2.putText(annotated, lbl, (x1, max(y1 - 8, 12)),
                                 _cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, _cv2.LINE_AA)
        
        annotated_b64 = ""
        if annotated is not None:
            _, buf = _cv2.imencode(".jpg", annotated, [_cv2.IMWRITE_JPEG_QUALITY, 80])
            annotated_b64 = "data:image/jpeg;base64," + _base64.b64encode(buf.tobytes()).decode("utf-8")
        
        if use_coreml:
            device_label = "CoreML • Apple Neural Engine"
        elif video_engine.device == "mps":
            device_label = "Apple Silicon MPS (GPU)"
        else:
            device_label = video_engine.device.upper()

        return {
            "boxes": boxes,
            "count": len(boxes),
            "device": "coreml" if use_coreml else video_engine.device,
            "device_label": device_label,
            "imgsz_used": coreml_imgsz if use_coreml else imgsz,
            "inference_ms": infer_ms,
            "fps": fps,
            "width": w,
            "height": h,
            "aruco_calibrated": bool(aruco_tags),
            "aruco_tags": aruco_tags,
            "scale_mm_per_pixel": current_scale,
            "annotated_image": annotated_b64
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur inférence frame : {str(e)}")
