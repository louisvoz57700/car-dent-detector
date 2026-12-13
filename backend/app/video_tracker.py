"""
DentContext AI - Moteur de Tracking Vidéo 30 FPS & Détection de Bosses Live
Ce module standardise toute vidéo automobile à 30 FPS, applique le suivi multi-objets (ByteTrack)
et génère les trajectoires ("tracs") visuelles ainsi qu'un flux d'analyse en temps réel.
"""

import os
import sys
import time
import json
import uuid
import shutil
import base64
import subprocess
from pathlib import Path
from collections import deque, defaultdict
from .detector import NO_MODEL_MESSAGE
from .measure import measure_box_mm
from .video_scene import VideoSceneAnalyzer, draw_panorama_annotations
from typing import Dict, Any, List, Tuple, Optional, Generator

import cv2
import numpy as np
import imageio_ffmpeg
from ultralytics import YOLO


WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
STORAGE_VIDEOS_DIR = Path(__file__).resolve().parent.parent / "storage" / "videos"
STORAGE_VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
# BoT-SORT + compensation du mouvement caméra (GMC) : filmer en marchant le long de la voiture
# ne fait plus « sauter » les identifiants. L'ancien réglage ByteTrack reste dans dent_tracker.yaml.
TRACKER_CONFIG_PATH = Path(__file__).resolve().parent / "dent_tracker_botsort.yaml"

# Palette de couleurs néon contrastées pour distinguer les identifiants de trajectoires (tracs)
PALETTE_TRACKS = [
    (248, 189, 56),   # Cyan (#38BDF8)
    (11, 158, 245),   # Ambre (#F59E0B)
    (129, 185, 16),   # Émeraude (#10B981)
    (247, 85, 168),   # Violet Néon (#A855F7)
    (153, 72, 236),   # Rose Fuchsia (#EC4899)
    (246, 130, 59),   # Bleu Électrique (#3B82F6)
    (22, 115, 249),   # Orange Vif (#F97316)
    (68, 68, 239),    # Rouge Corail (#EF4444)
]


def get_track_color(track_id: int) -> Tuple[int, int, int]:
    """Retourne une couleur BGR unique et vibrante pour chaque track_id."""
    return PALETTE_TRACKS[abs(int(track_id)) % len(PALETTE_TRACKS)]


def convert_video_to_30fps(
    input_path: Path,
    output_path: Path,
    target_fps: int = 30,
    max_dim: int = 1280
) -> Dict[str, Any]:
    """
    Standardise rigoureusement une vidéo à 30 FPS constants (CBR)
    avec encodage H.264 (yuv420p) et drapeau +faststart pour compatibilité web immédiate.
    """
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Commande FFmpeg pour forcer 30 FPS constants et redimensionner intelligemment
    cmd = [
        ffmpeg_exe, "-y",
        "-i", str(input_path),
        "-r", str(target_fps),
        "-filter:v", f"fps={target_fps},scale='min({max_dim},iw)':-2",
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "22",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        "-an",
        str(output_path)
    ]

    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0 or not output_path.exists():
        raise RuntimeError(f"Erreur de conversion 30 FPS : {proc.stderr[:400]}")

    # Récupérer les métadonnées de la vidéo convertie
    cap = cv2.VideoCapture(str(output_path))
    if not cap.isOpened():
        raise RuntimeError("Impossible de lire la vidéo standardisée 30 FPS.")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or target_fps)
    duration_sec = round(total_frames / max(1.0, fps), 2)
    cap.release()

    return {
        "width": width,
        "height": height,
        "fps": 30.0,
        "total_frames": total_frames,
        "duration_sec": duration_sec,
        "file_size": output_path.stat().st_size
    }


class DentVideoTrackerEngine:
    """Moteur de détection et tracking temps réel de bosses avec YOLO et ByteTrack."""

    def __init__(self, model_path: Optional[str] = None):
        if model_path is None:
            candidates = [
                WORKSPACE_ROOT / "backend" / "models" / "NEW.pt",
                WORKSPACE_ROOT / "backend" / "models" / "new_train.pt",
                WORKSPACE_ROOT / "new_train.pt",
                WORKSPACE_ROOT / "backend" / "models" / "yolo26s_dents_box.pt",
                WORKSPACE_ROOT / "backend" / "models" / "yolo26s_dents.pt",
                # À défaut : n'importe quel autre modèle de bosses présent dans backend/models/
                *sorted(p for p in (WORKSPACE_ROOT / "backend" / "models").glob("*.pt") if p.name != "car_parts_seg.pt")
            ]
            for c in candidates:
                if c.exists():
                    self.model_path = str(c.resolve())
                    break
            else:
                self.model_path = str((WORKSPACE_ROOT / "backend" / "models" / "new_train.pt").resolve())
        else:
            self.model_path = model_path

        import torch
        if torch.backends.mps.is_available():
            self.device = "mps"
        elif torch.cuda.is_available():
            self.device = "cuda"
        else:
            self.device = "cpu"

        print(f"[DentVideoTrackerEngine] Chargement modèle YOLO depuis {self.model_path} sur {self.device}...")
        if os.path.exists(self.model_path):
            self.model = YOLO(self.model_path, task="detect")
        else:
            self.model = None   # le serveur démarre quand même ; l'analyse vidéo renverra un message clair
            print(f"[DentVideoTrackerEngine] {NO_MODEL_MESSAGE}")
        self.tracker_cfg = str(TRACKER_CONFIG_PATH)
        self._last_loaded_mtime = os.path.getmtime(self.model_path) if os.path.exists(self.model_path) else 0

        # Configuration & Détecteurs ArUco pour étalonnage métrique en direct (30 mm)
        self.ALLOWED_ARUCO_IDS = {0, 1, 2}
        self.TAG_PHYSICAL_SIZE_MM = 30.0  # 3.0 cm = 30.0 mm
        self.aruco_detectors = []
        if hasattr(cv2, "aruco"):
            params = cv2.aruco.DetectorParameters()
            params.adaptiveThreshWinSizeMin = 3
            params.adaptiveThreshWinSizeMax = 25
            params.adaptiveThreshWinSizeStep = 8
            for d_id in [
                cv2.aruco.DICT_4X4_50,
                cv2.aruco.DICT_4X4_100,
                cv2.aruco.DICT_5X5_50,
                cv2.aruco.DICT_6X6_50,
                cv2.aruco.DICT_ARUCO_ORIGINAL
            ]:
                try:
                    dict_obj = cv2.aruco.getPredefinedDictionary(d_id)
                    self.aruco_detectors.append((d_id, cv2.aruco.ArucoDetector(dict_obj, params)))
                except Exception:
                    pass

    def _aruco_parse(self, corners, ids, seen_ids: set) -> List[Dict[str, Any]]:
        tags: List[Dict[str, Any]] = []
        if ids is None or len(ids) == 0:
            return tags
        for idx, tag_id_raw in enumerate(ids.flatten()):
            tag_id = int(tag_id_raw)
            if tag_id not in self.ALLOWED_ARUCO_IDS or tag_id in seen_ids:
                continue
            c = corners[idx][0]  # shape (4, 2)
            side_px = float(np.mean([np.linalg.norm(c[(i + 1) % 4] - c[i]) for i in range(4)]))
            if side_px < 8.0:
                continue
            tags.append({
                "tag_id": tag_id,
                "center_x": round(float(np.mean(c[:, 0])), 1),
                "center_y": round(float(np.mean(c[:, 1])), 1),
                "side_pixels": round(side_px, 1),
                "physical_size_mm": self.TAG_PHYSICAL_SIZE_MM,
                "mm_per_pixel": round(self.TAG_PHYSICAL_SIZE_MM / max(1.0, side_px), 4),
                "corners": [[round(float(pt[0]), 1), round(float(pt[1]), 1)] for pt in c]
            })
            seen_ids.add(tag_id)
        return tags

    def detect_aruco_tags(self, frame_bgr: np.ndarray, full_search: bool = True) -> List[Dict[str, Any]]:
        """
        Détecte les tags ArUco d'étalonnage métrique (IDs {0, 1, 2} • 30 mm).

        Optimisé pour le temps réel (mesuré : 117 ms → ~12 ms par frame) :
          • le dictionnaire qui a fonctionné la dernière fois est essayé en premier, seul ;
          • la recherche complète (5 dictionnaires + passe CLAHE) n'a lieu que si
            full_search=True — en vidéo/direct, l'appelant ne la demande qu'une frame sur N.
        """
        if not hasattr(cv2, "aruco") or not self.aruco_detectors:
            return []

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        seen_ids: set = set()
        pref = getattr(self, "_aruco_pref_idx", None)

        # 1. Passe rapide : dernier dictionnaire gagnant
        if pref is not None and pref < len(self.aruco_detectors):
            try:
                corners, ids, _ = self.aruco_detectors[pref][1].detectMarkers(gray)
                tags = self._aruco_parse(corners, ids, seen_ids)
                if tags:
                    return tags
            except Exception:
                pass

        if not full_search:
            return []

        # 2. Recherche complète, puis passe CLAHE (faible luminosité)
        images = [gray]
        try:
            images.append(cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(gray))
        except Exception:
            pass
        for img in images:
            for d_idx, (_, detector) in enumerate(self.aruco_detectors):
                if d_idx == pref and img is gray:
                    continue  # déjà testé à l'étape 1
                try:
                    corners, ids, _ = detector.detectMarkers(img)
                    tags = self._aruco_parse(corners, ids, seen_ids)
                    if tags:
                        self._aruco_pref_idx = d_idx
                        return tags
                except Exception:
                    pass
        return []

    def resolve_model_path(self, model_name: Optional[str]) -> str:
        """
        Résout un nom de modèle choisi dans l'interface (ex. 'NEW.pt') vers son chemin.
        Cherche dans backend/models puis à la racine du projet. Lève ValueError si invalide.
        """
        name = (model_name or "").strip()
        if not name or name == "default":
            return self.model_path
        # Nom de fichier simple uniquement (pas de chemin, pas de traversée)
        if Path(name).name != name or not name.lower().endswith(".pt"):
            raise ValueError(f"Nom de modèle invalide : {name}")
        for base in (WORKSPACE_ROOT / "backend" / "models", WORKSPACE_ROOT):
            candidate = base / name
            if candidate.is_file():
                return str(candidate.resolve())
        raise ValueError(f"Modèle introuvable : {name}")

    def _check_and_reload_if_updated(self):
        """Vérifie si le fichier de poids du modèle a été mis à jour et le recharge à chaud."""
        try:
            if os.path.exists(self.model_path):
                current_mtime = os.path.getmtime(self.model_path)
                if current_mtime > self._last_loaded_mtime:
                    print(f"[DentVideoTrackerEngine] Nouveau modèle détecté sur disque ({current_mtime} > {self._last_loaded_mtime}). Rechargement à chaud...")
                    self.model = YOLO(self.model_path, task="detect")
                    self._last_loaded_mtime = current_mtime
        except Exception as e:
            print(f"[DentVideoTrackerEngine] Erreur reload automatique : {e}")

    def process_video_generator(
        self,
        video_30fps_path: Path,
        output_annotated_path: Path,
        conf: float = 0.18,
        imgsz: int = 1024,
        trail_length: int = 35,
        min_persistence_frames: int = 3,
        target_preview_width: int = 720,
        model_path: Optional[str] = None,
        panorama: bool = True,
        parts: bool = True
    ) -> Generator[Dict[str, Any], None, None]:
        """
        Générateur temps réel d'inférence vidéo :
        - Lit la vidéo à 30 FPS frame par frame.
        - Applique ByteTrack avec persistance d'identifiants de bosses.
        - Filtre anti-faux reflets : requiert une présence d'au moins min_persistence_frames (3-4 frames / ~100ms) pour afficher et comptabiliser une bosse.
        - Trace les boîtes, badges d'identifiants et lignes de trajectoires dynamiques ("tracs").
        - Encode la vidéo finale MP4 H.264 via un sous-processus FFmpeg.
        - Yield en streaming direct chaque frame et ses métadonnées pour l'affichage live web.
        """
        self._check_and_reload_if_updated()
        model_path = model_path or self.model_path
        model_name = Path(model_path).name
        if not os.path.exists(model_path):
            yield {"type": "error", "message": NO_MODEL_MESSAGE}
            return
        print(f"[DentVideoTrackerEngine] Tracking vidéo avec le modèle {model_name}")
        try:
            track_model = YOLO(model_path, task="detect")
        except Exception as e:
            yield {"type": "error", "message": f"Impossible de charger le modèle {model_name} : {e}"}
            return

        cap = cv2.VideoCapture(str(video_30fps_path))
        if not cap.isOpened():
            yield {"type": "error", "message": "Impossible d'ouvrir la vidéo 30 FPS."}
            return

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = 30.0

        # Initialiser l'encodeur FFmpeg pour la vidéo annotée
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        ffmpeg_cmd = [
            ffmpeg_exe, "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-s", f"{w}x{h}",
            "-pix_fmt", "bgr24",
            "-r", "30",
            "-i", "-",
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-crf", "22",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            "-an",
            str(output_annotated_path)
        ]

        writer_proc = subprocess.Popen(
            ffmpeg_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE
        )

        # Panorama + pièces de carrosserie + réidentification globale (voir video_scene.py)
        scene = None
        if panorama or parts:
            try:
                scene = VideoSceneAnalyzer(w, h, enable_panorama=panorama, enable_parts=parts)
            except Exception as e:
                print(f"[DentVideoTrackerEngine] Analyse de scène désactivée : {e}")

        track_history: Dict[int, deque] = defaultdict(lambda: deque(maxlen=trail_length))
        track_hits: Dict[int, int] = defaultdict(int)
        confirmed_track_ids: set = set()
        tracked_summary: Dict[int, Dict[str, Any]] = {}
        # Numéros lisibles : le traceur numérote aussi les pistes jamais confirmées (#8741…) ;
        # on affiche 1, 2, 3… dans l'ordre de confirmation.
        display_ids: Dict[int, int] = {}
        frame_idx = 0
        start_time = time.time()
        writer_ok = True

        # Mémoire et étalonnage métrique ArUco (ID 0, 1, 2 • 30mm)
        last_known_scale_mm_per_px = None
        last_known_aruco_tags = []
        last_aruco_seen_frame = -999
        has_any_aruco_ever = False

        # Événement initial
        yield {
            "type": "init",
            "model": model_name,
            "total_frames": total_frames,
            "width": w,
            "height": h,
            "fps": fps
        }

        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                frame_idx += 1

                # 1. Détection des marqueurs ArUco métriques (IDs {0, 1, 2} • 30 mm)
                # Recherche complète 1 frame sur 10 tant qu'aucun tag n'est suivi (sinon passe rapide seule)
                aruco_tags = self.detect_aruco_tags(
                    frame, full_search=(frame_idx - last_aruco_seen_frame <= 1) or (frame_idx % 10 == 1)
                )
                if aruco_tags:
                    has_any_aruco_ever = True
                    last_known_aruco_tags = aruco_tags
                    last_known_scale_mm_per_px = aruco_tags[0]["mm_per_pixel"]
                    last_aruco_seen_frame = frame_idx
                    current_scale = aruco_tags[0]["mm_per_pixel"]
                    is_scale_active = True
                elif last_known_scale_mm_per_px is not None and (frame_idx - last_aruco_seen_frame) < 90:
                    # Persistance temporelle de l'échelle sur 3 secondes (90 frames à 30 FPS)
                    current_scale = last_known_scale_mm_per_px
                    is_scale_active = True
                else:
                    current_scale = None
                    is_scale_active = False

                # Inférence YOLO avec suivi d'objet (tracker ByteTrack)
                # Instance dédiée à cette vidéo : l'état ByteTrack ne fuit ni vers une autre
                # session vidéo, ni vers l'inférence webcam (/frame) qui utilise self.model.
                res = track_model.track(
                    source=frame,
                    persist=True,
                    conf=conf,
                    imgsz=imgsz,
                    device=self.device,
                    tracker=self.tracker_cfg,
                    verbose=False
                )

                boxes_data = []
                active_ids = []

                if len(res) > 0 and res[0].boxes is not None and len(res[0].boxes) > 0:
                    r = res[0]
                    for box in r.boxes:
                        coords = box.xyxy[0].cpu().numpy().astype(int)
                        b_conf = float(box.conf[0].cpu().numpy())
                        
                        # Boîte pas encore associée à un track ByteTrack : ignorée
                        # (sinon toutes ces boîtes partageaient l'id 1 et faussaient le comptage)
                        if box.id is None:
                            continue
                        track_id = int(box.id[0].cpu().numpy())

                        x1, y1, x2, y2 = coords
                        cx = int((x1 + x2) / 2)
                        cy = int((y1 + y2) / 2)
                        bw = float(max(1, x2 - x1))
                        bh = float(max(1, y2 - y1))

                        # Évaluation métrique de la taille (homographie du tag ArUco visible)
                        real_size_mm = None
                        real_size_cm = None
                        calib_tag_id = None
                        scale_calibrated = False
                        measure_reliable = False

                        if aruco_tags:
                            m = measure_box_mm([x1, y1, x2, y2], aruco_tags, self.TAG_PHYSICAL_SIZE_MM)
                            real_size_mm = m["real_size_mm"]
                            real_size_cm = m["real_size_cm"]
                            calib_tag_id = m["calibration_tag_id"]
                            scale_calibrated = m["scale_calibrated"]
                            measure_reliable = m["measure_reliable"]
                        elif is_scale_active and current_scale:
                            # Tag plus visible : la caméra a pu bouger → échelle mémorisée = estimation seulement
                            diam_mm = round(max(bw, bh) * current_scale, 1)
                            real_size_mm = diam_mm
                            real_size_cm = round(diam_mm / 10.0, 1)
                            calib_tag_id = last_known_aruco_tags[0]["tag_id"] if last_known_aruco_tags else None
                            scale_calibrated = True

                        # Enregistrement du point central dans l'historique du tracé ("trac")
                        track_history[track_id].append((cx, cy))
                        track_hits[track_id] += 1

                        # Filtre de persistance temporelle : il faut au moins min_persistence_frames (ex: 3-4 frames ~100ms)
                        # pour être confirmé comme une vraie bosse et non un reflet éphémère
                        if track_hits[track_id] >= min_persistence_frames:
                            confirmed_track_ids.add(track_id)
                            if track_id not in display_ids:
                                display_ids[track_id] = len(display_ids) + 1
                            active_ids.append(track_id)

                            # Mise à jour du résumé d'audit pour cette bosse confirmée
                            if track_id not in tracked_summary:
                                # Découpage d'une vignette de la bosse
                                crop_margin = 20
                                cx1 = max(0, x1 - crop_margin)
                                cy1 = max(0, y1 - crop_margin)
                                cx2 = min(w, x2 + crop_margin)
                                cy2 = min(h, y2 + crop_margin)
                                crop_img = frame[cy1:cy2, cx1:cx2]
                                crop_b64 = ""
                                if crop_img.size > 0:
                                    _, buf = cv2.imencode(".jpg", crop_img, [cv2.IMWRITE_JPEG_QUALITY, 80])
                                    crop_b64 = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("utf-8")

                                tracked_summary[track_id] = {
                                    "track_id": track_id,
                                    "label": f"Bosse #{track_id}",
                                    "first_frame": frame_idx,
                                    "first_timecode": format_timecode(frame_idx, fps),
                                    "last_frame": frame_idx,
                                    "last_timecode": format_timecode(frame_idx, fps),
                                    "frame_count": 1,
                                    "conf_sum": float(b_conf),
                                    "max_confidence": round(b_conf, 2),
                                    "last_box": [int(x1), int(y1), int(x2), int(y2)],
                                    "measure_reliable": measure_reliable,
                                    "best_box": [int(x1), int(y1), int(x2), int(y2)],
                                    "crop_thumbnail": crop_b64,
                                    "color_hex": bgr_to_hex(get_track_color(track_id)),
                                    "real_size_mm": real_size_mm,
                                    "real_size_cm": real_size_cm,
                                    "scale_calibrated": scale_calibrated,
                                    "calibration_tag_id": calib_tag_id
                                }
                            else:
                                st = tracked_summary[track_id]
                                st["last_frame"] = frame_idx
                                st["last_timecode"] = format_timecode(frame_idx, fps)
                                st["frame_count"] += 1
                                st["conf_sum"] += float(b_conf)
                                st["last_box"] = [int(x1), int(y1), int(x2), int(y2)]
                                # Priorité aux mesures fiables (bosse proche du tag), puis aux plus confiantes
                                better_measure = scale_calibrated and (
                                    not st.get("scale_calibrated")
                                    or (measure_reliable and not st.get("measure_reliable"))
                                    or (measure_reliable == st.get("measure_reliable") and b_conf >= st.get("max_confidence", 0.0))
                                )
                                if better_measure:
                                    st["real_size_mm"] = real_size_mm
                                    st["real_size_cm"] = real_size_cm
                                    st["scale_calibrated"] = True
                                    st["measure_reliable"] = measure_reliable
                                    st["calibration_tag_id"] = calib_tag_id
                                if b_conf > st["max_confidence"]:
                                    st["max_confidence"] = round(b_conf, 2)
                                    st["best_box"] = [int(x1), int(y1), int(x2), int(y2)]

                            boxes_data.append({
                                "track_id": track_id,
                                "display_id": display_ids[track_id],
                                "box": [int(x1), int(y1), int(x2), int(y2)],
                                "center": [cx, cy],
                                "conf": round(b_conf, 2),
                                "real_size_mm": real_size_mm,
                                "real_size_cm": real_size_cm,
                                "scale_calibrated": scale_calibrated,
                                "measure_reliable": measure_reliable,
                                "calibration_tag_id": calib_tag_id
                            })

                if scene is not None:
                    scene.observe(frame, frame_idx, boxes_data, aruco_tags)

                # Dessiner les éléments visuels sur la frame (uniquement les bosses confirmées)
                annotated_frame = frame.copy()
                draw_live_hud_and_tracks(
                    frame=annotated_frame,
                    boxes_data=boxes_data,
                    track_history=track_history,
                    confirmed_track_ids=confirmed_track_ids,
                    frame_idx=frame_idx,
                    total_frames=total_frames,
                    fps=fps,
                    unique_dents_count=len(tracked_summary),
                    aruco_tags=aruco_tags,
                    current_scale=current_scale
                )

                # Écriture dans le pipe FFmpeg pour générer la vidéo annotée finale
                if writer_ok and writer_proc.stdin:
                    try:
                        writer_proc.stdin.write(annotated_frame.tobytes())
                    except Exception as e:
                        # FFmpeg s'est arrêté : on continue le live sans spammer les logs à chaque frame
                        writer_ok = False
                        print(f"[DentVideoTrackerEngine] Erreur écriture pipe vidéo (encodage désactivé) : {e}")

                # Génération de la miniature live pour le streaming web
                preview_h = int(h * target_preview_width / w)
                preview_frame = cv2.resize(annotated_frame, (target_preview_width, preview_h), interpolation=cv2.INTER_LINEAR)
                _, buf = cv2.imencode(".jpg", preview_frame, [cv2.IMWRITE_JPEG_QUALITY, 78])
                b64_frame = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("utf-8")

                now = time.time()
                elapsed = max(0.001, now - start_time)
                live_fps = round(frame_idx / elapsed, 1)

                yield {
                    "type": "frame",
                    "frame_idx": frame_idx,
                    "total_frames": total_frames,
                    "progress_pct": round((frame_idx / max(1, total_frames)) * 100, 1),
                    "timecode": format_timecode(frame_idx, fps),
                    "live_fps": live_fps,
                    "active_dents_count": len(boxes_data),
                    "unique_dents_count": len(tracked_summary),
                    "aruco_calibrated": is_scale_active,
                    "aruco_tags": aruco_tags,
                    "scale_mm_per_pixel": current_scale,
                    "active_tracks": [
                        {
                            "id": b["track_id"],
                            "display_id": b.get("display_id"),
                            "conf": b["conf"],
                            "box": b["box"],
                            "real_size_mm": b.get("real_size_mm"),
                            "real_size_cm": b.get("real_size_cm"),
                            "scale_calibrated": b.get("scale_calibrated", False)
                        }
                        for b in boxes_data
                    ],
                    "image": b64_frame
                }

        finally:
            cap.release()
            if writer_proc.stdin:
                try:
                    writer_proc.stdin.close()
                except Exception:
                    pass
            writer_proc.wait()

        # ------------------------------------------------------------------ scène : panorama, pièces
        scene_res: Dict[str, Any] = {}
        if scene is not None:
            yield {"type": "finalizing", "message": "Reconstruction du panorama et des pièces de carrosserie…"}
            try:
                scene_res = scene.finalize(output_annotated_path.parent)
            except Exception as e:
                print(f"[DentVideoTrackerEngine] Erreur analyse de scène : {e}")
                scene_res = {}

        # 1) Fusion GLOBALE : même position sur le panorama, jamais visibles ensemble → même bosse
        global_merged = 0
        merge_map = scene_res.get("merge_map") or {}
        print(f"[DentVideoTrackerEngine] {len(tracked_summary)} tracks confirmés avant fusion "
              f"({len(set(merge_map.values()))} groupes panorama sur {len(merge_map)} tracks projetés)")
        if merge_map:
            groups: Dict[int, List[int]] = defaultdict(list)
            for tid, rep_id in merge_map.items():
                if tid in tracked_summary:
                    groups[rep_id].append(tid)
            for rep_id, members in groups.items():
                members.sort(key=lambda t: tracked_summary[t]["first_frame"])
                target = tracked_summary[members[0]]
                for t in members[1:]:
                    _absorb_track(target, tracked_summary.pop(t))
                    global_merged += 1

        # 2) Fusion LOCALE (petits trous d'1 s au même endroit de l'image) pour le reste
        unique_dents_list, merged_count = merge_fragmented_tracks(
            sorted(list(tracked_summary.values()), key=lambda d: d["first_frame"])
        )
        merged_count += global_merged
        for d in unique_dents_list:
            d["mean_confidence"] = round(d["conf_sum"] / max(1, d["frame_count"]), 3)
            # Bosse brève ET peu confiante en moyenne → probablement un reflet passager
            d["low_confidence"] = bool(
                d["frame_count"] < max(min_persistence_frames * 2, 8) and d["mean_confidence"] < max(0.30, conf * 1.5)
            )
            d.pop("conf_sum", None)
            d.pop("last_box", None)
        # Numérotation finale 1..N dans l'ordre d'apparition (après fusions)
        unique_dents_list.sort(key=lambda d: d["first_frame"])
        for i, d in enumerate(unique_dents_list, start=1):
            d["display_id"] = i
            d["label"] = f"Bosse #{i}"

        # 3) Pièce de carrosserie + position panorama de chaque bosse unique
        projections = scene_res.get("projections") or {}
        pano_info = scene_res.get("panorama")
        pano_w, pano_h = (pano_info or {}).get("size", [0, 0])
        for d in unique_dents_list:
            members = [d["track_id"]] + list(d.get("merged_track_ids", []))
            part = scene.part_for_tracks(members) if scene is not None else None
            if part:
                d.update(part)
            else:
                d.update({"part_name": None, "part_name_fr": None, "part_icon": None})
            pr = [projections[t] for t in members if t in projections]
            if pr and pano_w:
                best = max(pr, key=lambda p: p["n"])
                b = best["box"]
                d["pano_box"] = [round(v, 1) for v in b]
                d["pano_box_norm"] = [round(b[0] / pano_w, 4), round(b[1] / pano_h, 4),
                                      round(b[2] / pano_w, 4), round(b[3] / pano_h, 4)]
                d["pano_spread_px"] = round(best["spread"], 1)

        if pano_info and scene_res.get("pano_image") is not None:
            try:
                annotated_pano = draw_panorama_annotations(scene_res["pano_image"], unique_dents_list, scene_res.get("pano_parts"))
                cv2.imwrite(str(output_annotated_path.parent / "panorama_annotated.jpg"), annotated_pano,
                            [cv2.IMWRITE_JPEG_QUALITY, 88])
            except Exception as e:
                print(f"[DentVideoTrackerEngine] Panorama annoté impossible : {e}")

        kept_dents = [d for d in unique_dents_list if not d["low_confidence"]]

        # Synthèse par pièce (bosses retenues, hors reflets probables)
        parts_summary: Dict[str, Dict[str, Any]] = {}
        for d in kept_dents:
            key = d.get("part_name_fr") or "Pièce non identifiée"
            item = parts_summary.setdefault(key, {"name_fr": key, "icon": d.get("part_icon") or "🚗", "count": 0})
            item["count"] += 1

        measured = [d for d in kept_dents if d.get("real_size_mm")]

        # Événement de fin d'analyse
        yield {
            "type": "complete",
            "model": model_name,
            "total_frames": total_frames,
            "duration_sec": round(total_frames / max(1.0, fps), 2),
            "unique_dents_count": len(unique_dents_list),
            "unique_dents": unique_dents_list,
            "aruco_calibrated": has_any_aruco_ever,
            "scale_mm_per_pixel": last_known_scale_mm_per_px,
            # Bosses retenues (hors reflets probables) et combien ont une taille mesurée par tag ArUco
            "kept_dents_count": len(kept_dents),
            "measured_dents_count": len(measured),
            "unmeasured_dents_count": len(kept_dents) - len(measured),
            "low_confidence_dents_count": len(unique_dents_list) - len(kept_dents),
            "merged_tracks_count": merged_count,
            "global_merged_tracks_count": global_merged,
            "parts_summary": sorted(parts_summary.values(), key=lambda x: -x["count"]),
            "panorama": ({
                **pano_info,
                "quality": scene_res.get("quality"),
                "quality_ratio": scene_res.get("quality_ratio"),
                "parts_detected": [p.name_fr for p in (scene_res.get("pano_parts") or [])],
                "has_annotated": (output_annotated_path.parent / "panorama_annotated.jpg").exists(),
            } if pano_info else None),
            "scene_errors": scene_res.get("errors") or [],
        }


def merge_fragmented_tracks(
    dents: List[Dict[str, Any]],
    max_gap_frames: int = 30,
    max_center_dist_ratio: float = 1.2,
    max_size_ratio: float = 2.0,
) -> Tuple[List[Dict[str, Any]], int]:
    """
    ByteTrack attribue un nouvel id quand une bosse disparaît quelques frames (reflet, flou)
    puis réapparaît → la même bosse était comptée 2 fois. On fusionne un track B dans un
    track A si B démarre peu après la fin de A, au même endroit et avec une taille proche.
    (Hypothèse : la caméra bouge peu pendant le trou, d'où un délai max court : 1 s.)
    """
    def size_of(b):
        return max(1.0, b[2] - b[0]), max(1.0, b[3] - b[1])

    merged: List[Dict[str, Any]] = []
    n_merged = 0
    for d in dents:  # triés par first_frame
        target = None
        best_score = None
        fb = d.get("best_box")
        if fb:
            fcx, fcy = (fb[0] + fb[2]) / 2, (fb[1] + fb[3]) / 2
            fw, fh = size_of(fb)
            for a in merged:
                gap = d["first_frame"] - a["last_frame"]
                if gap <= 0 or gap > max_gap_frames:
                    continue
                lb = a.get("last_box") or a.get("best_box")
                lw, lh = size_of(lb)
                dist = float(np.hypot(fcx - (lb[0] + lb[2]) / 2, fcy - (lb[1] + lb[3]) / 2))
                ref = max(lw, lh, fw, fh)
                size_ratio = max(lw * lh, fw * fh) / max(1.0, min(lw * lh, fw * fh))
                if dist <= max_center_dist_ratio * ref and size_ratio <= max_size_ratio ** 2:
                    score = dist / ref + gap / max_gap_frames
                    if best_score is None or score < best_score:
                        best_score, target = score, a
        if target is None:
            merged.append(d)
            continue
        n_merged += 1
        _absorb_track(target, d)
    return merged, n_merged


def _absorb_track(target: Dict[str, Any], d: Dict[str, Any]) -> None:
    """Fusionne le résumé du track d dans target (même bosse physique)."""
    if d["last_frame"] > target["last_frame"]:
        target["last_frame"] = d["last_frame"]
        target["last_timecode"] = d["last_timecode"]
        target["last_box"] = d.get("last_box", d.get("best_box"))
    if d["first_frame"] < target["first_frame"]:
        target["first_frame"] = d["first_frame"]
        target["first_timecode"] = d["first_timecode"]
    target["frame_count"] += d["frame_count"]
    target["conf_sum"] = target.get("conf_sum", 0.0) + d.get("conf_sum", 0.0)
    ids = target.setdefault("merged_track_ids", [])
    ids.append(d["track_id"])
    ids.extend(d.get("merged_track_ids", []))
    if d["max_confidence"] > target["max_confidence"]:
        target["max_confidence"] = d["max_confidence"]
        target["best_box"] = d["best_box"]
        target["crop_thumbnail"] = d.get("crop_thumbnail") or target.get("crop_thumbnail")
    if d.get("scale_calibrated") and (not target.get("scale_calibrated") or (d.get("measure_reliable") and not target.get("measure_reliable"))):
        for k in ("real_size_mm", "real_size_cm", "scale_calibrated", "measure_reliable", "calibration_tag_id"):
            target[k] = d.get(k)


def draw_live_hud_and_tracks(
    frame: np.ndarray,
    boxes_data: List[Dict[str, Any]],
    track_history: Dict[int, deque],
    confirmed_track_ids: set,
    frame_idx: int,
    total_frames: int,
    fps: float,
    unique_dents_count: int,
    aruco_tags: Optional[List[Dict[str, Any]]] = None,
    current_scale: Optional[float] = None
):
    """Dessine les marqueurs ArUco, trajectoires ('tracs'), boîtes calibrées et bandeau HUD sur la frame."""
    h, w = frame.shape[:2]
    hud_h = 36

    # 0. Tracé haute précision des tags ArUco métriques (si détectés dans cette frame)
    if aruco_tags:
        for tag in aruco_tags:
            corners = tag.get("corners", [])
            if len(corners) == 4:
                pts = np.array(corners, dtype=np.int32).reshape((-1, 1, 2))
                # Polygone émeraude éclatant
                cv2.polylines(frame, [pts], isClosed=True, color=(16, 185, 129), thickness=2, lineType=cv2.LINE_AA)
                # Pastilles sur les 4 coins
                for pt in corners:
                    cv2.circle(frame, (int(pt[0]), int(pt[1])), 4, (52, 211, 153), -1, cv2.LINE_AA)

                # Badge étiquette ArUco
                tag_label = f"ArUco #{tag['tag_id']} [30mm | 1px={tag['mm_per_pixel']:.2f}mm]"
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.46
                thickness = 1
                (tw, th), baseline = cv2.getTextSize(tag_label, font, font_scale, thickness)
                bx = int(tag["center_x"] - tw / 2)
                by = int(tag["center_y"] - 14)
                bx = max(10, min(w - tw - 15, bx))
                by = max(hud_h + th + 10, by)

                cv2.rectangle(frame, (bx - 4, by - th - 4), (bx + tw + 6, by + 4), (6, 78, 59), -1)
                cv2.rectangle(frame, (bx - 4, by - th - 4), (bx + tw + 6, by + 4), (16, 185, 129), 1, cv2.LINE_AA)
                cv2.putText(frame, tag_label, (bx, by), font, font_scale, (236, 253, 245), thickness, cv2.LINE_AA)

    # 1. Tracé des trajectoires ("tracs") continues et dynamiques (uniquement pour les bosses confirmées)
    for track_id in confirmed_track_ids:
        points = track_history.get(track_id)
        if not points or len(points) < 2:
            continue
        color_bgr = get_track_color(track_id)
        num_pts = len(points)

        for i in range(1, num_pts):
            pt1 = points[i - 1]
            pt2 = points[i]
            # Effet de fondu progressif de la trajectoire
            alpha = float(i) / float(num_pts)
            thickness = max(1, int(1 + alpha * 2.5))
            faded_color = (
                int(color_bgr[0] * alpha),
                int(color_bgr[1] * alpha),
                int(color_bgr[2] * alpha)
            )
            cv2.line(frame, pt1, pt2, faded_color, thickness, cv2.LINE_AA)

    # 2. Encadrement des bosses actives dans la frame
    for item in boxes_data:
        track_id = item["track_id"]
        x1, y1, x2, y2 = item["box"]
        cx, cy = item["center"]
        conf = item["conf"]
        color_bgr = get_track_color(track_id)

        # Rectangle principal
        cv2.rectangle(frame, (x1, y1), (x2, y2), color_bgr, 2, cv2.LINE_AA)

        # Coins renforcés high-tech
        corner_len = max(8, min(24, int(min(x2 - x1, y2 - y1) * 0.25)))
        # Haut-Gauche
        cv2.line(frame, (x1, y1), (x1 + corner_len, y1), color_bgr, 3, cv2.LINE_AA)
        cv2.line(frame, (x1, y1), (x1, y1 + corner_len), color_bgr, 3, cv2.LINE_AA)
        # Haut-Droite
        cv2.line(frame, (x2, y1), (x2 - corner_len, y1), color_bgr, 3, cv2.LINE_AA)
        cv2.line(frame, (x2, y1), (x2, y1 + corner_len), color_bgr, 3, cv2.LINE_AA)
        # Bas-Gauche
        cv2.line(frame, (x1, y2), (x1 + corner_len, y2), color_bgr, 3, cv2.LINE_AA)
        cv2.line(frame, (x1, y2), (x1, y2 - corner_len), color_bgr, 3, cv2.LINE_AA)
        # Bas-Droite
        cv2.line(frame, (x2, y2), (x2 - corner_len, y2), color_bgr, 3, cv2.LINE_AA)
        cv2.line(frame, (x2, y2), (x2, y2 - corner_len), color_bgr, 3, cv2.LINE_AA)

        # Point central avec halo
        cv2.circle(frame, (cx, cy), 5, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), 9, color_bgr, 2, cv2.LINE_AA)

        # Badge Track ID & Confiance + Diamètre réel ArUco
        if item.get("scale_calibrated") and item.get("real_size_mm"):
            label_text = f"Bosse #{item.get('display_id', track_id)} • {int(conf * 100)}% • Ø {item['real_size_mm']}mm"
        else:
            label_text = f"Bosse #{item.get('display_id', track_id)} • {int(conf * 100)}%"

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.52
        thickness = 1
        (tw, th), baseline = cv2.getTextSize(label_text, font, font_scale, thickness)

        bx1 = x1
        by1 = max(hud_h + 2, y1 - th - 10)
        bx2 = bx1 + tw + 12
        by2 = by1 + th + 8

        # Fond semi-transparent pour le badge
        badge_bg = (20, 20, 25)
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), badge_bg, -1)
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), color_bgr, 1, cv2.LINE_AA)
        cv2.putText(frame, label_text, (bx1 + 6, by2 - 4), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)

    # 3. Bandeau supérieur HUD High-Tech DentContext AI
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, hud_h), (11, 19, 43), -1)
    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
    cv2.line(frame, (0, hud_h), (w, hud_h), (51, 65, 85), 1)

    timecode_str = format_timecode(frame_idx, fps)
    hud_left = f"DENTCONTEXT AI • TRACKING LIVE 30 FPS   |   {timecode_str} ({frame_idx}/{total_frames})"

    aruco_status = ""
    if aruco_tags:
        aruco_status = f"   |   🎯 ARUCO #{aruco_tags[0]['tag_id']} [30mm]"
    elif current_scale:
        aruco_status = f"   |   🎯 ARUCO: 1px={current_scale:.2f}mm"

    hud_right = f"ACTIVES: {len(boxes_data)}   |   TOTAL BOSSES: {unique_dents_count}{aruco_status}"

    cv2.putText(frame, hud_left, (16, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (56, 189, 248), 1, cv2.LINE_AA)
    (rw, _), _ = cv2.getTextSize(hud_right, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
    cv2.putText(frame, hud_right, (max(16, w - rw - 16), 23), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (16, 185, 129), 1, cv2.LINE_AA)


def format_timecode(frame_idx: int, fps: float) -> str:
    """Convertit un numéro de frame en format timecode MM:SS.CS."""
    total_sec = frame_idx / max(1.0, fps)
    mins = int(total_sec // 60)
    secs = int(total_sec % 60)
    centis = int((total_sec - int(total_sec)) * 100)
    return f"{mins:02d}:{secs:02d}.{centis:02d}"


def bgr_to_hex(color_bgr: Tuple[int, int, int]) -> str:
    """Convertit un triplet (B, G, R) en hexadécimal #RRGGBB."""
    return f"#{color_bgr[2]:02x}{color_bgr[1]:02x}{color_bgr[0]:02x}"


def generate_demo_video(target_path: Path) -> Path:
    """Génère la vidéo d'inspection de démonstration à 30 FPS si elle n'existe pas encore."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    if target_path.exists() and target_path.stat().st_size > 10000:
        return target_path

    # Utilise 5.jpg ou 25.jpg pour créer un travelling vidéo d'inspection fluide à 30 FPS
    source_img_candidates = [
        WORKSPACE_ROOT / "dataset" / "raw_images" / "5.jpg",
        WORKSPACE_ROOT / "dataset" / "raw_images" / "25.jpg",
        WORKSPACE_ROOT / "samples" / "bmw_grele.jpeg"
    ]
    img_path = next((p for p in source_img_candidates if p.exists()), None)
    if not img_path:
        raise FileNotFoundError("Aucune image source pour générer la vidéo de démonstration.")

    img = cv2.imread(str(img_path))
    h, w = img.shape[:2]

    # Génération d'une séquence de 90 frames (3.0 secondes à 30 FPS) simulant le balayage d'inspection carrosserie
    tmp_raw = target_path.parent / "__demo_tmp_raw.mp4"
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(tmp_raw), fourcc, 30.0, (w, h))

    for i in range(90):
        t = i / 90.0
        # Mouvement fluide horizontal et vertical doux avec variation de reflet
        dx = int(np.sin(t * np.pi * 2) * 35)
        dy = int(np.cos(t * np.pi) * 12)
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        shifted = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
        out.write(shifted)
    out.release()

    # Encodage standardisé H.264 30 FPS
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe, "-y",
        "-i", str(tmp_raw),
        "-r", "30",
        "-filter:v", "fps=30",
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "22",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(target_path)
    ]
    subprocess.run(cmd, check=True)
    if tmp_raw.exists():
        tmp_raw.unlink()

    return target_path
