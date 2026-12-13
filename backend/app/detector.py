"""
DentContext AI - Wrapper YOLO26s pour Détection & Classification Bounding Boxes
Modèle : yolo26s_dents.pt / yolo26s_dents_box.pt (Ultralytics YOLO, task="detect", imgsz=1024, conf=0.18)

Classe Unique :
- 0: bosse - Impact carrosserie - Rouge (#EF4444)
"""

import os
import io
import time
import base64
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional, Union

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from fastapi import HTTPException
from ultralytics import YOLO

from .schemas import BoundingBox, DentDetection
from .measure import measure_box_mm


NO_MODEL_MESSAGE = (
    "Aucun modèle de détection installé : place un fichier .pt dans backend/models/ puis relance le serveur "
    "(voir backend/models/README.md)."
)

# Définition des métadonnées de classe (Classe Unique : Bosse)
CLASS_METADATA = {
    0: {
        "name": "bosse",
        "label": "Bosse",
        "estimated_size": "Impact carrosserie",
        "color_hex": "#EF4444",  # Rouge vif contrasté
        "color_bgr": (68, 68, 239)
    }
}


class DentDetectorYOLO26s:
    """Wrapper pour l'inférence YOLO26s Détection haute résolution (imgsz=1024, task='detect')."""

    def __init__(self, model_path: Optional[str] = None):
        # Détection automatique du device optimal (MPS pour Apple Silicon, CUDA, ou CPU)
        if torch.backends.mps.is_available():
            self.device = "mps"
        elif torch.cuda.is_available():
            self.device = "cuda"
        else:
            self.device = "cpu"

        # Résolution du chemin du modèle
        if model_path is None:
            candidates = [
                Path(__file__).parent.parent / "models" / "NEW.pt",
                Path(__file__).parent.parent / "models" / "new_train.pt",
                Path(__file__).parent.parent.parent / "new_train.pt",
                Path("backend/models/NEW.pt"),
                Path("new_train.pt"),
                Path("backend/models/new_train.pt"),
                Path(__file__).parent.parent / "models" / "yolo26s_dents_box.pt",
                Path(__file__).parent.parent / "models" / "yolo26s_dents.pt",
                Path("backend/models/yolo26s_dents_box.pt"),
                Path("backend/models/yolo26s_dents.pt"),
                # À défaut : n'importe quel autre modèle de bosses présent dans backend/models/
                *sorted(p for p in (Path(__file__).parent.parent / "models").glob("*.pt") if p.name != "car_parts_seg.pt")
            ]
            for c in candidates:
                if c.exists():
                    self.model_path = str(c.resolve())
                    break
            else:
                self.model_path = "backend/models/new_train.pt"
        else:
            self.model_path = model_path

        print(f"[DentDetectorYOLO26s] Initialisation avec {self.model_path} sur {self.device} (task=detect)...")
        self.models_dir = Path(__file__).parent.parent / "models"
        self._models_cache: Dict[str, YOLO] = {}
        self.default_model_name = Path(self.model_path).name if self.model_path else "NEW.pt"
        self.model = None
        self.model_loaded = False
        self._last_loaded_mtime = 0
        self._load_model()
        if self.model is not None and self.model_loaded:
            self._models_cache[self.default_model_name] = self.model
        self.last_aruco_tags: List[Dict[str, Any]] = []
        self.ALLOWED_ARUCO_IDS = {0, 1, 2}
        self.TAG_PHYSICAL_SIZE_MM = 30.0  # 3.0 cm = 30.0 mm

    def list_available_models(self) -> List[Dict[str, Any]]:
        """Liste tous les modèles .pt disponibles dans /models avec NEW.pt en tête."""
        models: List[Dict[str, Any]] = []
        if self.models_dir.exists():
            for p in sorted(self.models_dir.glob("*.pt")):
                if p.name == "car_parts_seg.pt" or "segment" in p.name.lower():
                    continue
                try:
                    size_mb = round(p.stat().st_size / (1024 * 1024), 1)
                    models.append({
                        "filename": p.name,
                        "name": p.name,
                        "size_mb": size_mb,
                        "is_default": (p.name == self.default_model_name)
                    })
                except Exception:
                    pass

        # Vérifier aussi la racine du projet
        root_dir = Path(__file__).parent.parent.parent
        for root_pt in ["good_20-10.pt", "new_train.pt"]:
            p = root_dir / root_pt
            if p.exists() and not any(m["filename"] == p.name for m in models):
                try:
                    size_mb = round(p.stat().st_size / (1024 * 1024), 1)
                    models.append({
                        "filename": p.name,
                        "name": p.name,
                        "size_mb": size_mb,
                        "is_default": False
                    })
                except Exception:
                    pass

        models.sort(key=lambda m: (0 if m["filename"] == self.default_model_name else 1, m["filename"]))
        return models

    def get_model(self, model_name: Optional[str] = None) -> Tuple[Optional[YOLO], str]:
        """
        Retourne l'instance YOLO demandée avec mise en cache chaude en mémoire VRAM/RAM.
        Permet de switcher instantanément entre modèles ou de comparer 2 modèles sans rechargement.
        """
        target_name = (model_name or "").strip()
        if not target_name or target_name == "default":
            target_name = self.default_model_name

        # 1. Vérification du cache chaud
        if target_name in self._models_cache:
            return self._models_cache[target_name], target_name

        # 2. Résolution du chemin sur disque
        target_path = self.models_dir / target_name
        if not target_path.exists():
            root_path = Path(__file__).parent.parent.parent / target_name
            if root_path.exists():
                target_path = root_path
            else:
                target_path = Path(self.model_path)
                target_name = target_path.name
        if not target_path.exists():
            # Sans ce contrôle, une photo analysée sans modèle ressortirait « 0 bosse » : trompeur
            raise HTTPException(status_code=503, detail=NO_MODEL_MESSAGE)

        try:
            print(f"[DentDetectorYOLO26s] Mise en cache du modèle '{target_name}' ({target_path}) sur {self.device}...")
            yolo_inst = YOLO(str(target_path.resolve()), task="detect")
            self._models_cache[target_name] = yolo_inst
            return yolo_inst, target_name
        except Exception as e:
            print(f"[DentDetectorYOLO26s] Erreur chargement modèle '{target_name}': {e}")
            if self.model is not None:
                return self.model, self.default_model_name
            return None, target_name

    def _load_model(self):
        """Charge le modèle YOLO Détection par Bounding Boxes."""
        try:
            if os.path.exists(self.model_path):
                self.model = YOLO(self.model_path, task="detect")
                self.model_loaded = True
                self._last_loaded_mtime = os.path.getmtime(self.model_path)
                task_name = getattr(self.model, "task", "detect")
                print(f"[DentDetectorYOLO26s] Modèle Détection chargé avec succès : {self.model.names} (task: {task_name}, mtime: {self._last_loaded_mtime})")
            else:
                print(f"[DentDetectorYOLO26s] Attention : fichier {self.model_path} introuvable.")
                self.model_loaded = False
        except Exception as e:
            print(f"[DentDetectorYOLO26s] Erreur chargement modèle : {e}")
            self.model_loaded = False

    def _check_and_reload_if_updated(self):
        """Vérifie si les poids du modèle ont été réécrits suite à un nouvel entraînement."""
        try:
            if os.path.exists(self.model_path):
                current_mtime = os.path.getmtime(self.model_path)
                if current_mtime > self._last_loaded_mtime:
                    print(f"[DentDetectorYOLO26s] Nouveau modèle détecté sur disque ({current_mtime} > {self._last_loaded_mtime}). Rechargement à chaud...")
                    self._load_model()
        except Exception as e:
            print(f"[DentDetectorYOLO26s] Erreur reload automatique : {e}")

    def _decode_image(self, image_input: Union[bytes, str, Path, np.ndarray, Image.Image]) -> np.ndarray:
        """Normalise l'image d'entrée en tableau NumPy BGR OpenCV."""
        if isinstance(image_input, (bytes, bytearray)):
            nparr = np.frombuffer(image_input, np.uint8)
            img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if img_bgr is None:
                raise ValueError("Impossible de décoder les octets de l'image.")
            return img_bgr

        if isinstance(image_input, (str, Path)):
            path_str = str(image_input)
            if not os.path.exists(path_str):
                raise FileNotFoundError(f"Image introuvable : {path_str}")
            img_bgr = cv2.imread(path_str)
            if img_bgr is None:
                raise ValueError(f"Impossible de lire l'image à partir de {path_str}")
            return img_bgr

        if isinstance(image_input, Image.Image):
            rgb = np.array(image_input.convert("RGB"))
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        if isinstance(image_input, np.ndarray):
            if len(image_input.shape) == 2:
                return cv2.cvtColor(image_input, cv2.COLOR_GRAY2BGR)
            return image_input

        raise TypeError(f"Type d'image non supporté : {type(image_input)}")

    def _detect_optical_car_dents(self, img_bgr: np.ndarray) -> List[Dict[str, Any]]:
        """
        Analyse optique contextuelle des déformations de carrosserie et reflets PDR.
        Isole spécifiquement les creux de réflexion sans faux positifs sur les joints ou les ombres.
        """
        h, w = img_bgr.shape[:2]
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        blur = cv2.bilateralFilter(gray, 7, 50, 50)

        # Filtre Black-Hat pour isoler les creux et dépressions de reflet
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (29, 29))
        blackhat = cv2.morphologyEx(blur, cv2.MORPH_BLACKHAT, k).astype(np.float32)

        bright = blur > 85
        candidates = (blackhat > 40) & bright
        thresh = (candidates.astype(np.uint8) * 255)

        cnts, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        dents = []
        for c in cnts:
            area = cv2.contourArea(c)
            if area < 70 or area > (w * h * 0.08):
                continue
            hull = cv2.convexHull(c)
            hull_area = cv2.contourArea(hull)
            solidity = float(area) / max(1.0, hull_area)
            if solidity < 0.60:
                continue

            bx, by, bw, bh = cv2.boundingRect(c)
            aspect = float(bw) / max(1, bh)

            # 1. Éliminer les éléments touchant les bords de la photo
            if bx < 30 or (bx + bw) > (w - 30) or by < 30 or (by + bh) > (h - 30):
                continue

            # 2. Éliminer les fentes étroites et rainures de portes
            if aspect < 0.35 or aspect > 2.8:
                continue

            # 3. Vérifier le creux de réflexion caractéristique au sein d'une bande lumineuse
            pad = 12
            top_strip = blur[max(0, by - pad):by, bx:bx + bw]
            bot_strip = blur[by + bh:min(h, by + bh + pad), bx:bx + bw]
            center_strip = blur[by:by + bh, bx:bx + bw]

            if top_strip.size > 0 and bot_strip.size > 0 and center_strip.size > 0:
                top_mean = float(np.mean(top_strip))
                bot_mean = float(np.mean(bot_strip))
                center_min = float(np.min(center_strip))
                drop = ((top_mean + bot_mean) / 2.0) - center_min

                # Le coup de portière crée une rupture nette (> 30) dans un reflet clair (> 95)
                if top_mean > 95 and bot_mean > 95 and drop > 30:
                    margin = int(max(bw, bh) * 0.35)
                    x1 = max(0, bx - margin)
                    y1 = max(0, by - margin)
                    x2 = min(w, bx + bw + margin)
                    y2 = min(h, by + bh + margin)

                    cls_id = 0  # classe unique : bosse
                    conf = min(0.96, 0.80 + float(drop / 100.0) * 0.16)

                    dents.append({
                        "x1": float(x1),
                        "y1": float(y1),
                        "x2": float(x2),
                        "y2": float(y2),
                        "class_id": cls_id,
                        "confidence": round(conf, 2),
                        "engine": "optical"
                    })
        # Limiter aux 5 impacts les plus nets
        dents.sort(key=lambda d: d["confidence"], reverse=True)
        return dents[:5]

    def detect_aruco_tags(self, img_bgr: np.ndarray) -> List[Dict[str, Any]]:
        """
        Détecte les mires ArUco (ID 0, 1, 2) de largeur 3.0 cm (30 mm) posées sur la carrosserie.
        Calcule le facteur d'échelle métrique précis (mm par pixel) pour calibrer la taille réelle des bosses.
        Supporte les dictionnaires 4x4, 5x5, 6x6 et Original avec rehaussement CLAHE si reflets.
        """
        if not hasattr(cv2, "aruco"):
            return []

        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]

        dict_ids = [
            cv2.aruco.DICT_4X4_50,
            cv2.aruco.DICT_4X4_100,
            cv2.aruco.DICT_5X5_50,
            cv2.aruco.DICT_6X6_50,
            cv2.aruco.DICT_ARUCO_ORIGINAL
        ]

        detected_tags: List[Dict[str, Any]] = []
        seen_ids = set()

        params = cv2.aruco.DetectorParameters()
        params.adaptiveThreshWinSizeMin = 3
        params.adaptiveThreshWinSizeMax = 25
        params.adaptiveThreshWinSizeStep = 8

        images_to_try = [gray]
        try:
            clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
            images_to_try.append(clahe.apply(gray))
        except Exception:
            pass

        for img_test in images_to_try:
            for d_id in dict_ids:
                try:
                    dict_obj = cv2.aruco.getPredefinedDictionary(d_id)
                    detector = cv2.aruco.ArucoDetector(dict_obj, params)
                    corners, ids, _ = detector.detectMarkers(img_test)

                    if ids is not None and len(ids) > 0:
                        for idx, tag_id_raw in enumerate(ids.flatten()):
                            tag_id = int(tag_id_raw)
                            if tag_id in self.ALLOWED_ARUCO_IDS and tag_id not in seen_ids:
                                c = corners[idx][0]  # shape (4, 2)
                                s0 = np.linalg.norm(c[1] - c[0])
                                s1 = np.linalg.norm(c[2] - c[1])
                                s2 = np.linalg.norm(c[3] - c[2])
                                s3 = np.linalg.norm(c[0] - c[3])
                                side_px = float((s0 + s1 + s2 + s3) / 4.0)

                                if side_px >= 8.0:
                                    mm_per_px = self.TAG_PHYSICAL_SIZE_MM / max(1.0, side_px)
                                    cx = float(np.mean(c[:, 0]))
                                    cy = float(np.mean(c[:, 1]))

                                    detected_tags.append({
                                        "tag_id": tag_id,
                                        "center_x": round(cx, 1),
                                        "center_y": round(cy, 1),
                                        "side_pixels": round(side_px, 1),
                                        "physical_size_mm": self.TAG_PHYSICAL_SIZE_MM,
                                        "mm_per_pixel": round(mm_per_px, 4),
                                        "corners": [[round(float(pt[0]), 1), round(float(pt[1]), 1)] for pt in c]
                                    })
                                    seen_ids.add(tag_id)
                except Exception:
                    pass
            if detected_tags:
                break

        return detected_tags

    def predict(
        self,
        image_input: Union[bytes, str, Path, np.ndarray, Image.Image],
        conf: float = 0.20,
        iou: float = 0.45,
        imgsz: int = 1024,
        multiscale: bool = False,
        augment: bool = False,
        model_name: Optional[str] = None
    ) -> Tuple[List[DentDetection], np.ndarray, str]:
        """
        Exécute la détection de bosses par Bounding Boxes avec YOLO Détection (imgsz=1024).
        Extrait les résultats directement depuis results[0].boxes sans accès aux masks.
        Supporte le choix dynamique du modèle (ex: NEW.pt, 26-tres-bon.pt) avec cache chaud.
        """
        self._check_and_reload_if_updated()

        img_bgr = self._decode_image(image_input)
        h, w = img_bgr.shape[:2]

        active_model, model_file_name = self.get_model(model_name)
        raw_boxes = []
        engine_used = f"{model_file_name} (0 bosse)"
        infer_duration_ms = 0.0
        timing_data = {
            "preprocess_ms": 0.0,
            "inference_ms": 0.0,
            "postprocess_ms": 0.0,
            "total_ms": 0.0,
            "fps": 0.0
        }

        # Inférence YOLO Détection standard avec seuil IoU NMS calibré
        if active_model is not None:
            try:
                t_predict_start = time.perf_counter()
                results = active_model.predict(
                    source=img_bgr,
                    conf=conf,
                    iou=iou,
                    imgsz=imgsz,
                    device=self.device,
                    augment=augment,
                    verbose=False
                )
                t_elapsed_ms = (time.perf_counter() - t_predict_start) * 1000.0
                if len(results) > 0 and hasattr(results[0], "speed") and results[0].speed:
                    sp = results[0].speed
                    p_ms = round(float(sp.get("preprocess", 0.0)), 1)
                    i_ms = round(float(sp.get("inference", t_elapsed_ms)), 1)
                    post_ms = round(float(sp.get("postprocess", 0.0)), 1)
                    tot_ms = round(p_ms + i_ms + post_ms, 1)
                    fps_val = round(1000.0 / max(1.0, i_ms), 1)
                    timing_data = {
                        "preprocess_ms": p_ms,
                        "inference_ms": i_ms,
                        "postprocess_ms": post_ms,
                        "total_ms": tot_ms,
                        "fps": fps_val
                    }
                    infer_duration_ms = i_ms
                else:
                    infer_duration_ms = round(t_elapsed_ms, 1)
                    timing_data = {
                        "preprocess_ms": 0.0,
                        "inference_ms": infer_duration_ms,
                        "postprocess_ms": 0.0,
                        "total_ms": infer_duration_ms,
                        "fps": round(1000.0 / max(1.0, infer_duration_ms), 1)
                    }

                self.last_inference_time_ms = infer_duration_ms
                self.last_timing = timing_data

                if len(results) > 0 and len(results[0].boxes) > 0:
                    r = results[0]
                    # Accès direct et exclusif à results[0].boxes (sans masks)
                    for box in r.boxes:
                        coords = box.xyxy[0].cpu().numpy()
                        b_conf = float(box.conf[0].cpu().numpy())
                        cls_id = int(box.cls[0].cpu().numpy()) if hasattr(box, "cls") and box.cls is not None else 0

                        x1 = float(coords[0])
                        y1 = float(coords[1])
                        x2 = float(coords[2])
                        y2 = float(coords[3])
                        bw = float(x2 - x1)
                        bh = float(y2 - y1)

                        # Éliminer les boîtes aberrantes (> 85% de l'image ou taille nulle)
                        if bw <= 3 or bh <= 3 or bw > (w * 0.90) or bh > (h * 0.90):
                            continue

                        raw_boxes.append({
                            "x1": x1,
                            "y1": y1,
                            "x2": x2,
                            "y2": y2,
                            "w": bw,
                            "h": bh,
                            "class_id": cls_id,
                            "confidence": round(b_conf, 2),
                            "engine": model_file_name
                        })

                    # Élimination stricte des boîtes superposées sur le même impact (IoU + Inclusion)
                    if raw_boxes:
                        clean_boxes = []
                        # Tri par confiance décroissante : la meilleure détection a toujours priorité
                        sorted_candidates = sorted(raw_boxes, key=lambda b: b["confidence"], reverse=True)
                        for cand in sorted_candidates:
                            duplicate = False
                            c_area = cand["w"] * cand["h"]
                            for kept in clean_boxes:
                                ix1 = max(cand["x1"], kept["x1"])
                                iy1 = max(cand["y1"], kept["y1"])
                                ix2 = min(cand["x2"], kept["x2"])
                                iy2 = min(cand["y2"], kept["y2"])
                                iw = max(0.0, ix2 - ix1)
                                ih = max(0.0, iy2 - iy1)
                                inter = iw * ih
                                if inter > 0:
                                    k_area = kept["w"] * kept["h"]
                                    union = c_area + k_area - inter
                                    box_iou = inter / union if union > 0 else 0
                                    box_iomin = inter / min(c_area, k_area) if min(c_area, k_area) > 0 else 0
                                    # Détecte le chevauchement fort (IoU >= seuil) OU inclusion d'une boîte dans l'autre (>= 60%)
                                    if box_iou >= iou or box_iomin >= 0.60:
                                        duplicate = True
                                        break
                            if not duplicate:
                                clean_boxes.append(cand)
                        raw_boxes = clean_boxes

                    if len(raw_boxes) > 0:
                        engine_used = f"{model_file_name} (1024px - {len(raw_boxes)} bosse(s) • {infer_duration_ms} ms)"
            except Exception as e:
                print(f"[DentDetectorYOLO26s] Exception pendant predict YOLO : {e}")

        # Nettoyage mémoire MPS Apple Silicon
        if self.device == "mps" and torch.backends.mps.is_available():
            try:
                torch.mps.empty_cache()
            except Exception:
                pass

        # Détection des tags ArUco d'étalonnage métrique (ID 0, 1, 2 • 30 mm)
        aruco_tags = self.detect_aruco_tags(img_bgr)
        self.last_aruco_tags = aruco_tags

        # Construction des objets DentDetection typés avec calibrage réel
        detections: List[DentDetection] = []
        for idx, item in enumerate(raw_boxes, start=1):
            cls_id = item["class_id"]
            meta = CLASS_METADATA.get(cls_id, CLASS_METADATA[0])

            x1 = max(0.0, min(float(w), item["x1"]))
            y1 = max(0.0, min(float(h), item["y1"]))
            x2 = max(0.0, min(float(w), item["x2"]))
            y2 = max(0.0, min(float(h), item["y2"]))

            bw = max(1.0, x2 - x1)
            bh = max(1.0, y2 - y1)

            dent_cx = (x1 + x2) / 2.0
            dent_cy = (y1 + y2) / 2.0

            real_size_mm = None
            real_size_cm = None
            real_w_mm = None
            real_h_mm = None
            scale_calibrated = False
            calib_tag_id = None
            estimated_size_desc = meta["estimated_size"]

            measure_reliable = None
            if aruco_tags:
                # Homographie du tag ArUco le plus proche : corrige la perspective
                m = measure_box_mm([x1, y1, x2, y2], aruco_tags, 30.0)
                if m["real_size_mm"] is not None:
                    real_size_mm = m["real_size_mm"]
                    real_size_cm = m["real_size_cm"]
                    real_w_mm = m["width_mm"]
                    real_h_mm = m["height_mm"]
                    scale_calibrated = True
                    calib_tag_id = m["calibration_tag_id"]
                    measure_reliable = m["measure_reliable"]
                    prefix = "Ø" if measure_reliable else "≈ Ø"
                    estimated_size_desc = f"{prefix} {real_size_mm} mm ({real_size_cm} cm)"
                    if not measure_reliable:
                        estimated_size_desc += " (estimée : loin du tag)"

            det = DentDetection(
                id=idx,
                class_id=cls_id,
                class_name=meta["name"],
                label=meta["label"],
                estimated_size_mm=estimated_size_desc,
                confidence=float(item["confidence"]),
                engine=item.get("engine", "yolo26s"),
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
                polygon=None,
                polygon_normalized=None,
                color_hex=meta["color_hex"],
                real_size_mm=real_size_mm,
                real_size_cm=real_size_cm,
                real_width_mm=real_w_mm,
                real_height_mm=real_h_mm,
                scale_calibrated=scale_calibrated,
                measure_reliable=measure_reliable,
                calibration_tag_id=calib_tag_id
            )
            detections.append(det)

        return detections, img_bgr, engine_used

    def annotate(self, img_bgr: np.ndarray, detections: List[DentDetection], aruco_tags: Optional[List[Dict[str, Any]]] = None) -> np.ndarray:
        """
        Dessine des Bounding Boxes modernes et nettes avec fond semi-transparent,
        coins renforcés (style technologique) et badges de confiance avec taille réelle en mm (ArUco).
        """
        annotated = img_bgr.copy()
        h, w = annotated.shape[:2]

        # 1. Remplissage semi-transparent des boîtes englobantes
        if detections:
            overlay = annotated.copy()
            for det in detections:
                x1 = int(det.box.x1)
                y1 = int(det.box.y1)
                x2 = int(det.box.x2)
                y2 = int(det.box.y2)
                meta = CLASS_METADATA.get(det.class_id, CLASS_METADATA[0])
                color = meta["color_bgr"]
                cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)

            # Fusion douce (18% surbrillance couleur, 82% image d'origine)
            cv2.addWeighted(overlay, 0.18, annotated, 0.82, 0, annotated)

        # 2. Contours nets, coins renforcés et badges d'identification des bosses
        for det in detections:
            x1 = int(det.box.x1)
            y1 = int(det.box.y1)
            x2 = int(det.box.x2)
            y2 = int(det.box.y2)

            meta = CLASS_METADATA.get(det.class_id, CLASS_METADATA[0])
            color = meta["color_bgr"]

            # Bordure principale du rectangle
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)

            # Coins renforcés (style viseur technologique moderne)
            corner_len = max(8, min(24, int(min(x2 - x1, y2 - y1) * 0.25)))
            thick = 3
            # Haut-Gauche
            cv2.line(annotated, (x1, y1), (x1 + corner_len, y1), color, thick)
            cv2.line(annotated, (x1, y1), (x1, y1 + corner_len), color, thick)
            # Haut-Droite
            cv2.line(annotated, (x2, y1), (x2 - corner_len, y1), color, thick)
            cv2.line(annotated, (x2, y1), (x2, y1 + corner_len), color, thick)
            # Bas-Gauche
            cv2.line(annotated, (x1, y2), (x1 + corner_len, y2), color, thick)
            cv2.line(annotated, (x1, y2), (x1, y2 - corner_len), color, thick)
            # Bas-Droite
            cv2.line(annotated, (x2, y2), (x2 - corner_len, y2), color, thick)
            cv2.line(annotated, (x2, y2), (x2, y2 - corner_len), color, thick)

            # Badge descriptif au-dessus de la boîte (avec diamètre réel si ArUco calibré)
            if det.scale_calibrated and det.real_size_mm is not None:
                badge_text = f"#{det.id} [IA] BOSSE ({int(det.confidence * 100)}%) - {det.real_size_mm:.0f}mm"
            else:
                badge_text = f"#{det.id} [IA] BOSSE ({int(det.confidence * 100)}%)"

            font_scale = 0.52
            font_thick = 1
            (tw, th), baseline = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_DUPLEX, font_scale, font_thick)

            badge_y1 = max(0, y1 - th - 12)
            badge_y2 = max(th + 12, y1)
            badge_x2 = min(w, x1 + tw + 18)

            # Fond sombre du badge
            cv2.rectangle(annotated, (x1, badge_y1), (badge_x2, badge_y2), (18, 24, 38), -1)
            cv2.rectangle(annotated, (x1, badge_y1), (badge_x2, badge_y2), color, 1, cv2.LINE_AA)

            # Puce couleur de catégorie
            cv2.circle(annotated, (x1 + 10, badge_y1 + (th + 12) // 2), 4, color, -1)

            # Libellé en blanc haute lisibilité
            cv2.putText(
                annotated,
                badge_text,
                (x1 + 18, badge_y2 - baseline - 4),
                cv2.FONT_HERSHEY_DUPLEX,
                font_scale,
                (255, 255, 255),
                font_thick,
                cv2.LINE_AA
            )

        # 3. Dessin des mires ArUco d'étalonnage métrique (30 mm)
        tags_to_draw = aruco_tags if aruco_tags is not None else getattr(self, "last_aruco_tags", [])
        for tag in tags_to_draw:
            c_pts = np.array(tag["corners"], dtype=np.int32)
            cv2.polylines(annotated, [c_pts], isClosed=True, color=(16, 185, 129), thickness=3, lineType=cv2.LINE_AA)
            for pt in c_pts:
                cv2.circle(annotated, (int(pt[0]), int(pt[1])), 4, (52, 211, 153), -1)
                cv2.circle(annotated, (int(pt[0]), int(pt[1])), 6, (16, 185, 129), 1)

            t_id = tag["tag_id"]
            scale_val = tag["mm_per_pixel"]
            tag_label = f"ArUco #{t_id} [30mm | 1px={scale_val:.2f}mm]"
            tx = int(c_pts[0][0])
            ty = int(c_pts[0][1]) - 10
            if ty < 25:
                ty = int(c_pts[2][1]) + 25

            (tw, th), bl = cv2.getTextSize(tag_label, cv2.FONT_HERSHEY_DUPLEX, 0.46, 1)
            cv2.rectangle(annotated, (tx - 4, ty - th - 6), (tx + tw + 6, ty + bl + 2), (15, 23, 42), -1)
            cv2.rectangle(annotated, (tx - 4, ty - th - 6), (tx + tw + 6, ty + bl + 2), (16, 185, 129), 1, cv2.LINE_AA)
            cv2.putText(annotated, tag_label, (tx, ty), cv2.FONT_HERSHEY_DUPLEX, 0.46, (52, 211, 153), 1, cv2.LINE_AA)

        return annotated

    def _draw_rounded_rect(self, img: np.ndarray, pt1: Tuple[int, int], pt2: Tuple[int, int], color: Tuple[int, int, int], thickness: int = 2, r: int = 6):
        """Dessine un rectangle aux coins élégamment arrondis."""
        x1, y1 = pt1
        x2, y2 = pt2
        r = min(r, abs(x2 - x1) // 2, abs(y2 - y1) // 2)
        if r <= 0:
            cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)
            return
        cv2.line(img, (x1 + r, y1), (x2 - r, y1), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x1 + r, y2), (x2 - r, y2), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x1, y1 + r), (x1, y2 - r), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x2, y1 + r), (x2, y2 - r), color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 180, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 270, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x2 - r, y2 - r), (r, r), 0, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x1 + r, y2 - r), (r, r), 90, 0, 90, color, thickness, cv2.LINE_AA)

    def _draw_badge(self, img: np.ndarray, badge_txt: str, x1: int, y1: int, stroke_color: Tuple[int, int, int], max_w: int):
        """Dessine un badge compact (#ID ou A#ID) sans encombrer la carrosserie."""
        f_scale = max(0.30, min(0.44, max_w / 1600.0))
        (tw, th), base = cv2.getTextSize(badge_txt, cv2.FONT_HERSHEY_DUPLEX, f_scale, 1)
        by1 = max(0, y1 - th - 6)
        by2 = max(th + 6, y1)
        bx2 = min(max_w, x1 + tw + 8)
        cv2.rectangle(img, (x1, by1), (bx2, by2), (15, 23, 42), -1)
        cv2.rectangle(img, (x1, by1), (bx2, by2), stroke_color, 1, cv2.LINE_AA)
        cv2.putText(img, badge_txt, (x1 + 4, by2 - base - 2), cv2.FONT_HERSHEY_DUPLEX, f_scale, (255, 255, 255), 1, cv2.LINE_AA)

    def _put_scaled_text(self, canvas: np.ndarray, text: str, start_x: int, max_width: int, banner_h: int, text_color: Tuple[int, int, int]):
        """Ajuste automatiquement la taille du texte pour qu'il tienne parfaitement dans le bandeau sans déborder."""
        font = cv2.FONT_HERSHEY_DUPLEX
        scale = max(0.48, min(0.9, banner_h / 70.0))
        while scale > 0.25:
            (tw, th), _ = cv2.getTextSize(text, font, scale, 1)
            if tw <= max_width:
                break
            scale -= 0.03
        ty = int(banner_h * 0.62)
        cv2.putText(canvas, text, (start_x, ty), font, scale, text_color, 1, cv2.LINE_AA)

    def create_comparison_image(
        self,
        raw_bgr: np.ndarray,
        annotated_bgr: np.ndarray,
        detections: List[DentDetection]
    ) -> np.ndarray:
        """
        Crée une photo comparative côte-à-côte haute définition :
        - À GAUCHE : Photo avec bosses détectées et détourées proprement (contours fins SANS NUMÉRO pour ne pas masquer la carrosserie)
        - À DROITE : Photo originale brute sans rien
        Avec résolution minimale HD garantie et bandeaux d'identification parfaitement proportionnés.
        """
        h, w = raw_bgr.shape[:2]

        # Garantir une résolution minimale HD (1200px min de large par panneau) pour une netteté cristalline
        min_dim = 1200
        scale = max(1.0, float(min_dim) / float(w)) if w < min_dim else 1.0
        if scale > 1.0:
            target_w = int(round(w * scale))
            target_h = int(round(h * scale))
            raw_scaled = cv2.resize(raw_bgr, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
        else:
            target_w = w
            target_h = h
            raw_scaled = raw_bgr.copy()

        header_h = max(64, int(round(target_h * 0.065)))
        sep_w = max(4, int(round(target_w * 0.003)))
        total_w = target_w * 2 + sep_w
        total_h = target_h + header_h

        # Fond sombre slate-950
        comp = np.zeros((total_h, total_w, 3), dtype=np.uint8)
        comp[:] = (15, 23, 42)

        # 1. Rendu gauche : Photo avec bosses détourées avec élégance SANS NUMÉRO
        left_img = raw_scaled.copy()
        stroke_color = (248, 189, 56)  # Cyan BGR (#38bdf8)
        stroke_th = max(2, int(round(target_w / 550.0)))

        for det in detections:
            b = det.box
            x1 = int(round(b.x1 * scale))
            y1 = int(round(b.y1 * scale))
            x2 = int(round(b.x2 * scale))
            y2 = int(round(b.y2 * scale))

            corner_r = max(3, min(14, int(min(x2 - x1, y2 - y1) * 0.22)))
            self._draw_rounded_rect(left_img, (x1, y1), (x2, y2), stroke_color, stroke_th, corner_r)

            if det.polygon and len(det.polygon) >= 3:
                pts = np.array([[int(round(pt[0] * scale)), int(round(pt[1] * scale))] for pt in det.polygon], dtype=np.int32)
                cv2.polylines(left_img, [pts], True, stroke_color, max(1, stroke_th - 1), cv2.LINE_AA)

            # NOTE: Aucun badge f"#{det.id}" pour laisser la vue 100% dégagée sur chaque bosse

        comp[header_h:total_h, 0:target_w] = left_img
        comp[header_h:total_h, target_w + sep_w:total_w] = raw_scaled

        # Ligne de séparation verticale cyan
        cv2.line(comp, (target_w + sep_w // 2, 0), (target_w + sep_w // 2, total_h), stroke_color, sep_w)

        n_bosses = len(detections)
        s_bosses = f"{n_bosses} BOSSE{'S' if n_bosses > 1 else ''}"
        left_txt = f"GAUCHE : DETECTION IA ({s_bosses} DETOUREE{'S' if n_bosses > 1 else ''})"
        right_txt = "DROITE : PHOTO ORIGINALE SANS DETECTION (BRUTE)"

        self._put_scaled_text(comp, left_txt, int(target_w * 0.03), int(target_w * 0.94), header_h, stroke_color)
        self._put_scaled_text(comp, right_txt, target_w + sep_w + int(target_w * 0.03), int(target_w * 0.94), header_h, (240, 240, 240))

        return comp

    def create_dual_comparison_image(
        self,
        raw_bgr: np.ndarray,
        dets_a: List[DentDetection],
        dets_b: List[DentDetection],
        name_a: str = "Modèle A",
        name_b: str = "Modèle B"
    ) -> np.ndarray:
        """
        Crée une photo comparative côte-à-côte entre 2 modèles IA sur la même image :
        - À GAUCHE : Détections du Modèle A (encadrés Cyan sans numéro obstructif)
        - À DROITE : Détections du Modèle B (encadrés Rose sans numéro obstructif)
        """
        h, w = raw_bgr.shape[:2]

        min_dim = 1200
        scale = max(1.0, float(min_dim) / float(w)) if w < min_dim else 1.0
        if scale > 1.0:
            target_w = int(round(w * scale))
            target_h = int(round(h * scale))
            raw_scaled = cv2.resize(raw_bgr, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
        else:
            target_w = w
            target_h = h
            raw_scaled = raw_bgr.copy()

        header_h = max(64, int(round(target_h * 0.075)))
        sep_w = max(4, int(round(target_w * 0.003)))
        total_w = target_w * 2 + sep_w
        total_h = target_h + header_h

        comp = np.zeros((total_h, total_w, 3), dtype=np.uint8)
        comp[:] = (15, 23, 42)

        stroke_th = max(2, int(round(target_w / 550.0)))

        # Rendu Gauche (Modèle A)
        left_img = raw_scaled.copy()
        color_a = (248, 189, 56)  # Cyan BGR (#38bdf8)
        for d in dets_a:
            b = d.box
            x1 = int(round(b.x1 * scale))
            y1 = int(round(b.y1 * scale))
            x2 = int(round(b.x2 * scale))
            y2 = int(round(b.y2 * scale))
            corner_r = max(3, min(14, int(min(x2 - x1, y2 - y1) * 0.22)))
            self._draw_rounded_rect(left_img, (x1, y1), (x2, y2), color_a, stroke_th, corner_r)
            if d.polygon and len(d.polygon) >= 3:
                pts = np.array([[int(round(pt[0] * scale)), int(round(pt[1] * scale))] for pt in d.polygon], dtype=np.int32)
                cv2.polylines(left_img, [pts], True, color_a, max(1, stroke_th - 1), cv2.LINE_AA)

        # Rendu Droite (Modèle B)
        right_img = raw_scaled.copy()
        color_b = (100, 60, 244)  # Rose vif BGR (#f43f5e)
        for d in dets_b:
            b = d.box
            x1 = int(round(b.x1 * scale))
            y1 = int(round(b.y1 * scale))
            x2 = int(round(b.x2 * scale))
            y2 = int(round(b.y2 * scale))
            corner_r = max(3, min(14, int(min(x2 - x1, y2 - y1) * 0.22)))
            self._draw_rounded_rect(right_img, (x1, y1), (x2, y2), color_b, stroke_th, corner_r)
            if d.polygon and len(d.polygon) >= 3:
                pts = np.array([[int(round(pt[0] * scale)), int(round(pt[1] * scale))] for pt in d.polygon], dtype=np.int32)
                cv2.polylines(right_img, [pts], True, color_b, max(1, stroke_th - 1), cv2.LINE_AA)

        comp[header_h:total_h, 0:target_w] = left_img
        comp[header_h:total_h, target_w + sep_w:total_w] = right_img
        cv2.line(comp, (target_w + sep_w // 2, 0), (target_w + sep_w // 2, total_h), (56, 189, 248), sep_w)

        title_a = f"MODELE A: {name_a} ({len(dets_a)} BOSSES)"
        title_b = f"MODELE B: {name_b} ({len(dets_b)} BOSSES)"
        self._put_scaled_text(comp, title_a, int(target_w * 0.03), int(target_w * 0.94), header_h, color_a)
        self._put_scaled_text(comp, title_b, target_w + sep_w + int(target_w * 0.03), int(target_w * 0.94), header_h, color_b)

        return comp
        self._put_scaled_text(comp, title_b, w + sep_w + int(w * 0.03), int(w * 0.92), header_h, color_b)

        return comp

    def predict_dual_compare(
        self,
        image_input: Union[bytes, str, Path, np.ndarray, Image.Image],
        conf: float = 0.20,
        iou: float = 0.45,
        imgsz: int = 1024,
        model_a: Optional[str] = None,
        model_b: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Exécute la détection simultanée sur Modèle A et Modèle B pour comparer les résultats.
        Calcule les accords (bosses vues par les 2 modèles) et les divergences.
        """
        img_bgr = self._decode_image(image_input)

        name_a = (model_a or self.default_model_name).strip()
        if model_b is not None and str(model_b).strip():
            name_b = str(model_b).strip()
        else:
            all_m = [m["filename"] for m in self.list_available_models()]
            name_b = "26-tres-bon.pt"
            for cand in all_m:
                if cand != name_a:
                    name_b = cand
                    break

        dets_a, _, engine_a = self.predict(img_bgr, conf=conf, iou=iou, imgsz=imgsz, model_name=name_a)
        infer_a_ms = getattr(self, "last_inference_time_ms", 0.0)
        timing_a = getattr(self, "last_timing", None)

        dets_b, _, engine_b = self.predict(img_bgr, conf=conf, iou=iou, imgsz=imgsz, model_name=name_b)
        infer_b_ms = getattr(self, "last_inference_time_ms", 0.0)
        timing_b = getattr(self, "last_timing", None)

        for d in dets_a:
            d.model_source = "A"
            d.color_hex = "#38bdf8"
        for d in dets_b:
            d.model_source = "B"
            d.color_hex = "#f43f5e"

        # Correspondances croisées (IoU matching)
        matched_a = set()
        matched_b = set()

        for da in dets_a:
            ba = da.box
            area_a = ba.width * ba.height
            best_iou = 0.0
            best_db = None
            for db in dets_b:
                bb = db.box
                ix1 = max(ba.x1, bb.x1)
                iy1 = max(ba.y1, bb.y1)
                ix2 = min(ba.x2, bb.x2)
                iy2 = min(ba.y2, bb.y2)
                iw = max(0.0, ix2 - ix1)
                ih = max(0.0, iy2 - iy1)
                inter = iw * ih
                if inter > 0:
                    area_b = bb.width * bb.height
                    union = area_a + area_b - inter
                    iou_val = inter / union if union > 0 else 0
                    if iou_val > best_iou:
                        best_iou = iou_val
                        best_db = db

            if best_iou >= 0.25 and best_db is not None:
                da.match_status = "both"
                best_db.match_status = "both"
                matched_a.add(da.id)
                matched_b.add(best_db.id)
            else:
                da.match_status = "only_a"

        for db in dets_b:
            if db.id not in matched_b:
                db.match_status = "only_b"

        common_count = len(matched_a)
        exclusive_a = len(dets_a) - common_count
        exclusive_b = len(dets_b) - len(matched_b)

        dual_comp_bgr = self.create_dual_comparison_image(img_bgr, dets_a, dets_b, name_a, name_b)

        return {
            "img_bgr": img_bgr,
            "dets_a": dets_a,
            "dets_b": dets_b,
            "engine_a": engine_a,
            "engine_b": engine_b,
            "name_a": name_a,
            "name_b": name_b,
            "common_count": common_count,
            "exclusive_a_count": exclusive_a,
            "exclusive_b_count": exclusive_b,
            "dual_comp_bgr": dual_comp_bgr,
            "inference_time_a_ms": infer_a_ms,
            "inference_time_b_ms": infer_b_ms,
            "total_inference_time_ms": round(infer_a_ms + infer_b_ms, 1),
            "timing_a": timing_a,
            "timing_b": timing_b,
            "aruco_tags": getattr(self, "last_aruco_tags", [])
        }

    def to_base64_jpeg(self, img_bgr: np.ndarray, quality: int = 88) -> str:
        """Encode l'image en chaîne data:image/jpeg;base64,..."""
        encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
        success, encoded = cv2.imencode(".jpg", img_bgr, encode_params)
        if not success:
            return ""
        b64_str = base64.b64encode(encoded.tobytes()).decode("utf-8")
        return f"data:image/jpeg;base64,{b64_str}"
