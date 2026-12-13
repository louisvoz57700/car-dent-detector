#!/usr/bin/env python3
"""
DentContext AI - Détecteur & Filtre de Qualité d'Images pour Dataset YOLO
Analyse rigoureuse de la qualité des images pour éliminer les échantillons toxiques
qui déstabilisent ou font chuter la précision de l'entraînement :
  1. Flou excessif / Défaut de mise au point (Variance du Laplacien)
  2. Sous-exposition sévère (image trop sombre / carrosserie invisible dans le noir)
  3. Surexposition sévère (reflet aveuglant / zone brûlée blanchie)
  4. Manque critique de contraste (image plate sans gradient)
  5. Résolution trop basse (inférieure aux dimensions minimales d'apprentissage)
  6. Ratios d'aspect anormaux / Rognages aberrants
  7. Fichiers corrompus ou tronqués
"""

import os
import sys
import json
import shutil
import argparse
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Tuple, Optional, Any, Set

try:
    import cv2
    HAS_OPENCV = True
except ImportError:
    HAS_OPENCV = False

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent  # racine du projet (ce script est dans scripts/)
DATASET_DIR = ROOT_DIR / "dataset"
RAW_IMAGES_DIR = DATASET_DIR / "raw_images"
RAW_LABELS_DIR = DATASET_DIR / "raw_labels"
ZENODO_IMAGES_DIR = DATASET_DIR / "zenodo" / "images"
ZENODO_LABELS_DIR = DATASET_DIR / "zenodo" / "labels"
HAIL_IMAGES_DIR = DATASET_DIR / "hail_damage copy" / "images"
HAIL_LABELS_DIR = DATASET_DIR / "hail_damage copy" / "labels"
TRAIN_IMAGES_DIR = DATASET_DIR / "images" / "train"
TRAIN_LABELS_DIR = DATASET_DIR / "labels" / "train"
BACKUP_QUALITY_DIR = DATASET_DIR / "rejected_quality_backup"
QUALITY_CACHE_FILE = DATASET_DIR / ".quality_cache.json"
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".avif", ".tif", ".tiff"}

# Profils de seuils pré-calibrés pour la détection de bosses carrosserie
PRESETS = {
    "standard": {
        "name": "Standard (Recommandé)",
        "desc": "Élimine le flou manifeste, le noir complet et les résolutions trop faibles.",
        "laplacian_min": 35.0,
        "lum_min": 35.0,
        "lum_max": 225.0,
        "contrast_min": 18.0,
        "min_dim": 300,
        "min_pixels": 120_000,
        "aspect_ratio_max": 4.5,
        "aspect_ratio_min": 0.22,
        "reject_score_thresh": 50.0
    },
    "strict": {
        "name": "Strict (Haute Définition)",
        "desc": "Exige une netteté cristalline et un éclairage parfait (recommandé pour mAP élevé).",
        "laplacian_min": 60.0,
        "lum_min": 45.0,
        "lum_max": 215.0,
        "contrast_min": 24.0,
        "min_dim": 400,
        "min_pixels": 200_000,
        "aspect_ratio_max": 3.5,
        "aspect_ratio_min": 0.28,
        "reject_score_thresh": 65.0
    },
    "permissive": {
        "name": "Permissif (Garde un maximum de données)",
        "desc": "N'écarte que les cas extrêmes (fichiers illisibles, flou total ou nuit noire).",
        "laplacian_min": 22.0,
        "lum_min": 25.0,
        "lum_max": 240.0,
        "contrast_min": 14.0,
        "min_dim": 250,
        "min_pixels": 80_000,
        "aspect_ratio_max": 5.5,
        "aspect_ratio_min": 0.18,
        "reject_score_thresh": 35.0
    }
}


def assess_single_image(
    image_path: Path,
    label_path: Optional[Path] = None,
    preset_name: str = "standard"
) -> Dict[str, Any]:
    """
    Analyse la qualité globale d'une photo et calcule ses métriques.
    Retourne un dictionnaire avec score (0-100), défauts, statut et métriques brutes.
    """
    cfg = PRESETS.get(preset_name, PRESETS["standard"])
    defects = []
    warnings = []
    
    if not image_path.exists():
        return {
            "filename": image_path.name,
            "is_bad": True,
            "quality_score": 0,
            "status": "critical",
            "defects": ["Fichier introuvable sur disque"],
            "warnings": [],
            "metrics": {}
        }

    file_size_kb = round(image_path.stat().st_size / 1024.0, 1)
    if file_size_kb < 2.0:
        return {
            "filename": image_path.name,
            "is_bad": True,
            "quality_score": 0,
            "status": "critical",
            "defects": ["Fichier vide ou tronqué (< 2 Ko)"],
            "warnings": [],
            "metrics": {"file_size_kb": file_size_kb}
        }

    # Tentative de lecture OpenCV
    im = cv2.imread(str(image_path))
    if im is None:
        # Essai de secours avec PIL
        try:
            pil_img = Image.open(str(image_path)).convert("RGB")
            im = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        except Exception as e:
            return {
                "filename": image_path.name,
                "is_bad": True,
                "quality_score": 0,
                "status": "critical",
                "defects": [f"Image corrompue / Illisible : {str(e)[:40]}"],
                "warnings": [],
                "metrics": {"file_size_kb": file_size_kb}
            }

    h, w = im.shape[:2]
    aspect_ratio = round(w / max(1, h), 2)
    total_pixels = w * h
    min_dim = min(w, h)

    # Conversion niveau de gris
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)

    # Optimisation vitesse : redimensionnement si résolution > 1280px pour accélérer 15x
    if max(w, h) > 1280:
        scale = 1280.0 / max(w, h)
        eval_gray = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    else:
        eval_gray = gray

    # 1. Analyse de netteté (Variance du Laplacien)
    lap_var = float(cv2.Laplacian(eval_gray, cv2.CV_64F).var())

    # 2. Analyse de luminosité & exposition
    mean_lum = float(eval_gray.mean())
    median_lum = float(np.median(eval_gray))

    # Pixel saturation (brûlures blanches ou noirs profonds)
    saturated_white_pct = float((eval_gray >= 250).sum() / eval_gray.size * 100.0)
    saturated_black_pct = float((eval_gray <= 5).sum() / eval_gray.size * 100.0)

    # 3. Dynamique de contraste
    contrast_std = float(eval_gray.std())

    # --- Évaluation des défauts ---

    # A. Flou
    if lap_var < cfg["laplacian_min"]:
        severity_label = "Flou extrême" if lap_var < (cfg["laplacian_min"] * 0.5) else "Flou excessif"
        defects.append({
            "type": "blur",
            "label": f"🌫️ {severity_label} (Netteté: {lap_var:.1f} / seuil {cfg['laplacian_min']})",
            "severity": "critical" if lap_var < (cfg["laplacian_min"] * 0.5) else "major",
            "value": round(lap_var, 1)
        })
    elif lap_var < (cfg["laplacian_min"] * 1.3):
        warnings.append(f"Netteté limite ({lap_var:.1f})")

    # B. Sous-exposition (image trop sombre)
    if mean_lum < cfg["lum_min"] or saturated_black_pct > 60.0:
        defects.append({
            "type": "underexposed",
            "label": f"🌑 Trop sombre / Sous-exposée (Luminosité: {mean_lum:.1f}/255)",
            "severity": "critical" if mean_lum < 25.0 else "major",
            "value": round(mean_lum, 1)
        })

    # C. Surexposition (image brûlée / flash aveuglant)
    if mean_lum > cfg["lum_max"] or saturated_white_pct > 35.0:
        defects.append({
            "type": "overexposed",
            "label": f"☀️ Surexposée / Reflet brûlé (Luminosité: {mean_lum:.1f}/255, {saturated_white_pct:.1f}% saturé)",
            "severity": "major",
            "value": round(mean_lum, 1)
        })

    # D. Contraste
    if contrast_std < cfg["contrast_min"]:
        defects.append({
            "type": "low_contrast",
            "label": f"📉 Contraste très faible (Écart-type: {contrast_std:.1f})",
            "severity": "major",
            "value": round(contrast_std, 1)
        })

    # E. Résolution & Dimensions
    if min_dim < cfg["min_dim"] or total_pixels < cfg["min_pixels"]:
        defects.append({
            "type": "low_resolution",
            "label": f"🔍 Basse résolution ({w}x{h} px, min attendu: {cfg['min_dim']}px)",
            "severity": "major",
            "value": min_dim
        })

    # F. Ratio d'aspect aberrant
    if aspect_ratio > cfg["aspect_ratio_max"] or aspect_ratio < cfg["aspect_ratio_min"]:
        defects.append({
            "type": "aspect_ratio",
            "label": f"📐 Ratio d'aspect extrême ({aspect_ratio}:1, risque de déformation à l'inférence)",
            "severity": "minor",
            "value": aspect_ratio
        })

    # G. Intégrité des labels associés si fournis
    boxes_count = 0
    if label_path and label_path.exists():
        try:
            with open(label_path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        boxes_count += 1
                        try:
                            bw = float(parts[3])
                            bh = float(parts[4])
                            if bw > 0.95 and bh > 0.95:
                                warnings.append("Boîte englobante couvrant 95%+ de l'image (bosse globale suspecte)")
                        except Exception:
                            pass
        except Exception:
            pass

    # --- Calcul du Score de Qualité (0 à 100) ---
    # 1. Composante Netteté (poids 40%) : max à 400
    sharpness_score = min(100.0, (lap_var / 250.0) * 100.0)

    # 2. Composante Exposition (poids 25%) : optimum à 120
    exposure_diff = abs(mean_lum - 120.0)
    exposure_score = max(0.0, 100.0 - (exposure_diff / 120.0) * 100.0)

    # 3. Composante Contraste (poids 20%) : optimum std >= 50
    contrast_score = min(100.0, (contrast_std / 50.0) * 100.0)

    # 4. Composante Résolution (poids 15%) : optimum min_dim >= 700
    resolution_score = min(100.0, (min_dim / 700.0) * 100.0)

    raw_score = (
        sharpness_score * 0.40 +
        exposure_score * 0.25 +
        contrast_score * 0.20 +
        resolution_score * 0.15
    )

    # Malus pour défauts critiques
    critical_count = sum(1 for d in defects if d["severity"] == "critical")
    major_count = sum(1 for d in defects if d["severity"] == "major")

    penalized_score = raw_score - (critical_count * 35.0) - (major_count * 15.0)
    final_score = max(5.0, min(100.0, round(penalized_score, 1)))

    is_bad = (len(defects) > 0) or (final_score < cfg["reject_score_thresh"])

    status = "good"
    if critical_count > 0 or final_score < 40.0:
        status = "critical"
    elif is_bad:
        status = "warning"

    return {
        "filename": image_path.name,
        "is_bad": is_bad,
        "quality_score": final_score,
        "status": status,
        "defects": defects,
        "warnings": warnings,
        "has_label": boxes_count > 0,
        "boxes_count": boxes_count,
        "metrics": {
            "width": w,
            "height": h,
            "min_dim": min_dim,
            "aspect_ratio": aspect_ratio,
            "laplacian_var": round(lap_var, 1),
            "mean_luminosity": round(mean_lum, 1),
            "contrast_std": round(contrast_std, 1),
            "file_size_kb": file_size_kb,
            "saturated_white_pct": round(saturated_white_pct, 1),
            "saturated_black_pct": round(saturated_black_pct, 1)
        }
    }


def assess_from_metrics(
    filename: str,
    metrics: Dict[str, Any],
    boxes_count: int = 0,
    warnings: Optional[List[str]] = None,
    preset_name: str = "standard"
) -> Dict[str, Any]:
    """
    Recalcule instantanément l'évaluation qualité et les défauts à partir des métriques
    extraites en cache sans relire l'image du disque.
    """
    cfg = PRESETS.get(preset_name, PRESETS["standard"])
    defects = []
    warnings_list = list(warnings or [])

    w = metrics.get("width", 0)
    h = metrics.get("height", 0)
    min_dim = metrics.get("min_dim", min(w, h) if w and h else 0)
    total_pixels = w * h
    aspect_ratio = metrics.get("aspect_ratio", 1.0)
    lap_var = metrics.get("laplacian_var", 0.0)
    mean_lum = metrics.get("mean_luminosity", 120.0)
    contrast_std = metrics.get("contrast_std", 50.0)
    file_size_kb = metrics.get("file_size_kb", 0.0)
    saturated_white_pct = metrics.get("saturated_white_pct", 0.0)
    saturated_black_pct = metrics.get("saturated_black_pct", 0.0)

    # A. Flou excessif
    if lap_var < cfg["laplacian_min"]:
        defects.append({
            "type": "blur",
            "label": f"🌫️ Flou extrême (Netteté: {lap_var:.1f} / seuil {cfg['laplacian_min']})",
            "severity": "critical" if lap_var < (cfg["laplacian_min"] * 0.5) else "major",
            "value": round(lap_var, 1)
        })

    # B. Sous-exposition
    if mean_lum < cfg["lum_min"] or saturated_black_pct > 60.0:
        defects.append({
            "type": "underexposed",
            "label": f"🌑 Trop sombre / Sous-exposée (Luminosité: {mean_lum:.1f}/255)",
            "severity": "critical" if mean_lum < 25.0 else "major",
            "value": round(mean_lum, 1)
        })

    # C. Surexposition
    if mean_lum > cfg["lum_max"] or saturated_white_pct > 35.0:
        defects.append({
            "type": "overexposed",
            "label": f"☀️ Surexposée / Reflet brûlé (Luminosité: {mean_lum:.1f}/255, {saturated_white_pct:.1f}% saturé)",
            "severity": "major",
            "value": round(mean_lum, 1)
        })

    # D. Contraste
    if contrast_std < cfg["contrast_min"]:
        defects.append({
            "type": "low_contrast",
            "label": f"📉 Contraste très faible (Écart-type: {contrast_std:.1f})",
            "severity": "major",
            "value": round(contrast_std, 1)
        })

    # E. Résolution & Dimensions
    if min_dim < cfg["min_dim"] or total_pixels < cfg["min_pixels"]:
        defects.append({
            "type": "low_resolution",
            "label": f"🔍 Basse résolution ({w}x{h} px, min attendu: {cfg['min_dim']}px)",
            "severity": "major",
            "value": min_dim
        })

    # F. Ratio d'aspect aberrant
    if aspect_ratio > cfg["aspect_ratio_max"] or aspect_ratio < cfg["aspect_ratio_min"]:
        defects.append({
            "type": "aspect_ratio",
            "label": f"📐 Ratio d'aspect extrême ({aspect_ratio}:1, risque de déformation à l'inférence)",
            "severity": "minor",
            "value": aspect_ratio
        })

    # Scores
    sharpness_score = min(100.0, (lap_var / 250.0) * 100.0)
    exposure_diff = abs(mean_lum - 120.0)
    exposure_score = max(0.0, 100.0 - (exposure_diff / 120.0) * 100.0)
    contrast_score = min(100.0, (contrast_std / 50.0) * 100.0)
    resolution_score = min(100.0, (min_dim / 700.0) * 100.0)

    raw_score = (
        sharpness_score * 0.40 +
        exposure_score * 0.25 +
        contrast_score * 0.20 +
        resolution_score * 0.15
    )

    critical_count = sum(1 for d in defects if d.get("severity") == "critical")
    major_count = sum(1 for d in defects if d.get("severity") == "major")

    penalized_score = raw_score - (critical_count * 35.0) - (major_count * 15.0)
    final_score = max(5.0, min(100.0, round(penalized_score, 1)))

    is_bad = (len(defects) > 0) or (final_score < cfg["reject_score_thresh"])

    status = "good"
    if critical_count > 0 or final_score < 40.0:
        status = "critical"
    elif is_bad:
        status = "warning"

    return {
        "filename": filename,
        "is_bad": is_bad,
        "quality_score": final_score,
        "status": status,
        "defects": defects,
        "warnings": warnings_list,
        "has_label": boxes_count > 0,
        "boxes_count": boxes_count,
        "metrics": metrics
    }


def find_image_file(fname: str) -> Optional[Tuple[Path, Optional[Path], str, str]]:
    """
    Localise une photo et son label correspondant dans le dataset (raw_images, zenodo, hail, splits).
    Retourne (image_path, label_path, origin_code, source_label) ou None.
    """
    stem = Path(fname).stem
    # 1. raw_images
    p_raw = RAW_IMAGES_DIR / fname
    if p_raw.exists():
        lbl = RAW_LABELS_DIR / f"{stem}.txt"
        return p_raw, (lbl if lbl.exists() else None), "raw", "Mes photos / Web"
    # 2. zenodo
    p_zen = ZENODO_IMAGES_DIR / fname
    if p_zen.exists():
        lbl = ZENODO_LABELS_DIR / f"{stem}.txt"
        return p_zen, (lbl if lbl.exists() else None), "zenodo", "Zenodo"
    # 3. hail damage
    p_hail = HAIL_IMAGES_DIR / fname
    if p_hail.exists():
        lbl = HAIL_LABELS_DIR / f"{stem}.txt"
        return p_hail, (lbl if lbl.exists() else None), "hail", "Grêle (Hail)"
    # 4. train split
    p_tr = TRAIN_IMAGES_DIR / fname
    if p_tr.exists():
        lbl = TRAIN_LABELS_DIR / f"{stem}.txt"
        return p_tr, (lbl if lbl.exists() else None), "train", "Train split"
    # 5. val split
    p_val = DATASET_DIR / "images" / "val" / fname
    if p_val.exists():
        lbl = DATASET_DIR / "labels" / "val" / f"{stem}.txt"
        return p_val, (lbl if lbl.exists() else None), "val", "Val split"
    return None


def scan_dataset_quality(
    images_dir: Optional[Path] = None,
    labels_dir: Optional[Path] = None,
    preset_name: str = "standard",
    target: str = "all"
) -> Dict[str, Any]:
    """
    Analyse l'ensemble des images d'un dossier ou de tout le dataset et produit un rapport de qualité exhaustif.
    Supporte target: 'all', 'raw', 'zenodo', 'hail', 'train'.
    """
    items_to_scan: List[Tuple[Path, Optional[Path], str, str]] = []

    if target == "raw":
        if RAW_IMAGES_DIR.exists():
            for p in sorted(RAW_IMAGES_DIR.glob("*")):
                if p.suffix.lower() in VALID_EXTENSIONS:
                    lbl = RAW_LABELS_DIR / f"{p.stem}.txt"
                    items_to_scan.append((p, (lbl if lbl.exists() else None), "raw", "Mes photos / Web"))
    elif target == "zenodo":
        if ZENODO_IMAGES_DIR.exists():
            for p in sorted(ZENODO_IMAGES_DIR.glob("*")):
                if p.suffix.lower() in VALID_EXTENSIONS:
                    lbl = ZENODO_LABELS_DIR / f"{p.stem}.txt"
                    items_to_scan.append((p, (lbl if lbl.exists() else None), "zenodo", "Zenodo"))
    elif target == "hail":
        if HAIL_IMAGES_DIR.exists():
            for p in sorted(HAIL_IMAGES_DIR.glob("*")):
                if p.suffix.lower() in VALID_EXTENSIONS:
                    lbl = HAIL_LABELS_DIR / f"{p.stem}.txt"
                    items_to_scan.append((p, (lbl if lbl.exists() else None), "hail", "Grêle (Hail)"))
    elif target == "train":
        if TRAIN_IMAGES_DIR.exists():
            for p in sorted(TRAIN_IMAGES_DIR.glob("*")):
                if p.suffix.lower() in VALID_EXTENSIONS:
                    lbl = TRAIN_LABELS_DIR / f"{p.stem}.txt"
                    items_to_scan.append((p, (lbl if lbl.exists() else None), "train", "Train split"))
    elif images_dir is not None and target not in ("all", "zenodo", "hail", "train"):
        if images_dir.exists():
            for p in sorted(images_dir.glob("*")):
                if p.suffix.lower() in VALID_EXTENSIONS:
                    lbl = (labels_dir / f"{p.stem}.txt") if labels_dir else None
                    items_to_scan.append((p, lbl, "custom", "Dossier personnalisé"))
    else:
        # target == "all" : inspection exhaustive de toutes les sources
        if RAW_IMAGES_DIR.exists():
            for p in sorted(RAW_IMAGES_DIR.glob("*")):
                if p.suffix.lower() in VALID_EXTENSIONS:
                    lbl = RAW_LABELS_DIR / f"{p.stem}.txt"
                    items_to_scan.append((p, (lbl if lbl.exists() else None), "raw", "Mes photos / Web"))
        if ZENODO_IMAGES_DIR.exists():
            for p in sorted(ZENODO_IMAGES_DIR.glob("*")):
                if p.suffix.lower() in VALID_EXTENSIONS:
                    lbl = ZENODO_LABELS_DIR / f"{p.stem}.txt"
                    items_to_scan.append((p, (lbl if lbl.exists() else None), "zenodo", "Zenodo"))
        if HAIL_IMAGES_DIR.exists():
            for p in sorted(HAIL_IMAGES_DIR.glob("*")):
                if p.suffix.lower() in VALID_EXTENSIONS:
                    lbl = HAIL_LABELS_DIR / f"{p.stem}.txt"
                    items_to_scan.append((p, (lbl if lbl.exists() else None), "hail", "Grêle (Hail)"))

    cache = {}
    if QUALITY_CACHE_FILE.exists():
        try:
            cache = json.loads(QUALITY_CACHE_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass

    results = []
    bad_images = []
    defect_counts = {
        "blur": 0,
        "underexposed": 0,
        "overexposed": 0,
        "low_contrast": 0,
        "low_resolution": 0,
        "aspect_ratio": 0,
        "corrupted": 0
    }

    cache_updated = False
    new_assessed_count = 0
    for img_p, lbl_p, origin, source_label in items_to_scan:
        mtime = img_p.stat().st_mtime
        cached = cache.get(img_p.name)
        if cached and len(cached) == 2 and abs(cached[0] - mtime) < 0.001:
            cached_res = cached[1]
            if preset_name == "standard" and "metrics" in cached_res:
                res = dict(cached_res)
            elif "metrics" in cached_res:
                res = assess_from_metrics(
                    img_p.name,
                    cached_res["metrics"],
                    boxes_count=cached_res.get("boxes_count", 0),
                    warnings=cached_res.get("warnings", []),
                    preset_name=preset_name
                )
            else:
                res = dict(cached_res)
        else:
            res = assess_single_image(img_p, label_path=lbl_p, preset_name=preset_name)
            cache[img_p.name] = (mtime, res)
            cache_updated = True
            new_assessed_count += 1
            if new_assessed_count % 40 == 0:
                try:
                    QUALITY_CACHE_FILE.write_text(json.dumps(cache), encoding="utf-8")
                except Exception:
                    pass

        res["origin"] = origin
        res["source_label"] = source_label
        results.append(res)

        if res.get("is_bad"):
            bad_images.append(res)
            for d in res.get("defects", []):
                dtype = d.get("type", "corrupted")
                defect_counts[dtype] = defect_counts.get(dtype, 0) + 1

    if cache_updated:
        try:
            QUALITY_CACHE_FILE.write_text(json.dumps(cache), encoding="utf-8")
        except Exception:
            pass

    bad_images.sort(key=lambda x: x.get("quality_score", 0))

    return {
        "status": "success",
        "target": target,
        "preset": preset_name,
        "preset_details": PRESETS.get(preset_name, PRESETS["standard"]),
        "total_scanned": len(items_to_scan),
        "bad_count": len(bad_images),
        "good_count": len(items_to_scan) - len(bad_images),
        "bad_images": bad_images,
        "summary": defect_counts
    }


def quarantine_bad_images(
    filenames: Optional[List[str]] = None,
    backup_dir: Path = BACKUP_QUALITY_DIR,
    action: str = "backup",
    preset_name: str = "standard",
    images_dir: Optional[Path] = None,
    labels_dir: Optional[Path] = None
) -> Dict[str, Any]:
    """
    Déplace en quarantaine les images de mauvaise qualité (et leurs labels .txt associés).
    Supporte multi-dossiers (raw_images, zenodo/images, hail_damage, etc.).
    Permet de nettoyer immédiatement le dataset d'entraînement sans risquer de perte définitive.
    """
    backup_images_dir = backup_dir / "images"
    backup_labels_dir = backup_dir / "labels"
    backup_images_dir.mkdir(parents=True, exist_ok=True)
    backup_labels_dir.mkdir(parents=True, exist_ok=True)

    if not filenames:
        scan_res = scan_dataset_quality(target="all", preset_name=preset_name)
        target_files = [item["filename"] for item in scan_res["bad_images"]]
    else:
        target_files = filenames

    quarantined = []
    manifest_entries = []

    cache = {}
    if QUALITY_CACHE_FILE.exists():
        try:
            cache = json.loads(QUALITY_CACHE_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass

    for fname in target_files:
        found = find_image_file(fname)
        if not found:
            if images_dir and (images_dir / fname).exists():
                src_img = images_dir / fname
                stem = Path(fname).stem
                src_lbl = (labels_dir / f"{stem}.txt") if labels_dir else None
                origin = "custom"
                source_lbl = "Dossier personnalisé"
            else:
                continue
        else:
            src_img, src_lbl, origin, source_lbl = found
            stem = Path(fname).stem

        # Évaluation pour le manifeste
        info = assess_single_image(src_img, label_path=src_lbl, preset_name=preset_name)

        if action == "delete":
            src_img.unlink(missing_ok=True)
            if src_lbl and src_lbl.exists():
                src_lbl.unlink(missing_ok=True)
            quarantined.append({"filename": fname, "action": "deleted"})
        else:
            dst_img = backup_images_dir / fname
            shutil.move(str(src_img), str(dst_img))

            if src_lbl and src_lbl.exists():
                dst_lbl = backup_labels_dir / f"{stem}.txt"
                shutil.move(str(src_lbl), str(dst_lbl))

            quarantined.append({"filename": fname, "action": "quarantined"})
            manifest_entries.append({
                "filename": fname,
                "origin_dir": str(src_img.parent),
                "origin_label_dir": str(src_lbl.parent) if (src_lbl and src_lbl.exists()) else None,
                "origin_name": origin,
                "source_label": source_lbl,
                "timestamp": datetime.now().isoformat(),
                "quality_score": info.get("quality_score", 0),
                "defects": [d["label"] if isinstance(d, dict) else str(d) for d in info.get("defects", [])],
                "metrics": info.get("metrics", {})
            })

        # Nettoyage des splits train / val pour que l'image disparaisse immédiatement
        for split in ["train", "val"]:
            sp_img = DATASET_DIR / "images" / split / fname
            sp_lbl = DATASET_DIR / "labels" / split / f"{stem}.txt"
            if sp_img.exists():
                try:
                    sp_img.unlink()
                except Exception:
                    pass
            if sp_lbl.exists():
                try:
                    sp_lbl.unlink()
                except Exception:
                    pass

        cache.pop(fname, None)

    try:
        QUALITY_CACHE_FILE.write_text(json.dumps(cache), encoding="utf-8")
    except Exception:
        pass

    # Purge des caches YOLO
    for c in DATASET_DIR.rglob("*.cache"):
        try:
            c.unlink()
        except Exception:
            pass

    # Mise à jour du manifeste JSON d'historique
    if manifest_entries and action == "backup":
        manifest_file = backup_dir / "quarantine_manifest.json"
        existing = []
        if manifest_file.exists():
            try:
                with open(manifest_file, "r", encoding="utf-8") as f:
                    existing = json.load(f)
            except Exception:
                pass
        existing_filenames = {e.get("filename") for e in manifest_entries}
        filtered_existing = [e for e in existing if e.get("filename") not in existing_filenames]
        filtered_existing.extend(manifest_entries)
        with open(manifest_file, "w", encoding="utf-8") as f:
            json.dump(filtered_existing, f, indent=2, ensure_ascii=False)

    return {
        "status": "success",
        "action": action,
        "count": len(quarantined),
        "quarantined_files": quarantined,
        "backup_directory": str(backup_dir) if action == "backup" else None
    }


def restore_quarantined_images(
    filenames: Optional[List[str]] = None,
    backup_dir: Path = BACKUP_QUALITY_DIR,
    images_dir: Optional[Path] = None,
    labels_dir: Optional[Path] = None
) -> Dict[str, Any]:
    """
    Restaure des images précédemment mises en quarantaine vers leur dossier d'origine (raw_images, zenodo, hail, etc.).
    """
    backup_images_dir = backup_dir / "images"
    backup_labels_dir = backup_dir / "labels"
    manifest_file = backup_dir / "quarantine_manifest.json"
    restored = []

    if not backup_images_dir.exists():
        return {"status": "ok", "message": "Aucune image en quarantaine.", "count": 0}

    targets = filenames if filenames else [p.name for p in backup_images_dir.glob("*") if p.suffix.lower() in VALID_EXTENSIONS]

    manifest_map = {}
    manifest_list = []
    if manifest_file.exists():
        try:
            with open(manifest_file, "r", encoding="utf-8") as f:
                manifest_list = json.load(f)
                manifest_map = {e.get("filename"): e for e in manifest_list}
        except Exception:
            pass

    for fname in targets:
        src_img = backup_images_dir / fname
        stem = Path(fname).stem
        src_lbl = backup_labels_dir / f"{stem}.txt"

        if not src_img.exists():
            continue

        meta = manifest_map.get(fname, {})
        orig_dir_str = meta.get("origin_dir")
        orig_lbl_str = meta.get("origin_label_dir")

        if orig_dir_str and Path(orig_dir_str).exists():
            dst_img_dir = Path(orig_dir_str)
            dst_lbl_dir = Path(orig_lbl_str) if (orig_lbl_str and Path(orig_lbl_str).exists()) else (dst_img_dir.parent / "labels")
        elif images_dir and images_dir.exists():
            dst_img_dir = images_dir
            dst_lbl_dir = labels_dir if labels_dir else RAW_LABELS_DIR
        else:
            dst_img_dir = RAW_IMAGES_DIR
            dst_lbl_dir = RAW_LABELS_DIR

        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        dst_img = dst_img_dir / fname
        shutil.move(str(src_img), str(dst_img))
        if src_lbl.exists():
            dst_lbl = dst_lbl_dir / f"{stem}.txt"
            shutil.move(str(src_lbl), str(dst_lbl))
        restored.append(fname)

    if manifest_list and restored:
        restored_set = set(restored)
        remaining_manifest = [e for e in manifest_list if e.get("filename") not in restored_set]
        try:
            with open(manifest_file, "w", encoding="utf-8") as f:
                json.dump(remaining_manifest, f, indent=2, ensure_ascii=False)
        except Exception:
            pass

    # Purge des caches
    for c in DATASET_DIR.rglob("*.cache"):
        try:
            c.unlink()
        except Exception:
            pass

    return {
        "status": "success",
        "count": len(restored),
        "restored_files": restored
    }


def list_quarantined_images(backup_dir: Path = BACKUP_QUALITY_DIR) -> Dict[str, Any]:
    """
    Liste les images actuellement en quarantaine et leurs raisons de rejet.
    """
    backup_images_dir = backup_dir / "images"
    manifest_file = backup_dir / "quarantine_manifest.json"

    manifest_map = {}
    if manifest_file.exists():
        try:
            with open(manifest_file, "r", encoding="utf-8") as f:
                entries = json.load(f)
                for e in entries:
                    manifest_map[e.get("filename")] = e
        except Exception:
            pass

    items = []
    if backup_images_dir.exists():
        for p in sorted(backup_images_dir.glob("*")):
            if p.suffix.lower() in VALID_EXTENSIONS:
                meta = manifest_map.get(p.name, {})
                items.append({
                    "filename": p.name,
                    "url": f"/api/v1/studio/quality/quarantined-image/{p.name}",
                    "timestamp": meta.get("timestamp"),
                    "quality_score": meta.get("quality_score", 0),
                    "source_label": meta.get("source_label", "Dataset initial"),
                    "origin_name": meta.get("origin_name", "raw"),
                    "defects": meta.get("defects", ["Rejeté lors d'un scan qualité"])
                })

    return {
        "status": "success",
        "total": len(items),
        "items": items
    }


def main():
    parser = argparse.ArgumentParser(description="DentContext AI - Audit & Filtre de Qualité Dataset")
    parser.add_argument("--preset", choices=["standard", "strict", "permissive"], default="standard", help="Sensibilité du filtre")
    parser.add_argument("--target", choices=["all", "raw", "zenodo", "hail", "train"], default="all", help="Portée de l'audit")
    parser.add_argument("--dir", type=str, default=None, help="Dossier spécifique optionnel à scanner")
    parser.add_argument("--quarantine", action="store_true", help="Met immédiatement les mauvaises images en quarantaine")
    parser.add_argument("--delete", action="store_true", help="Supprime définitivement les mauvaises images")
    parser.add_argument("--restore-all", action="store_true", help="Restaure toutes les images de la quarantaine")
    parser.add_argument("--json", action="store_true", help="Sortie JSON")

    args = parser.parse_args()

    if args.restore_all:
        res = restore_quarantined_images()
        print(f"✅ {res['count']} image(s) restaurée(s) vers leur dossier d'origine.")
        return

    images_path = Path(args.dir) if args.dir else None
    report = scan_dataset_quality(images_dir=images_path, preset_name=args.preset, target=args.target)

    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return

    print("=" * 70)
    print(f"🛡️  AUDIT DE QUALITÉ DU DATASET ({report['preset_details']['name']})")
    print(f"Portée cible : {report.get('target', 'all')}")
    print(f"Photos scannées : {report['total_scanned']}")
    print(f"✅ Photos conformes : {report['good_count']}")
    print(f"⚠️  Photos toxiques / Rejetées : {report['bad_count']}")
    print("-" * 70)

    if report["bad_count"] > 0:
        print("\nRépartition des anomalies détectées :")
        for k, v in report["summary"].items():
            if v > 0:
                print(f" • {k:16s} : {v} photo(s)")

        print("\nDétail des photos problématiques :")
        for item in report["bad_images"][:20]:
            print(f"\n📸 {item['filename']} [{item.get('source_label', '')}] (Score: {item['quality_score']}/100 - {item['status'].upper()})")
            for d in item["defects"]:
                print(f"   └─ {d['label']}")
        if len(report["bad_images"]) > 20:
            print(f"\n... et {len(report['bad_images']) - 20} autre(s) photo(s).")

        if args.quarantine:
            q_res = quarantine_bad_images(
                filenames=[it["filename"] for it in report["bad_images"]],
                action="backup",
                preset_name=args.preset
            )
            print(f"\n📦 {q_res['count']} photo(s) déplacée(s) vers {q_res['backup_directory']}")
        elif args.delete:
            q_res = quarantine_bad_images(
                filenames=[it["filename"] for it in report["bad_images"]],
                action="delete",
                preset_name=args.preset
            )
            print(f"\n🗑️  {q_res['count']} photo(s) supprimée(s) définitivement.")
        else:
            print(f"\n💡 Pour isoler ces photos et protéger votre train :")
            print(f"   python image_quality.py --quarantine")
    else:
        print("\n✨ Félicitations ! Aucune photo toxique détectée. Votre dataset est prêt pour un entraînement optimal.")

    print("=" * 70)


if __name__ == "__main__":
    main()
