"""
DentContext AI - Module Studio d'Annotation & Entraînement Intégré (studio.py)
Permet à l'utilisateur de constituer son propre dataset, délimiter ses bosses par Bounding Boxes (Square)
avec zoom/pan, et fine-tuner le modèle YOLO26s Détection directement.
"""

import os
import sys
import glob
import shutil
import asyncio
import threading
import json
import time
import uuid
import re
import base64
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Set

import cv2
import numpy as np

from fastapi import APIRouter, UploadFile, File, Form, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse, HTMLResponse, StreamingResponse
from pydantic import BaseModel

studio_router = APIRouter(prefix="/api/v1/studio", tags=["Studio"])

WORKSPACE_ROOT = Path(__file__).parent.parent.parent
DATASET_DIR = WORKSPACE_ROOT / "dataset"
RAW_IMAGES_DIR = DATASET_DIR / "raw_images"
RAW_LABELS_DIR = DATASET_DIR / "raw_labels"
ZENODO_DIR = DATASET_DIR / "zenodo"
ZENODO_IMAGES_DIR = ZENODO_DIR / "images"
ZENODO_LABELS_DIR = ZENODO_DIR / "labels"
HAIL_DIR = DATASET_DIR / "hail_damage"
HAIL_IMAGES_DIR = HAIL_DIR / "images"
HAIL_LABELS_DIR = HAIL_DIR / "labels"
TEMPLATES_DIR = Path(__file__).parent / "templates"
SCRIPTS_DIR = WORKSPACE_ROOT / "scripts"  # export_for_colab, train_yolo, detect_duplicates, image_quality…

# Jeu de benchmark choisi à la main : jamais utilisé pour l'entraînement.
# Structure lue telle quelle par benchmark_models.py (images/val + labels/val).
BENCH_DIR = WORKSPACE_ROOT / "jeux_de_test" / "dataset_benchmark"
BENCH_IMAGES_DIR = BENCH_DIR / "images" / "val"
BENCH_LABELS_DIR = BENCH_DIR / "labels" / "val"
BENCH_SOURCE = "Benchmark"

RAW_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
RAW_LABELS_DIR.mkdir(parents=True, exist_ok=True)
try:
    BENCH_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    BENCH_LABELS_DIR.mkdir(parents=True, exist_ok=True)
    _bench_readme = BENCH_DIR / "LISEZMOI.txt"
    if not _bench_readme.exists():
        _bench_readme.write_text(
            "Jeu de benchmark choisi à la main\n"
            "==================================\n\n"
            "Mets tes photos de test dans images/val/ (jpg, png, webp...).\n"
            "Annote-les ensuite dans le Studio (dossier « 🎯 Benchmark ») : les annotations\n"
            "sont enregistrées dans labels/val/. Une photo sans bosse = fichier .txt vide.\n\n"
            "Ces photos ne servent JAMAIS à l'entraînement : l'export Colab les ignore,\n"
            "et retire aussi de l'entraînement toute photo identique (même nom ou même contenu).\n",
            encoding="utf-8",
        )
except Exception as _e:
    print(f"[Studio] Impossible de créer {BENCH_DIR} : {_e}")

_BENCH_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".avif", ".tif", ".tiff", ".jfif"}


def get_bench_filenames() -> Set[str]:
    """Noms des photos du jeu de benchmark (petit dossier : relu à chaque appel)."""
    if not BENCH_IMAGES_DIR.exists():
        return set()
    try:
        with os.scandir(BENCH_IMAGES_DIR) as it:
            return {e.name for e in it if e.is_file() and not e.name.startswith((".", "__"))
                    and os.path.splitext(e.name)[1].lower() in _BENCH_EXTS}
    except Exception:
        return set()


def get_bench_label_stems() -> Set[str]:
    if not BENCH_LABELS_DIR.exists():
        return set()
    try:
        with os.scandir(BENCH_LABELS_DIR) as it:
            return {e.name[:-4] for e in it if e.name.endswith(".txt") and not e.name.startswith(".")}
    except Exception:
        return set()


def _bench_stem_of(stem_or_filename: str) -> Optional[str]:
    """Stem si le nom correspond à une photo du benchmark, sinon None."""
    names = get_bench_filenames()
    if stem_or_filename in names:
        return os.path.splitext(stem_or_filename)[0]
    stems = {os.path.splitext(n)[0] for n in names}
    base = os.path.splitext(stem_or_filename)[0] if os.path.splitext(stem_or_filename)[1].lower() in _BENCH_EXTS | {".txt"} else stem_or_filename
    return base if base in stems else None


_zenodo_filenames_cache: Optional[Set[str]] = None
_zenodo_cache_mtime: float = 0.0

def get_zenodo_filenames() -> Set[str]:
    """Retourne l'ensemble des noms d'images Zenodo en cache mémoire (< 0.0001s)."""
    global _zenodo_filenames_cache, _zenodo_cache_mtime
    if not ZENODO_IMAGES_DIR.exists():
        _zenodo_filenames_cache = set()
        return _zenodo_filenames_cache
    try:
        st = ZENODO_IMAGES_DIR.stat()
        if _zenodo_filenames_cache is not None and _zenodo_cache_mtime == st.st_mtime:
            return _zenodo_filenames_cache
        with os.scandir(ZENODO_IMAGES_DIR) as it:
            _zenodo_filenames_cache = {e.name for e in it if not e.name.startswith(".")}
        _zenodo_cache_mtime = st.st_mtime
    except Exception:
        _zenodo_filenames_cache = set()
    return _zenodo_filenames_cache


_zenodo_labels_cache: Optional[Set[str]] = None
_zenodo_labels_mtime: float = 0.0

def get_zenodo_label_stems() -> Set[str]:
    """Retourne l'ensemble des stems de labels Zenodo en cache mémoire (< 0.0001s)."""
    global _zenodo_labels_cache, _zenodo_labels_mtime
    if not ZENODO_LABELS_DIR.exists():
        _zenodo_labels_cache = set()
        return _zenodo_labels_cache
    try:
        st = ZENODO_LABELS_DIR.stat()
        if _zenodo_labels_cache is not None and _zenodo_labels_mtime == st.st_mtime:
            return _zenodo_labels_cache
        with os.scandir(ZENODO_LABELS_DIR) as it:
            _zenodo_labels_cache = {e.name[:-4] for e in it if e.name.endswith(".txt")}
        _zenodo_labels_mtime = st.st_mtime
    except Exception:
        _zenodo_labels_cache = set()
    return _zenodo_labels_cache


_hail_filenames_cache: Optional[Set[str]] = None
_hail_cache_mtime: float = 0.0

def get_hail_filenames() -> Set[str]:
    """Retourne l'ensemble des noms d'images Grêle en cache mémoire (< 0.0001s)."""
    global _hail_filenames_cache, _hail_cache_mtime
    if not HAIL_IMAGES_DIR.exists():
        _hail_filenames_cache = set()
        return _hail_filenames_cache
    try:
        st = HAIL_IMAGES_DIR.stat()
        if _hail_filenames_cache is not None and _hail_cache_mtime == st.st_mtime:
            return _hail_filenames_cache
        with os.scandir(HAIL_IMAGES_DIR) as it:
            _hail_filenames_cache = {e.name for e in it if not e.name.startswith(".")}
        _hail_cache_mtime = st.st_mtime
    except Exception:
        _hail_filenames_cache = set()
    return _hail_filenames_cache


_hail_labels_cache: Optional[Set[str]] = None
_hail_labels_mtime: float = 0.0

def get_hail_label_stems() -> Set[str]:
    """Retourne l'ensemble des stems de labels Grêle en cache mémoire (< 0.0001s)."""
    global _hail_labels_cache, _hail_labels_mtime
    if not HAIL_LABELS_DIR.exists():
        _hail_labels_cache = set()
        return _hail_labels_cache
    try:
        st = HAIL_LABELS_DIR.stat()
        if _hail_labels_cache is not None and _hail_labels_mtime == st.st_mtime:
            return _hail_labels_cache
        with os.scandir(HAIL_LABELS_DIR) as it:
            _hail_labels_cache = {e.name[:-4] for e in it if e.name.endswith(".txt")}
        _hail_labels_mtime = st.st_mtime
    except Exception:
        _hail_labels_cache = set()
    return _hail_labels_cache


def find_image_path(filename: str) -> Optional[Path]:
    """Résout le chemin d'une image dans raw_images, zenodo/images, hail_damage/images ou sous-dossiers de split."""
    if filename in get_bench_filenames():
        return BENCH_IMAGES_DIR / filename
    if filename in get_zenodo_filenames():
        return ZENODO_IMAGES_DIR / filename
    if filename in get_hail_filenames():
        return HAIL_IMAGES_DIR / filename
    p = RAW_IMAGES_DIR / filename
    if p.exists():
        return p
    for s in ["train", "val"]:
        cand = DATASET_DIR / "images" / s / filename
        if cand.exists():
            return cand
    return None


def find_label_path(stem_or_filename: str) -> Optional[Path]:
    """Résout le chemin du label dans zenodo/labels, hail_damage/labels ou raw_labels."""
    if "." in stem_or_filename:
        stem, ext = os.path.splitext(stem_or_filename)
        if ext.lower() not in (".txt", ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".avif", ".tif", ".tiff", ".jfif"):
            stem = stem_or_filename
    else:
        stem = stem_or_filename

    bench_stem = _bench_stem_of(stem_or_filename)
    if bench_stem is not None:
        return BENCH_LABELS_DIR / f"{bench_stem}.txt"
    if stem in get_zenodo_label_stems():
        return ZENODO_LABELS_DIR / f"{stem}.txt"
    if stem in get_hail_label_stems():
        return HAIL_LABELS_DIR / f"{stem}.txt"
    lbl = RAW_LABELS_DIR / f"{stem}.txt"
    if lbl.exists():
        return lbl
    return None


_studio_detector = None


def get_studio_detector():
    """Charge ou réutilise le détecteur YOLO DentContext calibré."""
    global _studio_detector
    if _studio_detector is None:
        from .detector import DentDetectorYOLO26s
        _studio_detector = DentDetectorYOLO26s()
    return _studio_detector

# État global du processus d'entraînement
training_state = {
    "status": "idle",  # "idle", "training", "completed", "error", "cancelled"
    "progress": 0,
    "current_epoch": 0,
    "total_epochs": 0,
    "metrics": {
        "box_loss": 0.0,
        "cls_loss": 0.0,
        "dfl_loss": 0.0,
        "precision": 0.0,
        "recall": 0.0,
        "map50_box": 0.0
    },
    "logs": [],
    "summary": None,
    "error_message": None
}


class BoxItem(BaseModel):
    class_id: int = 0
    x1: float
    y1: float
    x2: float
    y2: float


class PolygonItem(BaseModel):
    class_id: int = 0
    points: Optional[List[List[float]]] = None
    normalized: List[List[float]]


class SaveLabelsRequest(BaseModel):
    boxes: Optional[List[BoxItem]] = []
    polygons: Optional[List[PolygonItem]] = []


METADATA_ECLAIRAGE_FILE = DATASET_DIR / "metadata_eclairage.json"
METADATA_SOURCE_FILE = DATASET_DIR / "metadata_source.json"
METADATA_VIDEO_FRAMES_FILE = DATASET_DIR / "metadata_video_frames.json"
# Statut de vérification par photo : "done" (vérifiée, 0 bosse = photo saine) / "skip" (écartée de l'entraînement)
# Absente du fichier = "todo" (à vérifier). Lu aussi par export_for_colab.py pour exclure les photos écartées.
METADATA_REVIEW_FILE = DATASET_DIR / "metadata_review.json"
REVIEW_STATUSES = ("todo", "done", "skip")


class SetLightingRequest(BaseModel):
    lighting: str  # "Jour", "Lampe PDR", "Non précisé"


class SetSourceRequest(BaseModel):
    source: str  # "Mes photos", "Internet"


class BatchSetSourceRequest(BaseModel):
    filenames: List[str]
    source: str


class ColabConfigRequest(BaseModel):
    sources: Optional[Dict[str, bool]] = None
    excluded_filenames: Optional[List[str]] = None


class ColabToggleRequest(BaseModel):
    source: str
    included: Optional[bool] = None


def load_lighting_metadata() -> Dict[str, str]:
    if METADATA_ECLAIRAGE_FILE.exists():
        try:
            return json.loads(METADATA_ECLAIRAGE_FILE.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_lighting_metadata(meta: Dict[str, str]):
    try:
        METADATA_ECLAIRAGE_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = METADATA_ECLAIRAGE_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(METADATA_ECLAIRAGE_FILE)
    except Exception as e:
        print(f"[Lighting Metadata] Erreur sauvegarde : {e}")


def load_source_metadata() -> Dict[str, str]:
    if METADATA_SOURCE_FILE.exists():
        try:
            return json.loads(METADATA_SOURCE_FILE.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_source_metadata(meta: Dict[str, str]):
    try:
        METADATA_SOURCE_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = METADATA_SOURCE_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(METADATA_SOURCE_FILE)
    except Exception as e:
        print(f"[Source Metadata] Erreur sauvegarde : {e}")


def load_video_frames_metadata() -> Dict[str, dict]:
    if METADATA_VIDEO_FRAMES_FILE.exists():
        try:
            return json.loads(METADATA_VIDEO_FRAMES_FILE.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_video_frames_metadata(meta: Dict[str, dict]):
    try:
        METADATA_VIDEO_FRAMES_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = METADATA_VIDEO_FRAMES_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(METADATA_VIDEO_FRAMES_FILE)
    except Exception as e:
        print(f"[Video Frames Metadata] Erreur sauvegarde : {e}")


def load_review_metadata() -> Dict[str, dict]:
    if METADATA_REVIEW_FILE.exists():
        try:
            data = json.loads(METADATA_REVIEW_FILE.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}
    return {}


def save_review_metadata(meta: Dict[str, dict]):
    try:
        METADATA_REVIEW_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = METADATA_REVIEW_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(METADATA_REVIEW_FILE)
    except Exception as e:
        print(f"[Review Metadata] Erreur sauvegarde : {e}")


def review_status_of(filename: str, review_meta: Dict[str, dict]) -> str:
    entry = review_meta.get(filename)
    status = entry.get("status") if isinstance(entry, dict) else None
    return status if status in REVIEW_STATUSES else "todo"


def compute_review_counts(review_meta: Dict[str, dict], filenames: List[str]) -> Dict[str, int]:
    counts = {"todo": 0, "done": 0, "skip": 0}
    for fn in filenames:
        counts[review_status_of(fn, review_meta)] += 1
    return counts


def migrate_filename_metadata(rename_map: Dict[str, str]):
    """Reporte les métadonnées par nom de fichier (éclairage, origine, vérification, extraits vidéo)
    après un renommage, sinon la photo « 5.jpg » renumérotée hérite des étiquettes de l'ancienne « 5.jpg »."""
    if not rename_map:
        return
    for load, save in (
        (load_lighting_metadata, save_lighting_metadata),
        (load_source_metadata, save_source_metadata),
        (load_review_metadata, save_review_metadata),
        (load_video_frames_metadata, save_video_frames_metadata),
    ):
        try:
            meta = load()
            if not meta:
                continue
            migrated = {k: v for k, v in meta.items() if k not in rename_map}  # fichiers non renommés (zenodo, grêle…)
            for old, new in rename_map.items():
                if old in meta:
                    migrated[new] = meta[old]
            save(migrated)
        except Exception as e:
            print(f"[Metadata] Migration après renommage impossible : {e}")


def get_image_source(filename: str, source_meta: Dict[str, str]) -> str:
    if filename in get_zenodo_filenames():
        return "Zenodo"
    if filename in get_hail_filenames():
        return "Grêle (Hail)"
    if filename in source_meta:
        return source_meta[filename]
    name_upper = filename.upper()
    if name_upper.startswith(("VID_", "VIDEO_")) or "_VID_" in name_upper:
        return "Vidéos"
    if name_upper.startswith("IMG_") or name_upper.startswith("PHOTO_") or name_upper.startswith("MY_") or name_upper.startswith("PERSO_"):
        return "Mes photos"
    return "Internet"


def get_all_dataset_filenames(valid_exts: Set[str]) -> List[str]:
    """Retourne la liste de tous les noms de fichiers images valides du dataset (raw + zenodo + hail_damage)."""
    filenames = []
    if RAW_IMAGES_DIR.exists():
        with os.scandir(RAW_IMAGES_DIR) as it:
            for e in it:
                if not e.name.startswith((".", "__")) and os.path.splitext(e.name)[1].lower() in valid_exts:
                    filenames.append(e.name)
    filenames.extend(list(get_zenodo_filenames()))
    filenames.extend(list(get_hail_filenames()))
    return filenames


def compute_lighting_counts(meta: Dict[str, str], filenames: List[str]) -> Dict[str, int]:
    jour = 0
    lampe = 0
    non_precise = 0
    for fn in filenames:
        val = meta.get(fn, "Non précisé")
        if val == "Jour":
            jour += 1
        elif val == "Lampe PDR":
            lampe += 1
        else:
            non_precise += 1
    return {
        "Jour": jour,
        "Lampe PDR": lampe,
        "Non précisé": non_precise,
        "total": len(filenames)
    }


def compute_folder_tree_stats(filenames: List[str], source_meta: Dict[str, str], lighting_meta: Dict[str, str]) -> Dict[str, Any]:
    stats = {
        "all": {"total": len(filenames)},
        "mes_photos": {
            "total": 0,
            "jour": 0,
            "lampe": 0,
            "non_precise": 0
        },
        "videos": {
            "total": 0,
            "jour": 0,
            "lampe": 0,
            "non_precise": 0
        },
        "internet": {
            "total": 0,
            "jour": 0,
            "lampe": 0,
            "non_precise": 0
        },
        "zenodo": {
            "total": 0,
            "jour": 0,
            "lampe": 0,
            "non_precise": 0
        },
        "hail": {
            "total": 0,
            "jour": 0,
            "lampe": 0,
            "non_precise": 0
        },
        "bench": {
            "total": 0,
            "jour": 0,
            "lampe": 0,
            "non_precise": 0
        }
    }
    zenodo_set = get_zenodo_filenames()
    hail_set = get_hail_filenames()
    bench_set = get_bench_filenames()

    for fn in filenames:
        if fn in bench_set:
            src = BENCH_SOURCE
        elif fn in zenodo_set:
            src = "Zenodo"
        elif fn in hail_set:
            src = "Grêle (Hail)"
        else:
            src = get_image_source(fn, source_meta)
        light = lighting_meta.get(fn, "Non précisé")
        if src == BENCH_SOURCE:
            target = stats["bench"]
        elif src == "Zenodo":
            target = stats["zenodo"]
        elif src == "Grêle (Hail)":
            target = stats["hail"]
        elif src == "Vidéos":
            target = stats["videos"]
        elif src == "Mes photos":
            target = stats["mes_photos"]
        else:
            target = stats["internet"]
        target["total"] += 1
        if light == "Jour":
            target["jour"] += 1
        elif light == "Lampe PDR":
            target["lampe"] += 1
        else:
            target["non_precise"] += 1
    return stats


# Cache persistant sur disque pour éviter de relire des centaines de fichiers à chaque requête
QUALITY_CACHE_FILE = DATASET_DIR / ".quality_cache.json"
LABEL_COUNTS_CACHE_FILE = DATASET_DIR / ".label_counts_cache.json"
THUMBNAILS_DIR = DATASET_DIR / ".thumbnails"
THUMBNAILS_DIR.mkdir(parents=True, exist_ok=True)
ANNOTATIONS_CACHE_FILE = DATASET_DIR / ".annotations_cache.json"
_quality_cache: Dict[str, Tuple[float, Dict[str, Any]]] = {}
_label_counts_cache: Dict[str, Tuple[float, int]] = {}
_img_dimensions_cache: Dict[str, Tuple[int, int]] = {}
_bg_quality_running = False

_colab_export_lock = threading.Lock()
_colab_export_running = False
_colab_export_subscribers: List[Any] = []
_colab_export_last_event: Optional[Dict[str, Any]] = None


def _load_quality_cache() -> Dict[str, Tuple[float, Dict[str, Any]]]:
    if QUALITY_CACHE_FILE.exists():
        try:
            with open(QUALITY_CACHE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                return {k: (v[0], v[1]) for k, v in data.items() if isinstance(v, list) and len(v) == 2}
        except Exception:
            pass
    return {}


def _save_quality_cache(cache: Dict[str, Tuple[float, Dict[str, Any]]]):
    try:
        with open(QUALITY_CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump({k: [v[0], v[1]] for k, v in cache.items()}, f, ensure_ascii=False)
    except Exception:
        pass


def _load_label_counts_cache() -> Dict[str, Tuple[float, int]]:
    if LABEL_COUNTS_CACHE_FILE.exists():
        try:
            with open(LABEL_COUNTS_CACHE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                return {k: (v[0], v[1]) for k, v in data.items() if isinstance(v, list) and len(v) == 2}
        except Exception:
            pass
    return {}


def _save_label_counts_cache(cache: Dict[str, Tuple[float, int]]):
    try:
        with open(LABEL_COUNTS_CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump({k: [v[0], v[1]] for k, v in cache.items()}, f)
    except Exception:
        pass


def _bg_quality_worker(items: List[Tuple[Path, Path, float]]):
    global _bg_quality_running, _quality_cache
    try:
        import image_quality
        updated = False
        for img_path, label_path, mtime in items:
            if not img_path.exists():
                continue
            try:
                q_info = image_quality.assess_single_image(img_path, label_path=label_path, preset_name="standard")
                _quality_cache[img_path.name] = (mtime, q_info)
                updated = True
            except Exception:
                pass

        if updated:
            _save_quality_cache(_quality_cache)
    finally:
        _bg_quality_running = False


def _start_bg_quality_assessment(items: List[Tuple[Path, Path, float]]):
    global _bg_quality_running
    if _bg_quality_running or not items:
        return
    _bg_quality_running = True
    t = threading.Thread(target=_bg_quality_worker, args=(items,), daemon=True)
    t.start()


def sync_and_sanitize_raw_dataset() -> Dict[str, Any]:
    """
    Sanitizer automatique et complet de dataset/raw_images :
    1. Nettoie les fichiers temporaires orphelins (__recompact_*).
    2. Détecte et élimine les doublons de fichiers stricts (mêmes octets SHA-256) nouvellement copiés/collés.
    3. Résout immédiatement les conflits de stems (deux fichiers ayant le même nom de base avec extensions différentes).
    4. Garantit que chaque image a son propre fichier .txt dédié dans raw_labels/.
    5. Supprime les fichiers labels orphelins (fichiers .txt dont l'image n'existe plus).
    6. Garantit un dataset 100% cohérent, sans aucun décalage d'encadrement de bosse.
    """
    import hashlib
    from collections import defaultdict

    valid_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".avif", ".tif", ".tiff", ".jfif"}

    # 1. Nettoyer les fichiers temporaires orphelins
    for tmp in list(RAW_IMAGES_DIR.glob("__recompact_*")) + list(RAW_IMAGES_DIR.glob(".DS_Store")):
        try:
            tmp.unlink()
        except Exception:
            pass
    for tmp in RAW_LABELS_DIR.glob("__recompact_*"):
        try:
            tmp.unlink()
        except Exception:
            pass

    # 2. Lister toutes les images valides
    all_imgs = [
        p for p in RAW_IMAGES_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in valid_exts and not p.name.startswith((".", "__"))
    ]
    if not all_imgs:
        return {"total_images": 0, "fixed_stems": 0, "deduped": 0}

    # 3. Élimination des doublons binaires stricts (optimisé : SHA-256 uniquement sur collisions de taille)
    size_map = defaultdict(list)
    for p in all_imgs:
        try:
            size_map[p.stat().st_size].append(p)
        except Exception:
            pass

    hash_map = defaultdict(list)
    for sz, group in size_map.items():
        if len(group) > 1:
            for p in group:
                try:
                    h = hashlib.sha256()
                    with open(p, "rb") as f:
                        while chunk := f.read(65536):
                            h.update(chunk)
                    hash_map[h.hexdigest()].append(p)
                except Exception:
                    pass

    deduped_count = 0
    for sha, group in hash_map.items():
        if len(group) > 1:
            def _dup_score(img_p: Path) -> int:
                lbl = RAW_LABELS_DIR / f"{img_p.stem}.txt"
                has_ann = 1 if (lbl.exists() and lbl.stat().st_size > 0) else 0
                is_num = 1 if img_p.stem.isdigit() else 0
                is_copy = 1 if any(b in img_p.name.lower() for b in ["copy", "copie", "(1)", "(2)", "- copy", " 2."]) else 0
                return (has_ann * 1000) + (is_num * 100) - (is_copy * 50)

            group.sort(key=_dup_score, reverse=True)
            primary = group[0]
            primary_lbl = RAW_LABELS_DIR / f"{primary.stem}.txt"

            for dup in group[1:]:
                dup_lbl = RAW_LABELS_DIR / f"{dup.stem}.txt"
                if dup_lbl.exists() and dup_lbl.stat().st_size > 0:
                    if not primary_lbl.exists() or primary_lbl.stat().st_size == 0:
                        try:
                            primary_lbl.write_text(dup_lbl.read_text(encoding="utf-8"), encoding="utf-8")
                        except Exception:
                            pass
                try:
                    dup.unlink()
                    deduped_count += 1
                except Exception:
                    pass
                if dup_lbl.exists() and dup.stem.lower() != primary.stem.lower():
                    try:
                        dup_lbl.unlink()
                    except Exception:
                        pass
                if dup in all_imgs:
                    all_imgs.remove(dup)

    # 4. Résolution stricte des conflits de stem
    # Si deux photos ont le même stem (ex: 1.webp et 1.jpg), la seconde est renommée vers un numéro libre
    stem_map = defaultdict(list)
    for p in all_imgs:
        stem_map[p.stem.lower()].append(p)

    fixed_stems_count = 0
    highest_num = 0
    for p in all_imgs:
        if p.stem.isdigit():
            highest_num = max(highest_num, int(p.stem))

    for stem_lower, group in stem_map.items():
        if len(group) > 1:
            def _stem_keep_score(p: Path) -> int:
                lbl = RAW_LABELS_DIR / f"{p.stem}.txt"
                has_ann = 1 if (lbl.exists() and lbl.stat().st_size > 0) else 0
                return has_ann * 10 + (1 if p.stem.isdigit() else 0)

            group.sort(key=_stem_keep_score, reverse=True)
            keeper = group[0]

            for extra in group[1:]:
                highest_num += 1
                new_stem = str(highest_num)
                new_name = f"{new_stem}{extra.suffix.lower()}"
                new_dest = RAW_IMAGES_DIR / new_name

                extra.rename(new_dest)
                (RAW_LABELS_DIR / f"{new_stem}.txt").write_text("", encoding="utf-8")
                fixed_stems_count += 1

    # 5. Recharger la liste finale propre
    all_imgs = [
        p for p in RAW_IMAGES_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in valid_exts and not p.name.startswith((".", "__"))
    ]

    # 6. S'assurer que chaque image a son fichier label
    for p in all_imgs:
        lbl = RAW_LABELS_DIR / f"{p.stem}.txt"
        if not lbl.exists():
            lbl.write_text("", encoding="utf-8")

    # 7. Nettoyer les labels orphelins
    valid_stems = {p.stem for p in all_imgs}
    for lbl in RAW_LABELS_DIR.glob("*.txt"):
        if lbl.stem not in valid_stems and not lbl.stem.startswith("__"):
            try:
                lbl.unlink()
            except Exception:
                pass


    return {
        "total_images": len(all_imgs),
        "fixed_stems": fixed_stems_count,
        "deduped": deduped_count
    }


def auto_rename_sequential_images() -> List[Dict[str, str]]:
    """Désactivé : le renommage automatique a été remplacé par une renumérotation manuelle à la demande."""
    return []


def recompact_sequential_images() -> int:
    """
    Renumérote de manière compacte et continue (1, 2, ..., N) toutes les photos
    présentes dans raw_images.
    Garantit zéro trou dans la numérotation, zéro décalage d'encadrement,
    et synchronise rigoureusement raw_labels et les splits train/val.
    """
    import uuid

    # 1. Nettoyage et assainissement préalable
    sync_and_sanitize_raw_dataset()

    valid_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".avif", ".tif", ".tiff", ".jfif"}
    all_imgs = [
        p for p in RAW_IMAGES_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in valid_exts and not p.name.startswith((".", "__"))
    ]
    if not all_imgs:
        return 0

    # Tri naturel numérique strict : les chiffres 1..N d'abord, puis alphabétique
    all_imgs.sort(key=lambda p: (0 if p.stem.isdigit() else 1, int(p.stem) if p.stem.isdigit() else 0, p.name.lower()))

    # Étape 1 : Lecture ATOMIQUE en mémoire de toutes les annotations associées AVANT tout déplacement
    plan = []
    for i, img_path in enumerate(all_imgs, start=1):
        ext = img_path.suffix.lower()
        lbl_path = RAW_LABELS_DIR / f"{img_path.stem}.txt"
        content = lbl_path.read_text(encoding="utf-8") if lbl_path.exists() else ""
        plan.append({
            "img_path": img_path,
            "target_idx": i,
            "ext": ext,
            "label_content": content
        })

    run_token = uuid.uuid4().hex[:6]

    # Étape 2 : Déplacement vers des noms temporaires uniques pour éviter tout écrasement mutuel
    temp_plan = []
    for item in plan:
        tmp_img = RAW_IMAGES_DIR / f"__recompact_{run_token}_{item['target_idx']}__{item['ext']}"
        item["img_path"].rename(tmp_img)
        temp_plan.append((tmp_img, item["target_idx"], item["ext"], item["label_content"]))

    # Étape 3 : Nettoyage complet de raw_labels pour supprimer tout ancien fichier orphelin
    for f in RAW_LABELS_DIR.glob("*.txt"):
        try:
            f.unlink()
        except Exception:
            pass

    # Étape 4 : Déplacement définitif 1..N et écriture directe de l'annotation en mémoire
    for tmp_img, target_idx, ext, label_content in temp_plan:
        final_img = RAW_IMAGES_DIR / f"{target_idx}{ext}"
        final_lbl = RAW_LABELS_DIR / f"{target_idx}.txt"
        tmp_img.rename(final_img)
        final_lbl.write_text(label_content, encoding="utf-8")

    # Étape 5 : les étiquettes par nom de fichier suivent la photo (éclairage, origine, vérification…)
    migrate_filename_metadata({
        item["img_path"].name: f"{item['target_idx']}{item['ext']}"
        for item in plan
        if item["img_path"].name != f"{item['target_idx']}{item['ext']}"
    })

    _quality_cache.clear()

    # Purge des caches Ultralytics
    for cache_f in list(DATASET_DIR.rglob("*.cache")) + list(WORKSPACE_ROOT.glob("*.cache")):
        try:
            cache_f.unlink()
        except Exception:
            pass

    return len(plan)


# Rétrocompatibilité d'alias
ensure_unique_image_stems = auto_rename_sequential_images


@studio_router.get("/images")
def list_studio_images():
    """Renvoie instantanément la liste des photos du dataset avec leurs statistiques d'annotation (< 5ms)."""
    global _quality_cache, _label_counts_cache
    if not _quality_cache:
        _quality_cache = _load_quality_cache()
    if not _label_counts_cache:
        _label_counts_cache = _load_label_counts_cache()

    valid_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".avif", ".tif", ".tiff", ".jfif"}

    # 1. Lecture ultra-rapide des annotations en mémoire avec cache persistant sur disque (< 1ms)
    label_counts: Dict[str, int] = {}
    label_cache_dirty = False
    label_dirs = [RAW_LABELS_DIR]
    if ZENODO_LABELS_DIR.exists():
        label_dirs.append(ZENODO_LABELS_DIR)
    if HAIL_LABELS_DIR.exists():
        label_dirs.append(HAIL_LABELS_DIR)
    # Comptes du benchmark à part : un stem commun avec raw_labels ne doit pas écraser l'autre
    bench_label_counts: Dict[str, int] = {}
    if BENCH_LABELS_DIR.exists():
        with os.scandir(BENCH_LABELS_DIR) as it:
            for entry in it:
                if entry.name.startswith(".") or not entry.name.endswith(".txt"):
                    continue
                try:
                    with open(entry.path, "r", encoding="utf-8") as f:
                        bench_label_counts[entry.name[:-4]] = sum(1 for line in f if len(line.strip().split()) >= 5)
                except Exception:
                    bench_label_counts[entry.name[:-4]] = 0

    for l_dir in label_dirs:
        if l_dir.exists():
            with os.scandir(l_dir) as it:
                for entry in it:
                    if entry.name.startswith(".") or not entry.name.endswith(".txt"):
                        continue
                    stem = entry.name[:-4]
                    try:
                        st = entry.stat()
                        if st.st_size == 0:
                            label_counts[stem] = 0
                            if _label_counts_cache.get(stem) != (st.st_mtime, 0):
                                _label_counts_cache[stem] = (st.st_mtime, 0)
                                label_cache_dirty = True
                            continue
                        cached = _label_counts_cache.get(stem)
                        if cached and cached[0] == st.st_mtime:
                            label_counts[stem] = cached[1]
                        else:
                            with open(entry.path, "r", encoding="utf-8") as f:
                                cnt = sum(1 for line in f if len(line.strip().split()) >= 5)
                            _label_counts_cache[stem] = (st.st_mtime, cnt)
                            label_counts[stem] = cnt
                            label_cache_dirty = True
                    except Exception:
                        label_counts[stem] = 0

    if label_cache_dirty:
        _save_label_counts_cache(_label_counts_cache)

    # 2. Lecture ultra-rapide des fichiers images avec os.scandir (raw_images + zenodo + hail_damage si présents)
    img_entries = []
    if RAW_IMAGES_DIR.exists():
        with os.scandir(RAW_IMAGES_DIR) as it:
            for entry in it:
                if entry.name.startswith((".", "__")):
                    continue
                ext = os.path.splitext(entry.name)[1].lower()
                if ext in valid_exts and entry.is_file():
                    img_entries.append((entry, "raw"))

    if ZENODO_IMAGES_DIR.exists():
        with os.scandir(ZENODO_IMAGES_DIR) as it:
            for entry in it:
                if entry.name.startswith((".", "__")):
                    continue
                ext = os.path.splitext(entry.name)[1].lower()
                if ext in valid_exts and entry.is_file():
                    img_entries.append((entry, "zenodo"))

    if HAIL_IMAGES_DIR.exists():
        with os.scandir(HAIL_IMAGES_DIR) as it:
            for entry in it:
                if entry.name.startswith((".", "__")):
                    continue
                ext = os.path.splitext(entry.name)[1].lower()
                if ext in valid_exts and entry.is_file():
                    img_entries.append((entry, "hail"))

    if BENCH_IMAGES_DIR.exists():
        with os.scandir(BENCH_IMAGES_DIR) as it:
            for entry in it:
                if entry.name.startswith((".", "__")):
                    continue
                ext = os.path.splitext(entry.name)[1].lower()
                if ext in valid_exts and entry.is_file():
                    img_entries.append((entry, "bench"))

    def _sort_key(item):
        e, origin = item
        stem = os.path.splitext(e.name)[0]
        priority = {"raw": 0, "zenodo": 1, "hail": 2}.get(origin, 3)
        return (priority, 0 if stem.isdigit() else 1, int(stem) if stem.isdigit() else 0, e.name.lower())

    img_entries.sort(key=_sort_key)

    lighting_meta = load_lighting_metadata()
    source_meta = load_source_metadata()
    video_frames_meta = load_video_frames_metadata()
    review_meta = load_review_metadata()
    images = []
    uncached_items = []
    for entry, origin in img_entries:
        try:
            st = entry.stat()
            mtime = st.st_mtime
            btime = getattr(st, "st_birthtime", mtime)
            # Si st_birthtime est antérieure à l'an 2000 (ex: extraction zip sans timestamp), fallback sur mtime
            added_timestamp = btime if (btime and btime > 946684800) else mtime
        except Exception:
            mtime = 0.0
            added_timestamp = 0.0

        dt = datetime.fromtimestamp(added_timestamp if added_timestamp > 0 else (mtime if mtime > 0 else 0))
        date_day = dt.strftime("%Y-%m-%d")
        date_display = dt.strftime("%d/%m/%Y %H:%M")

        stem = os.path.splitext(entry.name)[0]
        box_count = bench_label_counts.get(stem, 0) if origin == "bench" else label_counts.get(stem, 0)

        v_info = video_frames_meta.get(entry.name)
        v_clean = v_info.get("clean_v") if v_info else None
        v_ts = v_info.get("timestamp_sec") if v_info else None
        if not v_clean and entry.name.startswith("vid_"):
            m = re.match(r"^vid_(.+)_(\d+)s(\d+)_[a-f0-9]+", stem)
            if m:
                v_clean = m.group(1)
                if v_ts is None:
                    v_ts = round(float(m.group(2)) + float(m.group(3)) / 10.0, 2)

        cached = _quality_cache.get(entry.name)
        if cached and cached[0] == mtime:
            q_info = cached[1]
        else:
            q_info = {
                "is_bad": False,
                "quality_score": 100,
                "status": "good",
                "defects": []
            }
            if origin == "zenodo":
                lbl_file = ZENODO_LABELS_DIR / f"{stem}.txt"
            elif origin == "hail":
                lbl_file = HAIL_LABELS_DIR / f"{stem}.txt"
            elif origin == "bench":
                lbl_file = BENCH_LABELS_DIR / f"{stem}.txt"
            else:
                lbl_file = RAW_LABELS_DIR / f"{stem}.txt"
            uncached_items.append((Path(entry.path), lbl_file, mtime))

        images.append({
            "filename": entry.name,
            "url": f"/api/v1/studio/raw-images/{entry.name}?v={int(mtime)}",
            "thumbnail_url": f"/api/v1/studio/thumbnail/{entry.name}?v={int(mtime)}",
            "has_labels": box_count > 0,
            "box_count": box_count,
            "counts": {"bosses": box_count},
            "lighting": lighting_meta.get(entry.name, "Non précisé"),
            "review": review_status_of(entry.name, review_meta),
            "is_benchmark": origin == "bench",
            "source": BENCH_SOURCE if origin == "bench" else "Zenodo" if origin == "zenodo" else ("Grêle (Hail)" if origin == "hail" else get_image_source(entry.name, source_meta)),
            "video_clean": v_clean,
            "video_timestamp_sec": v_ts,
            "added_timestamp": round(added_timestamp, 2),
            "date_day": date_day,
            "date_display": date_display,
            "is_bad_quality": q_info.get("is_bad", False),
            "quality_score": q_info.get("quality_score", 100),
            "quality_status": q_info.get("status", "good"),
            "quality_defects": [d["label"] if isinstance(d, dict) else str(d) for d in q_info.get("defects", [])]
        })

    # Si de nouvelles photos n'ont pas encore leur profil qualité en cache, calculer en arrière-plan sans bloquer
    if uncached_items:
        _start_bg_quality_assessment(uncached_items[:60])

    all_filenames = [e.name for e, _ in img_entries]
    lighting_counts = compute_lighting_counts(lighting_meta, all_filenames)
    folder_stats = compute_folder_tree_stats(all_filenames, source_meta, lighting_meta)

    total_boxes = sum(img["box_count"] for img in images)
    annotated_photos = sum(1 for img in images if img["box_count"] > 0)
    empty_photos = len(images) - annotated_photos

    stats_summary = {
        "total_images": len(images),
        "total_boxes": total_boxes,
        "annotated_images": annotated_photos,
        "empty_images": empty_photos,
        "mean_annotated": round(total_boxes / max(1, annotated_photos), 2),
        "mean_total": round(total_boxes / max(1, len(images)), 2)
    }

    return {
        "images": images,
        "total": len(images),
        "lighting_counts": lighting_counts,
        "folder_stats": folder_stats,
        "stats_summary": stats_summary,
        # Progression de revue = dataset d'entraînement uniquement (le benchmark est suivi à part)
        "review_counts": compute_review_counts(review_meta, [img["filename"] for img in images if not img.get("is_benchmark")]),
        "benchmark": benchmark_folder_summary(images),
    }


@studio_router.get("/thumbnail/{filename}")
def get_image_thumbnail(filename: str):
    """Génère et sert une miniature ultra-légère (~1.5 KB) avec mise en cache navigateur pérenne."""
    stem = Path(filename).stem
    orig_path = find_image_path(filename)
    if not orig_path:
        raise HTTPException(status_code=404, detail="Image introuvable.")

    try:
        st = orig_path.stat()
        thumb_name = f"{stem}_{int(st.st_mtime)}.webp"
        thumb_file = THUMBNAILS_DIR / thumb_name
        if thumb_file.exists():
            return FileResponse(
                path=str(thumb_file),
                media_type="image/webp",
                headers={"Cache-Control": "public, max-age=86400, stale-while-revalidate=3600, immutable"}
            )

        from PIL import Image, ImageOps
        with Image.open(orig_path) as im:
            im = ImageOps.exif_transpose(im)
            im.thumbnail((120, 120))
            if im.mode not in ("RGB", "L", "RGBA"):
                im = im.convert("RGB")
            thumb_file.parent.mkdir(parents=True, exist_ok=True)
            im.save(str(thumb_file), "WEBP", quality=75)

        return FileResponse(
            path=str(thumb_file),
            media_type="image/webp",
            headers={"Cache-Control": "public, max-age=86400, stale-while-revalidate=3600, immutable"}
        )
    except Exception:
        # Fallback immédiat vers l'image brute en cas d'impossibilité
        return get_raw_image(filename)


@studio_router.get("/raw-images/{filename}")
def get_raw_image(filename: str):
    """Sert une photo brute pour l'annotateur ou l'audit de doublons avec cache navigateur optimisé."""
    file_path = find_image_path(filename)
    if not file_path:
        raise HTTPException(status_code=404, detail="Image introuvable.")
    ext = file_path.suffix.lower()
    media_types = {
        ".png": "image/png",
        ".webp": "image/webp",
        ".avif": "image/avif",
        ".bmp": "image/bmp",
        ".tif": "image/tiff",
        ".tiff": "image/tiff",
        ".jfif": "image/jpeg",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg"
    }
    media_type = media_types.get(ext, "image/jpeg")
    return FileResponse(
        path=str(file_path),
        media_type=media_type,
        headers={"Cache-Control": "public, max-age=86400, stale-while-revalidate=3600"}
    )


@studio_router.post("/upload")
async def upload_dataset_images(files: List[UploadFile] = File(...)):
    """Upload en masse de nouvelles photos ou d'archives ZIP dans le dataset."""
    import io
    import re
    import zipfile
    saved = []
    valid_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".avif", ".tif", ".tiff", ".jfif"}
    existing_stems = {p.stem.lower() for p in RAW_IMAGES_DIR.iterdir() if p.is_file()}

    for file in files:
        if not file.filename:
            continue
        content = await file.read()
        p_file = Path(file.filename)
        ext = p_file.suffix.lower()

        # 1. Extraction d'une archive ZIP
        if ext == ".zip" or (file.content_type and "zip" in file.content_type.lower()):
            try:
                with zipfile.ZipFile(io.BytesIO(content)) as z:
                    for zip_info in z.infolist():
                        if zip_info.is_dir():
                            continue
                        zip_entry_name = zip_info.filename
                        # Ignorer les dossiers cachés et fichiers système macOS (__MACOSX, .DS_Store, etc.)
                        if "__MACOSX" in zip_entry_name or zip_entry_name.startswith(".") or "/." in zip_entry_name:
                            continue

                        sub_ext = Path(zip_entry_name).suffix.lower()
                        if sub_ext not in valid_exts:
                            continue

                        raw_stem = Path(zip_entry_name).stem
                        clean_stem = re.sub(r'[^a-zA-Z0-9_\-\.]', '_', raw_stem).strip('_')
                        if not clean_stem:
                            clean_stem = "zip_photo"

                        target_stem = clean_stem
                        counter = 1
                        while target_stem.lower() in existing_stems:
                            target_stem = f"{clean_stem}_{counter}"
                            counter += 1
                        existing_stems.add(target_stem.lower())

                        target_name = f"{target_stem}{sub_ext}"
                        dest_path = RAW_IMAGES_DIR / target_name
                        with open(dest_path, "wb") as f_out:
                            f_out.write(z.read(zip_info))

                        lbl_path = RAW_LABELS_DIR / f"{target_stem}.txt"
                        if not lbl_path.exists():
                            lbl_path.write_text("", encoding="utf-8")

                        saved.append(target_name)
                print(f"📦 [Upload Dataset] Archive ZIP '{file.filename}' extraite : {len(saved)} image(s) ajoutée(s).")
            except Exception as e:
                print(f"[Upload Dataset] Erreur décompression ZIP '{file.filename}': {e}")
                raise HTTPException(status_code=400, detail=f"Erreur lors de la décompression du fichier ZIP : {str(e)}")

        # 2. Fichier image direct
        else:
            if ext not in valid_exts:
                ext = ".jpg"

            raw_stem = p_file.stem
            clean_stem = re.sub(r'[^a-zA-Z0-9_\-\.]', '_', raw_stem).strip('_')
            if not clean_stem:
                clean_stem = "photo"

            target_stem = clean_stem
            counter = 1
            while target_stem.lower() in existing_stems:
                target_stem = f"{clean_stem}_{counter}"
                counter += 1
            existing_stems.add(target_stem.lower())

            target_name = f"{target_stem}{ext}"
            dest_path = RAW_IMAGES_DIR / target_name
            with open(dest_path, "wb") as f:
                f.write(content)

            lbl_path = RAW_LABELS_DIR / f"{target_stem}.txt"
            if not lbl_path.exists():
                lbl_path.write_text("", encoding="utf-8")

            saved.append(target_name)
            print(f"📸 [Upload Dataset] Nouveau fichier importé : {target_name}")

    return {
        "status": "success",
        "message": f"{len(saved)} image(s) importée(s) avec succès.",
        "files": saved,
        "count": len(saved)
    }


@studio_router.delete("/images/{filename}")
def delete_studio_image(filename: str):
    """Supprime instantanément une photo du dataset et tous ses fichiers associés."""
    stem = Path(filename).stem
    deleted_items = []

    # 0. Oublier son statut de vérification (un futur fichier du même nom repartira « à vérifier »)
    review_meta = load_review_metadata()
    if review_meta.pop(filename, None) is not None:
        save_review_metadata(review_meta)

    # 1. Suppression dans zenodo, hail_damage ou raw_images (< 1ms)
    remaining_same_stem: list = []   # défini pour toutes les origines (sinon erreur 500 hors raw_images)
    is_bench = filename in get_bench_filenames()
    is_zenodo = filename in get_zenodo_filenames()
    is_hail = filename in get_hail_filenames()
    if is_bench:
        for path, label in ((BENCH_IMAGES_DIR / filename, f"jeux_de_test/dataset_benchmark/images/val/{filename}"),
                            (BENCH_LABELS_DIR / f"{stem}.txt", f"jeux_de_test/dataset_benchmark/labels/val/{stem}.txt")):
            try:
                if path.exists():
                    path.unlink()
                    deleted_items.append(label)
            except Exception as e:
                print(f"[Delete Benchmark] {e}")
    elif is_zenodo:
        zenodo_img = ZENODO_IMAGES_DIR / filename
        try:
            zenodo_img.unlink()
            get_zenodo_filenames().discard(filename)
            deleted_items.append(f"zenodo/images/{filename}")
        except Exception as e:
            print(f"[Delete Zenodo Img] {e}")

        zenodo_lbl = find_label_path(filename)
        if zenodo_lbl and zenodo_lbl.exists():
            try:
                zenodo_lbl.unlink()
                get_zenodo_label_stems().discard(zenodo_lbl.stem)
                deleted_items.append(f"zenodo/labels/{zenodo_lbl.name}")
            except Exception as e:
                print(f"[Delete Zenodo Lbl] {e}")
    elif is_hail:
        hail_img = HAIL_IMAGES_DIR / filename
        try:
            hail_img.unlink()
            get_hail_filenames().discard(filename)
            deleted_items.append(f"hail_damage/images/{filename}")
        except Exception as e:
            print(f"[Delete Hail Img] {e}")

        hail_lbl = find_label_path(filename)
        if hail_lbl and hail_lbl.exists():
            try:
                hail_lbl.unlink()
                get_hail_label_stems().discard(hail_lbl.stem)
                deleted_items.append(f"hail_damage/labels/{hail_lbl.name}")
            except Exception as e:
                print(f"[Delete Hail Lbl] {e}")
    else:
        img_path = RAW_IMAGES_DIR / filename
        if img_path.exists():
            try:
                img_path.unlink()
                deleted_items.append(f"raw_images/{filename}")
            except Exception as e:
                print(f"[Delete Image] Erreur unlink img : {e}")

        # Supprime le label seulement si aucun autre fichier image ne partage ce stem
        remaining_same_stem = [p for p in RAW_IMAGES_DIR.iterdir() if p.is_file() and p.stem.lower() == stem.lower() and p.name != filename]
        if not remaining_same_stem:
            label_path = RAW_LABELS_DIR / f"{stem}.txt"
            if label_path.exists():
                try:
                    label_path.unlink()
                    deleted_items.append(f"raw_labels/{stem}.txt")
                except Exception as e:
                    print(f"[Delete Image] Erreur unlink label : {e}")

    # 2. Suppression dans les splits train/val si existants
    for split in ["train", "val"]:
        split_img = DATASET_DIR / "images" / split / filename
        split_lbl = DATASET_DIR / "labels" / split / f"{stem}.txt"
        if split_img.exists():
            try:
                split_img.unlink()
                deleted_items.append(f"images/{split}/{filename}")
            except Exception:
                pass

        if not remaining_same_stem and split_lbl.exists():
            try:
                split_lbl.unlink()
                deleted_items.append(f"labels/{split}/{stem}.txt")
            except Exception:
                pass


    # 3. Purge mémoire cache
    _quality_cache.pop(filename, None)
    _label_counts_cache.pop(stem, None)
    _img_dimensions_cache.pop(filename, None)
    try:
        if ANNOTATIONS_CACHE_FILE.exists():
            ann_c = json.loads(ANNOTATIONS_CACHE_FILE.read_text(encoding="utf-8"))
            if stem in ann_c:
                del ann_c[stem]
                ANNOTATIONS_CACHE_FILE.write_text(json.dumps(ann_c), encoding="utf-8")
    except Exception:
        pass
    for tc in THUMBNAILS_DIR.glob(f"{stem}_*.webp"):
        try:
            tc.unlink()
        except Exception:
            pass

    try:
        v_meta = load_video_frames_metadata()
        if filename in v_meta:
            del v_meta[filename]
            save_video_frames_metadata(v_meta)
    except Exception:
        pass

    return {
        "status": "success",
        "message": f"Photo {filename} supprimée en quelques millisecondes.",
        "filename": filename,
        "deleted_items": deleted_items
    }


@studio_router.get("/labels/{filename}")
def get_labels(filename: str):
    """
    Récupère instantanément les annotations pour une photo (< 1ms).
    Assure la rétrocompatibilité totale : convertit automatiquement les anciens polygones
    en boîtes englobantes et fournit les coordonnées pour affichage rectangle immédiat.
    """
    global _img_dimensions_cache
    stem = Path(filename).stem
    label_path = find_label_path(filename)
    if not label_path:
        label_path = RAW_LABELS_DIR / f"{stem}.txt"
    boxes = []
    polygons = []

    # Fast path : si aucun label ou fichier vide de 0 octet, retourner immédiatement
    if not label_path.exists():
        return {"filename": filename, "boxes": [], "polygons": [], "width": 1000, "height": 1000}
    try:
        if label_path.stat().st_size == 0:
            return {"filename": filename, "boxes": [], "polygons": [], "width": 1000, "height": 1000}
    except Exception:
        return {"filename": filename, "boxes": [], "polygons": [], "width": 1000, "height": 1000}

    # Récupérer les dimensions réelles de l'image (avec cache rapide en mémoire)
    img_path = find_image_path(filename)
    if not img_path:
        img_path = RAW_IMAGES_DIR / filename
    w_px, h_px = 1000, 1000
    if img_path.exists():
        cached_dims = _img_dimensions_cache.get(filename)
        if cached_dims:
            w_px, h_px = cached_dims
        else:
            try:
                from PIL import Image, ImageOps
                with Image.open(img_path) as im:
                    im = ImageOps.exif_transpose(im)
                    w_px, h_px = im.size
                    _img_dimensions_cache[filename] = (w_px, h_px)
            except Exception:
                try:
                    import cv2
                    im = cv2.imread(str(img_path))
                    if im is not None:
                        h_px, w_px = im.shape[:2]
                        _img_dimensions_cache[filename] = (w_px, h_px)
                except Exception:
                    pass

    try:
        with open(label_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if not parts:
                    continue

                cls_id = int(parts[0])
                if len(parts) == 5:
                    # Bounding Box standard YOLO (class_id xc yc w h)
                    try:
                        xc = float(parts[1])
                        yc = float(parts[2])
                        w = float(parts[3])
                        h = float(parts[4])

                        hw = w / 2.0
                        hh = h / 2.0
                        x1 = max(0.0, xc - hw)
                        y1 = max(0.0, yc - hh)
                        x2 = min(1.0, xc + hw)
                        y2 = min(1.0, yc + hh)

                        boxes.append({
                            "class_id": cls_id,
                            "x1": round(x1, 6),
                            "y1": round(y1, 6),
                            "x2": round(x2, 6),
                            "y2": round(y2, 6)
                        })

                        rect_norm = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
                        rect_pts = [[round(p[0] * w_px, 2), round(p[1] * h_px, 2)] for p in rect_norm]
                        polygons.append({
                            "class_id": cls_id,
                            "points": rect_pts,
                            "normalized": rect_norm
                        })
                    except Exception:
                        pass

                elif len(parts) >= 6:
                    # Rétrocompatibilité : OBB ou polygone -> boîte englobante standard
                    try:
                        coords = [float(p) for p in parts[1:]]
                        xs = [coords[k] for k in range(0, len(coords), 2)]
                        ys = [coords[k] for k in range(1, len(coords), 2)]
                        x1 = max(0.0, min(xs))
                        x2 = min(1.0, max(xs))
                        y1 = max(0.0, min(ys))
                        y2 = min(1.0, max(ys))

                        boxes.append({
                            "class_id": cls_id,
                            "x1": round(x1, 6),
                            "y1": round(y1, 6),
                            "x2": round(x2, 6),
                            "y2": round(y2, 6)
                        })

                        rect_norm = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
                        rect_pts = [[round(p[0] * w_px, 2), round(p[1] * h_px, 2)] for p in rect_norm]
                        polygons.append({
                            "class_id": cls_id,
                            "points": rect_pts,
                            "normalized": rect_norm
                        })
                    except Exception:
                        pass
    except Exception:
        pass

    return {
        "filename": filename,
        "boxes": boxes,
        "polygons": polygons,
        "width": w_px,
        "height": h_px
    }


@studio_router.post("/labels/{filename}")
def save_labels(filename: str, payload: SaveLabelsRequest):
    """
    Sauvegarde systématiquement les annotations au format standard YOLO Détection (Bounding Boxes) :
    class_id xc yc w h (normalisé [0..1]).
    """
    global _label_counts_cache
    if "." in filename:
        real_stem, _ = os.path.splitext(filename)
    else:
        real_stem = filename
    stem = real_stem

    if filename in get_bench_filenames():
        label_path = BENCH_LABELS_DIR / f"{real_stem}.txt"
    elif real_stem in get_zenodo_label_stems() or filename in get_zenodo_filenames():
        label_path = ZENODO_LABELS_DIR / f"{real_stem}.txt"
    elif real_stem in get_hail_label_stems() or filename in get_hail_filenames():
        label_path = HAIL_LABELS_DIR / f"{real_stem}.txt"
        get_hail_label_stems().add(real_stem)
    else:
        label_path = RAW_LABELS_DIR / f"{real_stem}.txt"

    lines = []
    # 1. Boîtes ou polygones
    if payload.polygons and len(payload.polygons) > 0:
        for poly in payload.polygons:
            if not poly.normalized or len(poly.normalized) < 2:
                continue
            xs = [p[0] for p in poly.normalized]
            ys = [p[1] for p in poly.normalized]
            min_x = max(0.0, min(xs))
            max_x = min(1.0, max(xs))
            min_y = max(0.0, min(ys))
            max_y = min(1.0, max(ys))
            w = max_x - min_x
            h = max_y - min_y
            if w > 0.002 and h > 0.002:
                xc = (min_x + max_x) / 2.0
                yc = (min_y + max_y) / 2.0
                lines.append(f"0 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")

    # 2. Boîtes axis-aligned de fallback (si pas de polygone)
    elif payload.boxes and len(payload.boxes) > 0:
        for b in payload.boxes:
            min_x = max(0.0, min(b.x1, b.x2))
            max_x = min(1.0, max(b.x1, b.x2))
            min_y = max(0.0, min(b.y1, b.y2))
            max_y = min(1.0, max(b.y1, b.y2))
            w = max_x - min_x
            h = max_y - min_y
            if w > 0.002 and h > 0.002:
                xc = (min_x + max_x) / 2.0
                yc = (min_y + max_y) / 2.0
                lines.append(f"0 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")

    with open(label_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + ("\n" if lines else ""))

    try:
        st = label_path.stat()
        _label_counts_cache[stem] = (st.st_mtime, len(lines))
        # Synchronisation immédiate du cache des annotations pour Google Colab
        if ANNOTATIONS_CACHE_FILE.exists():
            ann_c = json.loads(ANNOTATIONS_CACHE_FILE.read_text(encoding="utf-8"))
        else:
            ann_c = {}
        ann_c[stem] = lines
        ANNOTATIONS_CACHE_FILE.write_text(json.dumps(ann_c), encoding="utf-8")
    except Exception:
        pass

    try:
        v_meta = load_video_frames_metadata()
        if filename in v_meta:
            v_meta[filename]["boxes_count"] = len(lines)
            save_video_frames_metadata(v_meta)
    except Exception:
        pass

    return {"status": "saved", "count": len(lines)}


@studio_router.post("/autodetect/{filename}")
def autodetect_dents(filename: str, conf: float = 0.20, iou: float = 0.45):
    """
    Détecte automatiquement les bosses sur une image du dataset avec le modèle DentContext (new_train.pt).
    Retourne les boîtes englobantes prêtes pour l'annotation ultra-rapide dans le Studio.
    """
    img_path = find_image_path(filename)
    if not img_path:
        raise HTTPException(status_code=404, detail=f"Image {filename} introuvable")

    conf_clamped = max(0.01, min(0.95, float(conf)))
    iou_clamped = max(0.10, min(0.90, float(iou)))
    detector = get_studio_detector()
    detections, img_bgr, detection_engine = detector.predict(img_path, conf=conf_clamped, iou=iou_clamped, imgsz=1024)

    h_px, w_px = img_bgr.shape[:2]

    boxes = []
    polygons = []
    for det in detections:
        b = det.box
        bn = det.box_normalized
        nx1 = round(bn.x1, 6)
        ny1 = round(bn.y1, 6)
        nx2 = round(bn.x2, 6)
        ny2 = round(bn.y2, 6)

        boxes.append({
            "class_id": 0,
            "confidence": round(det.confidence, 2),
            "x1": nx1,
            "y1": ny1,
            "x2": nx2,
            "y2": ny2
        })

        p1 = [round(b.x1, 2), round(b.y1, 2)]
        p2 = [round(b.x2, 2), round(b.y1, 2)]
        p3 = [round(b.x2, 2), round(b.y2, 2)]
        p4 = [round(b.x1, 2), round(b.y2, 2)]

        np1 = [nx1, ny1]
        np2 = [nx2, ny1]
        np3 = [nx2, ny2]
        np4 = [nx1, ny2]

        polygons.append({
            "class_id": 0,
            "origin": "dentcontext_ai",
            "confidence": round(det.confidence, 2),
            "points": [p1, p2, p3, p4],
            "normalized": [np1, np2, np3, np4]
        })

    model_name = Path(detector.model_path).name if detector.model_path else "new_train.pt"
    return {
        "filename": filename,
        "total_detected": len(detections),
        "confidence_used": conf_clamped,
        "model": model_name,
        "engine": detection_engine,
        "width": w_px,
        "height": h_px,
        "boxes": boxes,
        "polygons": polygons
    }


@studio_router.get("/lighting")
def get_lighting_data():
    """Renvoie la table complète des étiquettes d'éclairage et les compteurs globaux."""
    meta = load_lighting_metadata()
    valid_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".avif", ".tif", ".tiff"}
    filenames = get_all_dataset_filenames(valid_exts)
    counts = compute_lighting_counts(meta, filenames)
    return {
        "metadata": meta,
        "counts": counts
    }


@studio_router.post("/lighting/{filename}")
def set_image_lighting(filename: str, payload: SetLightingRequest):
    """Enregistre l'étiquette d'éclairage pour une photo ('Jour', 'Lampe PDR', 'Non précisé')."""
    val = payload.lighting.strip()
    if val not in ("Jour", "Lampe PDR", "Non précisé"):
        raise HTTPException(
            status_code=400,
            detail="Valeur d'éclairage non reconnue. Valeurs autorisées : 'Jour', 'Lampe PDR', 'Non précisé'."
        )
    meta = load_lighting_metadata()
    meta[filename] = val
    save_lighting_metadata(meta)

    valid_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".avif", ".tif", ".tiff"}
    filenames = get_all_dataset_filenames(valid_exts)
    counts = compute_lighting_counts(meta, filenames)
    source_meta = load_source_metadata()
    folder_stats = compute_folder_tree_stats(filenames, source_meta, meta)
    return {
        "status": "ok",
        "filename": filename,
        "lighting": val,
        "counts": counts,
        "folder_stats": folder_stats
    }


class SetReviewRequest(BaseModel):
    status: str


class BatchReviewRequest(BaseModel):
    status: str
    filenames: Optional[List[str]] = None
    only_annotated_todo: bool = False


@studio_router.get("/review")
def get_review_data():
    """Statut de vérification de chaque photo + compteurs (à vérifier / vérifiées / écartées)."""
    meta = load_review_metadata()
    valid_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".avif", ".tif", ".tiff"}
    filenames = get_all_dataset_filenames(valid_exts)
    return {"counts": compute_review_counts(meta, filenames)}


@studio_router.post("/review/{filename}")
def set_image_review(filename: str, payload: SetReviewRequest):
    """Marque une photo : 'done' (vérifiée — sans bosse = photo saine), 'skip' (écartée de l'entraînement) ou 'todo'."""
    status = payload.status.strip()
    if status not in REVIEW_STATUSES:
        raise HTTPException(status_code=400, detail="Statut inconnu. Valeurs autorisées : 'todo', 'done', 'skip'.")
    if not find_image_path(filename):
        raise HTTPException(status_code=404, detail=f"Photo introuvable : {filename}")
    meta = load_review_metadata()
    if status == "todo":
        meta.pop(filename, None)
    else:
        meta[filename] = {"status": status, "at": datetime.now().isoformat(timespec="seconds")}
    save_review_metadata(meta)
    valid_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".avif", ".tif", ".tiff"}
    return {"status": "ok", "filename": filename, "review": status,
            "counts": compute_review_counts(meta, get_all_dataset_filenames(valid_exts))}


@studio_router.post("/review-batch")
def set_review_batch(payload: BatchReviewRequest):
    """Statut groupé. only_annotated_todo=True : marque « vérifiées » toutes les photos déjà annotées (≥ 1 bosse)
    encore « à vérifier » — pratique pour démarrer le suivi sur un dataset existant."""
    status = payload.status.strip()
    if status not in REVIEW_STATUSES:
        raise HTTPException(status_code=400, detail="Statut inconnu.")
    meta = load_review_metadata()
    valid_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".avif", ".tif", ".tiff"}
    all_names = get_all_dataset_filenames(valid_exts)
    if payload.only_annotated_todo:
        targets = []
        for fn in all_names:
            if review_status_of(fn, meta) != "todo":
                continue
            lbl = find_label_path(fn)
            try:
                if lbl and lbl.exists() and any(l.strip() for l in lbl.read_text(encoding="utf-8").splitlines()):
                    targets.append(fn)
            except Exception:
                pass
    else:
        known = set(all_names)
        targets = [fn for fn in (payload.filenames or []) if fn in known]
    now = datetime.now().isoformat(timespec="seconds")
    for fn in targets:
        if status == "todo":
            meta.pop(fn, None)
        else:
            meta[fn] = {"status": status, "at": now}
    save_review_metadata(meta)
    return {"status": "ok", "updated": len(targets), "filenames": targets,
            "counts": compute_review_counts(meta, all_names)}


@studio_router.post("/source/{filename}")
def set_image_source(filename: str, payload: SetSourceRequest):
    """Définit l'origine d'une photo ('Mes photos' ou 'Internet')."""
    val = payload.source.strip()
    if val not in ("Mes photos", "Internet"):
        raise HTTPException(
            status_code=400,
            detail="Origine non reconnue. Valeurs autorisées : 'Mes photos', 'Internet'."
        )
    source_meta = load_source_metadata()
    source_meta[filename] = val
    save_source_metadata(source_meta)

    valid_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".avif", ".tif", ".tiff"}
    filenames = get_all_dataset_filenames(valid_exts)
    lighting_meta = load_lighting_metadata()
    folder_stats = compute_folder_tree_stats(filenames, source_meta, lighting_meta)
    return {
        "status": "ok",
        "filename": filename,
        "source": val,
        "folder_stats": folder_stats
    }


@studio_router.post("/source-batch")
def batch_set_image_source(payload: BatchSetSourceRequest):
    """Définit en lot l'origine d'une liste de photos ('Mes photos' ou 'Internet')."""
    val = payload.source.strip()
    if val not in ("Mes photos", "Internet"):
        raise HTTPException(
            status_code=400,
            detail="Origine non reconnue. Valeurs autorisées : 'Mes photos', 'Internet'."
        )
    source_meta = load_source_metadata()
    for fn in payload.filenames:
        source_meta[fn] = val
    save_source_metadata(source_meta)

    valid_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".avif", ".tif", ".tiff"}
    filenames = get_all_dataset_filenames(valid_exts)
    lighting_meta = load_lighting_metadata()
    folder_stats = compute_folder_tree_stats(filenames, source_meta, lighting_meta)
    return {
        "status": "ok",
        "count": len(payload.filenames),
        "source": val,
        "folder_stats": folder_stats
    }



training_cancel_event = threading.Event()


def _run_training_worker(epochs: int, imgsz: int, batch: int, patience: int = 50):
    """Worker d'entraînement exécuté en arrière-plan."""
    global training_state, training_cancel_event
    try:
        training_state["status"] = "training"
        training_state["total_epochs"] = epochs
        training_state["progress"] = 0
        training_state["logs"].append(f"[Entraînement] Préparation du dataset (Boîtes englobantes YOLO)...")

        sys.path.insert(0, str(SCRIPTS_DIR))
        import train_yolo

        stats = train_yolo.prepare_dataset_splits(val_ratio=0.2)
        training_state["logs"].append(
            f"[Dataset] {stats['total_images']} images ({stats['annotated_images']} annotées) : "
            f"{stats.get('total_bosses', 0)} boîte(s) englobante(s) au total"
        )

        training_state["logs"].append(f"[YOLO26s Detect] Démarrage du fine-tuning Détection ({epochs} époques, imgsz={imgsz}px, batch={batch}, patience={patience})...")

        def on_epoch_update(epoch, total_epochs, box_loss, cls_loss, dfl_loss, precision, recall, map50_box):
            training_state["current_epoch"] = epoch
            training_state["progress"] = min(100, int((epoch / total_epochs) * 100))
            training_state["metrics"] = {
                "box_loss": round(box_loss, 4),
                "cls_loss": round(cls_loss, 4),
                "dfl_loss": round(dfl_loss, 4),
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "map50_box": round(map50_box, 4)
            }
            log_line = f"Époque {epoch}/{total_epochs} — box_loss: {box_loss:.4f} | cls_loss: {cls_loss:.4f} | dfl_loss: {dfl_loss:.4f} | mAP50(B): {map50_box:.4f} | Rappel(B): {recall:.4f}"
            training_state["logs"].append(log_line)

        summary = train_yolo.train_yolo(
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            patience=patience,
            cancel_check=lambda: training_cancel_event.is_set(),
            epoch_callback=on_epoch_update
        )

        if training_cancel_event.is_set():
            training_state["status"] = "cancelled"
            training_state["logs"].append("[Annulé] L'entraînement a été interrompu par l'utilisateur.")
        else:
            training_state["status"] = "completed"
            training_state["progress"] = 100
            training_state["summary"] = summary
            training_state["logs"].append("[Succès] Fine-Tuning Détection terminé ! Modèle yolo26s_dents.pt mis à jour.")
            try:
                from .main import detector
                detector._load_model()
                training_state["logs"].append("[API] Poids rechargés en mémoire vive avec succès.")
            except Exception:
                pass


    except Exception as e:
        if training_cancel_event.is_set():
            training_state["status"] = "cancelled"
            training_state["logs"].append("[Annulé] L'entraînement a été interrompu par l'utilisateur.")
        else:
            training_state["status"] = "error"
            training_state["error_message"] = str(e)
            training_state["logs"].append(f"[Erreur] {str(e)}")


@studio_router.post("/train")
def start_finetuning(
    epochs: int = Form(default=50),
    imgsz: int = Form(default=640),
    batch: int = Form(default=8),
    patience: int = Form(default=15)
):
    """Déclenche le fine-tuning YOLO26s Détection par Bounding Boxes en tâche d'arrière-plan."""
    global training_state, training_cancel_event
    if training_state["status"] == "training":
        return JSONResponse(
            status_code=400,
            content={"error": "Un entraînement est déjà en cours."}
        )

    training_cancel_event.clear()

    # Nettoyage complet des dossiers de run précédents pour éviter les verrous de fichiers macOS
    for r_dir in [
        WORKSPACE_ROOT / "runs" / "detect" / "dentcontext_yolo26s",
        WORKSPACE_ROOT / "runs" / "segment" / "dentcontext_yolo26s"
    ]:
        if r_dir.exists():
            try:
                shutil.rmtree(r_dir, ignore_errors=True)
            except Exception:
                pass


    training_state = {
        "status": "training",
        "progress": 0,
        "current_epoch": 0,
        "total_epochs": epochs,
        "summary": None,
        "metrics": {
            "box_loss": 0.0,
            "cls_loss": 0.0,
            "dfl_loss": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "map50_box": 0.0
        },
        "logs": [f"[Démarrage] Lancement du fine-tuning Détection Bounding Box ({epochs} époques, résolution fixe {imgsz}px, batch={batch}, patience={patience})..."],
        "error_message": None
    }

    thread = threading.Thread(
        target=_run_training_worker,
        args=(epochs, imgsz, batch, patience),
        daemon=True
    )
    thread.start()

    return {"status": "started", "epochs": epochs, "imgsz": imgsz, "batch": batch, "patience": patience}


@studio_router.post("/train-stop")
def stop_finetuning():
    """Arrête immédiatement l'entraînement en cours."""
    global training_state, training_cancel_event
    if training_state.get("status") == "training":
        training_cancel_event.set()
        training_state["status"] = "cancelled"
        training_state["logs"].append("[Arrêt] Demande d'interruption reçue. Arrêt en cours...")
        return {"status": "cancelled", "message": "Entraînement interrompu par l'utilisateur."}
    return {"status": "idle", "message": "Aucun entraînement en cours."}


def _extract_summary_from_results():
    candidates = [
        WORKSPACE_ROOT / "runs" / "detect" / "dentcontext_yolo26s" / "results.csv",
        WORKSPACE_ROOT / "runs" / "segment" / "dentcontext_yolo26s" / "results.csv"
    ]
    results_csv = None
    for c in candidates:
        if c.exists():
            results_csv = c
            break

    if not results_csv:
        return None

    try:
        with open(results_csv, "r", encoding="utf-8") as f:
            lines = [l.strip() for l in f if l.strip()]
        if len(lines) <= 1:
            return None
        header = [h.strip() for h in lines[0].split(",")]
        map_idx = header.index("metrics/mAP50(B)") if "metrics/mAP50(B)" in header else 6
        
        # Sélection de l'époque correspondant à best.pt (meilleur mAP50)
        best_line = None
        best_map = -1.0
        for l in lines[1:]:
            parts = [v.strip() for v in l.split(",")]
            if len(parts) > map_idx:
                try:
                    v = float(parts[map_idx])
                    if v > best_map:
                        best_map = v
                        best_line = parts
                except Exception:
                    pass

        target_line = best_line if best_line else [v.strip() for v in lines[-1].split(",")]

        def get_val(name: str, fallback_idx: int) -> float:
            if name in header:
                idx = header.index(name)
                if idx < len(target_line):
                    try:
                        return float(target_line[idx])
                    except Exception:
                        pass
            if fallback_idx < len(target_line):
                try:
                    return float(target_line[fallback_idx])
                except Exception:
                    pass
            return 0.0

        box_loss = round(get_val("train/box_loss", 1), 4)
        cls_loss = round(get_val("train/cls_loss", 2), 4)
        dfl_loss = round(get_val("train/dfl_loss", 3), 4)
        prec = round(get_val("metrics/precision(B)", 4), 3)
        rec = round(get_val("metrics/recall(B)", 5), 3)
        mAP50 = round(get_val("metrics/mAP50(B)", 6), 3)

        if mAP50 >= 0.50 and prec >= 0.50:
            status_title = "Modèle Concluant ✓"
            verdict = "Le modèle de détection a parfaitement assimilé vos bosses. Les boîtes englobantes encadrent chaque impact avec haute précision."
            advice = "Votre modèle est prêt. Vous pouvez tester directement sur vos photos de véhicules."
        else:
            status_title = "Sous-apprentissage / Données insuffisantes"
            verdict = f"Les métriques actuelles (mAP50: {mAP50*100:.1f}%, Précision: {prec*100:.1f}%) restent en dessous du seuil de validation de 50%."
            advice = "Poursuivez l'apprentissage sur 80 à 100 époques avec batch=8 ou ajoutez 5 à 10 photos annotées dans le Studio."

        return {
            "success": True,
            "status_title": status_title,
            "verdict": verdict,
            "advice": advice,
            "mAP50": mAP50,
            "mAP50_box": mAP50,
            "precision": prec,
            "recall": rec,
            "box_loss": box_loss,
            "cls_loss": cls_loss,
            "dfl_loss": dfl_loss
        }
    except Exception:
        return None


@studio_router.get("/train-status")
def get_training_status():
    """Interroge la progression et les métriques de l'entraînement."""
    global training_state
    if training_state.get("status") in ["idle", "cancelled", "completed"]:
        if not training_state.get("summary"):
            s = _extract_summary_from_results()
            if s:
                training_state["summary"] = s

    return training_state


@studio_router.get("/preview-weights")
def preview_weights_status():
    """Vérifie l'existence et la fraîcheur des poids entraînés."""
    new_train_new = WORKSPACE_ROOT / "backend" / "models" / "NEW.pt"
    new_train_root = WORKSPACE_ROOT / "new_train.pt"
    new_train_model = WORKSPACE_ROOT / "backend" / "models" / "new_train.pt"
    model_p = WORKSPACE_ROOT / "backend" / "models" / "yolo26s_dents.pt"
    box_p = WORKSPACE_ROOT / "backend" / "models" / "yolo26s_dents_box.pt"
    candidates = [new_train_new, new_train_model, new_train_root, box_p, model_p]
    active_p = next((p for p in candidates if p.exists()), None)
    if active_p and active_p.exists():
        stat = active_p.stat()
        return {
            "exists": True,
            "path": str(active_p.name),
            "size_mb": round(stat.st_size / (1024 * 1024), 2),
            "mtime": stat.st_mtime
        }
    return {"exists": False}


class CleanDuplicatesRequest(BaseModel):
    action: str = "backup"  # "backup" ou "delete"
    similarity: float = 0.90
    target: str = "raw"     # "raw" (défaut), "train", "all"


class CleanSingleDuplicateRequest(BaseModel):
    filename: str
    primary_filename: Optional[str] = None
    action: str = "backup"  # "backup" ou "delete"
    target: str = "raw"


@studio_router.get("/duplicates")
def get_duplicates_status(target: str = "all", similarity: float = 0.90, force: bool = False):
    """
    Analyse ultra-rapide des doublons (< 50ms sur cache) :
    - 'all' (défaut) : analyse exhaustive sur TOUT le dataset (raw_images + zenodo + hail_damage)
    - 'raw' : analyse dataset/raw_images (source principale où l'utilisateur importe et annote)
    - 'zenodo' : analyse dataset/zenodo/images (dataset Roboflow/Zenodo)
    - 'train' : analyse dataset/images/train
    - force : force le recalcul complet sans utiliser le cache
    """
    sys.path.insert(0, str(SCRIPTS_DIR))
    import detect_duplicates

    # Assainissement préventif léger
    sync_and_sanitize_raw_dataset()

    raw_dir = DATASET_DIR / "raw_images"
    raw_labels = DATASET_DIR / "raw_labels"
    train_dir = DATASET_DIR / "images" / "train"
    val_dir = DATASET_DIR / "images" / "val"
    zenodo_dir = ZENODO_IMAGES_DIR
    zenodo_labels = ZENODO_LABELS_DIR
    valid_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".avif", ".tif", ".tiff"}

    if target == "zenodo":
        res = detect_duplicates.scan_directory_duplicates(zenodo_dir, labels_dir=zenodo_labels, similarity_threshold=similarity, force_recompute=force)
        leaks = []
    elif target == "train":
        res = detect_duplicates.scan_directory_duplicates(train_dir, similarity_threshold=similarity, force_recompute=force)
        leaks = detect_duplicates.scan_cross_split_leakage(train_dir, val_dir, similarity_threshold=similarity, force_recompute=force) if (train_dir.exists() and val_dir.exists()) else []
    elif target == "raw":
        res = detect_duplicates.scan_directory_duplicates(raw_dir, labels_dir=raw_labels, similarity_threshold=similarity, force_recompute=force)
        leaks = detect_duplicates.scan_cross_split_leakage(train_dir, val_dir, similarity_threshold=similarity, force_recompute=force) if (train_dir.exists() and val_dir.exists()) else []
    else:  # "all"
        all_imgs = []
        if raw_dir.exists():
            all_imgs.extend([p for p in raw_dir.iterdir() if p.is_file() and p.suffix.lower() in valid_exts and not p.name.startswith((".", "__"))])
        if zenodo_dir.exists():
            all_imgs.extend([p for p in zenodo_dir.iterdir() if p.is_file() and p.suffix.lower() in valid_exts and not p.name.startswith((".", "__"))])
        if HAIL_IMAGES_DIR.exists():
            all_imgs.extend([p for p in HAIL_IMAGES_DIR.iterdir() if p.is_file() and p.suffix.lower() in valid_exts and not p.name.startswith((".", "__"))])
        res = detect_duplicates.scan_images_duplicates(all_imgs, similarity_threshold=similarity, force_recompute=force, directory_label="Tout le Dataset (raw + zenodo + grêle)")
        leaks = detect_duplicates.scan_cross_split_leakage(train_dir, val_dir, similarity_threshold=similarity, force_recompute=force) if (train_dir.exists() and val_dir.exists()) else []

    total_dups = res.get("total_duplicates_found", 0)
    has_dups = (total_dups > 0) or (len(leaks) > 0)

    return {
        "status": "success",
        "target": target,
        "target_directory": str(res.get("directory", "")),
        "has_duplicates": has_dups,
        "total_images": res.get("total_images", 0),
        "total_duplicates": total_dups,
        "duplicate_groups": res.get("duplicate_groups", []),
        "leaks_count": len(leaks),
        "leaks": leaks,
        "elapsed_ms": res.get("elapsed_ms", 0.0)
    }


@studio_router.post("/duplicates/clean-one")
def clean_single_duplicate_endpoint(payload: CleanSingleDuplicateRequest):
    """
    Nettoie ou sauvegarde un doublon individuel ciblé avec synchronisation immédiate du cache.
    """
    sys.path.insert(0, str(SCRIPTS_DIR))
    import detect_duplicates

    # Résolution dynamique et robuste de l'image (raw_images, zenodo, hail_damage, train)
    dup_path = find_image_path(payload.filename)
    if not dup_path or not dup_path.exists():
        raw_dir = DATASET_DIR / "raw_images"
        train_dir = DATASET_DIR / "images" / "train"
        target_dir = raw_dir if payload.target in ("raw", "all", "zenodo") else train_dir
        dup_path = target_dir / payload.filename

    primary_path = find_image_path(payload.primary_filename) if payload.primary_filename else None

    res = detect_duplicates.clean_single_duplicate(
        dup_path=dup_path,
        primary_path=primary_path,
        action=payload.action
    )

    if res.get("status") == "error":
        raise HTTPException(status_code=404, detail=res.get("message", "Fichier introuvable."))

    # Mettre à jour les caches mémoire Zenodo si l'image était dans Zenodo
    if payload.filename in get_zenodo_filenames():
        get_zenodo_filenames().discard(payload.filename)
        get_zenodo_label_stems().discard(Path(payload.filename).stem)

    valid_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".avif", ".tif", ".tiff"}
    remaining_imgs = [p for p in RAW_IMAGES_DIR.glob("*") if p.is_file() and p.suffix.lower() in valid_exts]
    total_remaining = len(remaining_imgs) + len(get_zenodo_filenames())

    if payload.target in ("raw", "all", "train"):
        try:
            sys.path.insert(0, str(SCRIPTS_DIR))
            import train_yolo
            train_yolo.prepare_dataset_splits(val_ratio=0.20)
        except Exception as e:
            print("[Clean Single Duplicate] Erreur split:", e)

    return {
        "status": "success",
        "action": payload.action,
        "cleaned_image": res.get("cleaned_image"),
        "cleaned_label": res.get("cleaned_label"),
        "total_remaining": total_remaining,
        "backup_dir": res.get("backup_dir")
    }


@studio_router.post("/duplicates/clean")
def clean_duplicates_endpoint(payload: CleanDuplicatesRequest):
    """
    Nettoie automatiquement les doublons détectés dans le périmètre cible.
    """
    sys.path.insert(0, str(SCRIPTS_DIR))
    import detect_duplicates

    sync_and_sanitize_raw_dataset()

    raw_dir = DATASET_DIR / "raw_images"
    raw_labels = DATASET_DIR / "raw_labels"
    train_dir = DATASET_DIR / "images" / "train"
    zenodo_dir = ZENODO_IMAGES_DIR
    zenodo_labels = ZENODO_LABELS_DIR
    valid_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".avif", ".tif", ".tiff"}

    if payload.target == "zenodo":
        res = detect_duplicates.scan_directory_duplicates(zenodo_dir, labels_dir=zenodo_labels, similarity_threshold=payload.similarity)
    elif payload.target == "train":
        res = detect_duplicates.scan_directory_duplicates(train_dir, similarity_threshold=payload.similarity)
    elif payload.target == "all":
        all_imgs = []
        if raw_dir.exists():
            all_imgs.extend([p for p in raw_dir.iterdir() if p.is_file() and p.suffix.lower() in valid_exts and not p.name.startswith((".", "__"))])
        if zenodo_dir.exists():
            all_imgs.extend([p for p in zenodo_dir.iterdir() if p.is_file() and p.suffix.lower() in valid_exts and not p.name.startswith((".", "__"))])
        if HAIL_IMAGES_DIR.exists():
            all_imgs.extend([p for p in HAIL_IMAGES_DIR.iterdir() if p.is_file() and p.suffix.lower() in valid_exts and not p.name.startswith((".", "__"))])
        res = detect_duplicates.scan_images_duplicates(all_imgs, similarity_threshold=payload.similarity, directory_label="Tout le Dataset (raw + zenodo + grêle)")
    else:  # "raw"
        res = detect_duplicates.scan_directory_duplicates(raw_dir, labels_dir=raw_labels, similarity_threshold=payload.similarity)

    if res.get("total_duplicates_found", 0) == 0:
        return {"status": "ok", "message": f"Aucun doublon à nettoyer dans {payload.target}.", "cleaned_count": 0}

    clean_report = detect_duplicates.clean_duplicates(
        res,
        action=payload.action,
        verbose=False
    )

    # Réinitialisation des caches mémoire Zenodo
    global _zenodo_filenames_cache, _zenodo_labels_cache
    _zenodo_filenames_cache = None
    _zenodo_labels_cache = None

    remaining_imgs = [p for p in RAW_IMAGES_DIR.glob("*") if p.is_file() and p.suffix.lower() in valid_exts]
    total_remaining = len(remaining_imgs) + len(get_zenodo_filenames())
    if payload.target in ("raw", "all", "train"):
        try:
            sys.path.insert(0, str(SCRIPTS_DIR))
            import train_yolo
            train_yolo.prepare_dataset_splits(val_ratio=0.20)
        except Exception as e:
            print("[Clean Duplicates] Erreur split:", e)

    return {
        "status": "success",
        "target": payload.target,
        "action": payload.action,
        "cleaned_count": len(clean_report.get("cleaned_images", [])),
        "cleaned_images": clean_report.get("cleaned_images", []),
        "cleaned_labels": clean_report.get("cleaned_labels", []),
        "total_remaining": total_remaining,
        "backup_dir": clean_report.get("backup_dir")
    }


@studio_router.post("/renumber")
def renumber_dataset_images():
    """
    Renumérote à la demande toutes les photos de dataset/raw_images de 1 à N
    et synchronise rigoureusement les fichiers labels et les splits train/val.
    """
    total = recompact_sequential_images()
    try:
        sys.path.insert(0, str(SCRIPTS_DIR))
        import train_yolo
        train_yolo.prepare_dataset_splits(val_ratio=0.20)
    except Exception as e:
        print("[Manual Renumber] Erreur split:", e)

    return {
        "status": "success",
        "total_renumbered": total,
        "message": f"{total} images renumérotées de 1 à {total} avec succès."
    }


@studio_router.get("/export-colab/progress")
async def export_colab_progress_stream(
    sources: Optional[str] = Query(None),
    excluded: Optional[str] = Query(None)
):
    """
    Stream SSE diffusant en direct l'avancement de la création du package Colab.
    Permet à l'interface d'afficher la jauge de progression en temps réel.
    Gère la concurrence pour éviter de lancer plusieurs archivages simultanés.
    Supporte le filtrage dynamique des sources et des fichiers exclus.
    """
    global _colab_export_running, _colab_export_last_event
    import queue
    sys.path.insert(0, str(SCRIPTS_DIR))
    import export_for_colab

    # Préparation des filtres
    inc_sources = [s.strip() for s in sources.split(",") if s.strip()] if sources else None
    excl_files = [f.strip() for f in excluded.split(",") if f.strip()] if excluded else None

    evt_queue = queue.Queue()
    with _colab_export_lock:
        _colab_export_subscribers.append(evt_queue)
        if _colab_export_last_event is not None and _colab_export_running:
            evt_queue.put(_colab_export_last_event)

        start_new = not _colab_export_running
        if start_new:
            _colab_export_running = True

    def broadcast_event(evt: Optional[Dict[str, Any]]):
        global _colab_export_last_event
        if evt is not None:
            _colab_export_last_event = evt
        with _colab_export_lock:
            for sub in list(_colab_export_subscribers):
                try:
                    sub.put(evt)
                except Exception:
                    pass

    def progress_callback(stage: str, pct: float, msg: str, extra: Dict[str, Any]):
        broadcast_event({
            "stage": stage,
            "pct": pct,
            "msg": msg,
            "extra": extra
        })

    def run_packaging(selected_sources, excluded_list):
        global _colab_export_running
        try:
            zip_path = export_for_colab.create_colab_package(
                on_progress=progress_callback,
                include_sources=selected_sources,
                excluded_filenames=excluded_list
            )
            size_mb = round(zip_path.stat().st_size / (1024 * 1024), 2)
            drive_dir = export_for_colab.get_google_drive_dataset_dir()
            drive_zip = (drive_dir / "dataset_colab.zip") if drive_dir else None
            drive_synced = bool(drive_zip and drive_zip.exists())

            msg = (
                f"Archive prête ({size_mb} Mo) ! Enregistrée dans Mon Drive/YOLO_Dataset/dataset_colab.zip"
                if drive_synced else
                f"Archive prête ({size_mb} Mo) ! Prête pour le téléchargement."
            )
            broadcast_event({
                "stage": "complete",
                "pct": 100.0,
                "msg": msg,
                "extra": {
                    "download_url": "/api/v1/studio/export-colab/download",
                    "filename": "dataset_colab.zip",
                    "size_mb": size_mb,
                    "drive_synced": drive_synced,
                    "drive_path": str(drive_zip) if drive_zip else None,
                    "drive_rel_path": "Mon Drive/YOLO_Dataset/dataset_colab.zip"
                }
            })
        except Exception as e:
            broadcast_event({
                "stage": "error",
                "pct": 0,
                "msg": f"Erreur lors de la préparation : {str(e)}",
                "extra": {}
            })
        finally:
            with _colab_export_lock:
                _colab_export_running = False
            broadcast_event(None)

    if start_new:
        threading.Thread(target=run_packaging, args=(inc_sources, excl_files), daemon=True).start()

    async def event_generator():
        try:
            while True:
                try:
                    item = evt_queue.get_nowait()
                except queue.Empty:
                    await asyncio.sleep(0.03)
                    continue

                if item is None:
                    break
                yield f"data: {json.dumps(item)}\n\n"
        finally:
            with _colab_export_lock:
                if evt_queue in _colab_export_subscribers:
                    _colab_export_subscribers.remove(evt_queue)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )


@studio_router.get("/export-colab/download")
def export_colab_download():
    """Téléchargement direct de dataset_colab.zip."""
    zip_path = WORKSPACE_ROOT / "dataset" / "export_colab" / "dataset_colab.zip"
    if not zip_path.exists():
        sys.path.insert(0, str(SCRIPTS_DIR))
        import export_for_colab
        zip_path = export_for_colab.create_colab_package()
    if not zip_path.exists():
        raise HTTPException(status_code=404, detail="Archive Colab introuvable.")
    return FileResponse(
        path=str(zip_path),
        filename="dataset_colab.zip",
        media_type="application/zip"
    )


@studio_router.get("/export-colab")
def export_colab_endpoint():
    """Génère et télécharge l'archive dataset_colab.zip pour entraînement sur Google Colab."""
    return export_colab_download()


@studio_router.post("/export-colab/reveal")
def export_colab_reveal_finder():
    """Ouvre le Finder macOS avec dataset_colab.zip sélectionné (priorité Google Drive si présent)."""
    sys.path.insert(0, str(SCRIPTS_DIR))
    import export_for_colab
    drive_dir = export_for_colab.get_google_drive_dataset_dir()
    drive_zip = (drive_dir / "dataset_colab.zip") if drive_dir else None
    target_path = drive_zip if (drive_zip and drive_zip.exists()) else (WORKSPACE_ROOT / "dataset" / "export_colab" / "dataset_colab.zip")
    if not target_path.exists():
        raise HTTPException(status_code=404, detail="Archive Colab introuvable.")
    try:
        import subprocess
        subprocess.run(["open", "-R", str(target_path)], check=True)
        return {"status": "success", "path": str(target_path), "is_drive": (target_path == drive_zip)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur Finder : {str(e)}")


@studio_router.post("/export-colab/reveal-drive")
def export_colab_reveal_drive():
    """Ouvre le Finder macOS directement dans le dossier Google Drive YOLO_Dataset."""
    sys.path.insert(0, str(SCRIPTS_DIR))
    import export_for_colab
    drive_dir = export_for_colab.get_google_drive_dataset_dir()
    if not drive_dir or not drive_dir.exists():
        raise HTTPException(status_code=404, detail="Dossier Google Drive YOLO_Dataset introuvable.")
    try:
        import subprocess
        drive_zip = drive_dir / "dataset_colab.zip"
        if drive_zip.exists():
            subprocess.run(["open", "-R", str(drive_zip)], check=True)
        else:
            subprocess.run(["open", str(drive_dir)], check=True)
        return {"status": "success", "path": str(drive_dir)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur Finder : {str(e)}")


@studio_router.get("/colab/config")
def get_colab_config():
    """Retourne la configuration actuelle d'exportation Google Colab avec statistiques détaillées par source."""
    sys.path.insert(0, str(SCRIPTS_DIR))
    import export_for_colab

    cfg = export_for_colab.load_colab_export_config()
    sources_cfg = cfg.get("sources", {"mes_photos": True, "internet": True, "zenodo": True, "hail": True})
    excluded_filenames = cfg.get("excluded_filenames", [])

    # Calcul des comptes par source
    source_meta = load_source_metadata()
    valid_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".avif", ".tif", ".tiff", ".jfif"}

    counts = {
        "mes_photos": {"photos": 0, "boxes": 0},
        "videos": {"photos": 0, "boxes": 0},
        "internet": {"photos": 0, "boxes": 0},
        "zenodo": {"photos": 0, "boxes": 0},
        "hail": {"photos": 0, "boxes": 0}
    }

    global _label_counts_cache
    if not _label_counts_cache:
        _label_counts_cache = _load_label_counts_cache()

    if RAW_IMAGES_DIR.exists():
        for p in RAW_IMAGES_DIR.glob("*"):
            if p.is_file() and p.suffix.lower() in valid_exts and not p.name.startswith((".", "__")):
                src = get_image_source(p.name, source_meta)
                if src == "Vidéos":
                    key = "videos"
                elif src == "Mes photos":
                    key = "mes_photos"
                else:
                    key = "internet"
                stem = p.stem
                cnt = _label_counts_cache.get(stem, (0, 0))[1]
                counts[key]["photos"] += 1
                counts[key]["boxes"] += cnt

    if ZENODO_IMAGES_DIR.exists():
        for p in ZENODO_IMAGES_DIR.glob("*"):
            if p.is_file() and p.suffix.lower() in valid_exts and not p.name.startswith((".", "__")):
                stem = p.stem
                cnt = _label_counts_cache.get(stem, (0, 0))[1]
                counts["zenodo"]["photos"] += 1
                counts["zenodo"]["boxes"] += cnt

    if HAIL_IMAGES_DIR.exists():
        for p in HAIL_IMAGES_DIR.glob("*"):
            if p.is_file() and p.suffix.lower() in valid_exts and not p.name.startswith((".", "__")):
                stem = p.stem
                cnt = _label_counts_cache.get(stem, (0, 0))[1]
                counts["hail"]["photos"] += 1
                counts["hail"]["boxes"] += cnt

    source_details = {
        "mes_photos": {
            "key": "mes_photos",
            "name": "Mes photos",
            "description": "Photos prises par vous (téléphone, atelier)",
            "icon": "📱",
            "included": bool(sources_cfg.get("mes_photos", True)),
            "photos": counts["mes_photos"]["photos"],
            "boxes": counts["mes_photos"]["boxes"]
        },
        "videos": {
            "key": "videos",
            "name": "Extraits Vidéos",
            "description": "Frames & bosses extraites de vidéos de débosselage",
            "icon": "🎥",
            "included": bool(sources_cfg.get("videos", True)),
            "photos": counts["videos"]["photos"],
            "boxes": counts["videos"]["boxes"]
        },
        "internet": {
            "key": "internet",
            "name": "Internet / Web",
            "description": "Photos collectées et scrapées sur le web",
            "icon": "🌐",
            "included": bool(sources_cfg.get("internet", True)),
            "photos": counts["internet"]["photos"],
            "boxes": counts["internet"]["boxes"]
        },
        "zenodo": {
            "key": "zenodo",
            "name": "Zenodo (Dataset)",
            "description": "Dataset benchmark externe de référence",
            "icon": "📦",
            "included": bool(sources_cfg.get("zenodo", True)),
            "photos": counts["zenodo"]["photos"],
            "boxes": counts["zenodo"]["boxes"]
        },
        "hail": {
            "key": "hail",
            "name": "Grêle (Hail)",
            "description": "Dégâts de grêle automobile spécialisés",
            "icon": "⛈️",
            "included": bool(sources_cfg.get("hail", True)),
            "photos": counts["hail"]["photos"],
            "boxes": counts["hail"]["boxes"]
        }
    }

    total_photos = sum(d["photos"] for d in source_details.values())
    total_boxes = sum(d["boxes"] for d in source_details.values())

    selected_photos = sum(d["photos"] for d in source_details.values() if d["included"])
    if excluded_filenames:
        selected_photos = max(0, selected_photos - len(excluded_filenames))
    selected_boxes = sum(d["boxes"] for d in source_details.values() if d["included"])

    estimated_mb = round(max(1.0, selected_photos * 0.11 + 14.0), 1) if selected_photos > 0 else 0.0

    drive_dir = export_for_colab.get_google_drive_dataset_dir()
    google_drive_info = {
        "available": bool(drive_dir and drive_dir.exists()),
        "path": str(drive_dir) if drive_dir else None,
        "rel_path": "Mon Drive/YOLO_Dataset/dataset_colab.zip",
        "display_name": "Mon Drive / YOLO_Dataset"
    }

    return {
        "status": "success",
        "sources": source_details,
        "excluded_filenames": excluded_filenames,
        "total_dataset_photos": total_photos,
        "total_dataset_boxes": total_boxes,
        "selected_photos": selected_photos,
        "selected_boxes": selected_boxes,
        "estimated_zip_mb": estimated_mb,
        "google_drive": google_drive_info
    }


@studio_router.post("/colab/config")
def set_colab_config(req: ColabConfigRequest):
    """Met à jour et persiste la configuration d'export Colab."""
    sys.path.insert(0, str(SCRIPTS_DIR))
    import export_for_colab

    cfg = export_for_colab.load_colab_export_config()
    if req.sources is not None:
        cfg["sources"].update(req.sources)
    if req.excluded_filenames is not None:
        cfg["excluded_filenames"] = req.excluded_filenames

    export_for_colab.save_colab_export_config(cfg)
    return get_colab_config()


@studio_router.post("/colab/toggle-source")
def toggle_colab_source(req: ColabToggleRequest):
    """Bascule rapide de l'inclusion d'une source pour l'export Colab."""
    sys.path.insert(0, str(SCRIPTS_DIR))
    import export_for_colab

    cfg = export_for_colab.load_colab_export_config()
    src = req.source.strip().lower()
    if "zenodo" in src:
        key = "zenodo"
    elif "mes" in src or "perso" in src or "photo" in src:
        key = "mes_photos"
    elif "internet" in src or "web" in src:
        key = "internet"
    elif "hail" in src or "grele" in src or "grêle" in src:
        key = "hail"
    else:
        key = src

    current = cfg.get("sources", {}).get(key, True)
    new_val = not current if req.included is None else bool(req.included)
    cfg.setdefault("sources", {})[key] = new_val

    export_for_colab.save_colab_export_config(cfg)
    return {
        "status": "success",
        "key": key,
        "included": new_val,
        "config": get_colab_config()
    }


@studio_router.delete("/zenodo")
def delete_zenodo_dataset():
    """
    Supprime entièrement et en un seul clic le dossier dataset/zenodo/
    (toutes les images et labels Zenodo), sans toucher aux photos raw_images d'origine.
    """
    if not ZENODO_DIR.exists():
        return {"status": "ok", "message": "Le dossier Zenodo n'existe pas ou a déjà été supprimé."}

    import shutil
    try:
        shutil.rmtree(ZENODO_DIR)
        global _zenodo_filenames_cache, _zenodo_labels_cache
        _zenodo_filenames_cache = None
        _zenodo_labels_cache = None

        # Invalidation propre des caches
        if ANNOTATIONS_CACHE_FILE.exists():
            try:
                ANNOTATIONS_CACHE_FILE.unlink()
            except Exception:
                pass


        _label_counts_cache.clear()
        if LABEL_COUNTS_CACHE_FILE.exists():
            try:
                LABEL_COUNTS_CACHE_FILE.unlink()
            except Exception:
                pass


        return {
            "status": "success",
            "message": "Dossier dataset/zenodo/ supprimé avec succès. Vos photos originales restent intactes."
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur lors de la suppression de Zenodo : {e}")


@studio_router.delete("/hail")
def delete_hail_dataset():
    """
    Supprime entièrement et en un seul clic le dossier dataset/hail_damage/
    (toutes les images et labels de grêle), sans toucher aux autres dossiers.
    """
    if not HAIL_DIR.exists():
        return {"status": "ok", "message": "Le dossier Grêle n'existe pas ou a déjà été supprimé."}

    import shutil
    try:
        shutil.rmtree(HAIL_DIR)
        global _hail_filenames_cache, _hail_labels_cache
        _hail_filenames_cache = None
        _hail_labels_cache = None

        if ANNOTATIONS_CACHE_FILE.exists():
            try:
                ANNOTATIONS_CACHE_FILE.unlink()
            except Exception:
                pass


        _label_counts_cache.clear()
        if LABEL_COUNTS_CACHE_FILE.exists():
            try:
                LABEL_COUNTS_CACHE_FILE.unlink()
            except Exception:
                pass


        return {
            "status": "success",
            "message": "Dossier dataset/hail_damage/ supprimé avec succès. Vos autres photos restent intactes."
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur lors de la suppression de Grêle : {e}")


@studio_router.get("/dataset-stats")
def get_dataset_stats():
    """
    Statistiques analytiques et diagnostic de santé du dataset :
    - Totaux : bosses, photos annotées, photos de fond, moyennes, médiane, max
    - Distribution du nombre de bosses par photo
    - Typologie des surfaces de bosses (Micro, Petite, Moyenne, Grande)
    - Répartition croisée Éclairage & Source
    - Recommandations IA personnalisées pour l'entraînement YOLO
    """
    import statistics
    valid_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".avif", ".tif", ".tiff", ".jfif"}
    lighting_meta = load_lighting_metadata()
    source_meta = load_source_metadata()

    image_files = []
    if RAW_IMAGES_DIR.exists():
        for p in RAW_IMAGES_DIR.glob("*"):
            if p.is_file() and p.suffix.lower() in valid_exts and not p.name.startswith((".", "__")):
                image_files.append(p)

    if ZENODO_IMAGES_DIR.exists():
        for p in ZENODO_IMAGES_DIR.glob("*"):
            if p.is_file() and p.suffix.lower() in valid_exts and not p.name.startswith((".", "__")):
                image_files.append(p)

    if HAIL_IMAGES_DIR.exists():
        for p in HAIL_IMAGES_DIR.glob("*"):
            if p.is_file() and p.suffix.lower() in valid_exts and not p.name.startswith((".", "__")):
                image_files.append(p)

    global _label_counts_cache
    if not _label_counts_cache:
        _label_counts_cache = _load_label_counts_cache()

    total_images = len(image_files)
    counts_per_image = []
    all_areas = []

    lighting_stats = {
        "Jour": {"photos": 0, "boxes": 0},
        "Lampe PDR": {"photos": 0, "boxes": 0},
        "Non précisé": {"photos": 0, "boxes": 0}
    }
    source_stats = {
        "Mes photos": {"photos": 0, "boxes": 0},
        "Internet / Externe": {"photos": 0, "boxes": 0},
        "Zenodo": {"photos": 0, "boxes": 0},
        "Grêle (Hail)": {"photos": 0, "boxes": 0}
    }

    heavy_images = []
    zenodo_names = get_zenodo_filenames()
    hail_names = get_hail_filenames()

    for img_p in image_files:
        stem = os.path.splitext(img_p.name)[0]
        cached_info = _label_counts_cache.get(stem)
        cnt = cached_info[1] if cached_info else 0

        counts_per_image.append(cnt)

        # Éclairage
        light = lighting_meta.get(img_p.name, "Non précisé")
        if light not in lighting_stats:
            lighting_stats[light] = {"photos": 0, "boxes": 0}
        lighting_stats[light]["photos"] += 1
        lighting_stats[light]["boxes"] += cnt

        # Source
        if img_p.name in zenodo_names:
            src = "Zenodo"
        elif img_p.name in hail_names:
            src = "Grêle (Hail)"
        else:
            src = get_image_source(img_p.name, source_meta)
            if src == "Internet":
                src = "Internet / Externe"

        if src not in source_stats:
            source_stats[src] = {"photos": 0, "boxes": 0}
        source_stats[src]["photos"] += 1
        source_stats[src]["boxes"] += cnt

        if cnt > 10:
            heavy_images.append({"filename": img_p.name, "count": cnt})

    # Échantillonnage représentatif pour la typologie des tailles de bosses (< 0.05s)
    sample_imgs = [p for p in image_files if _label_counts_cache.get(os.path.splitext(p.name)[0], (0, 0))[1] > 0][:150]
    for img_p in sample_imgs:
        lbl_p = find_label_path(img_p.name)
        if lbl_p and lbl_p.exists():
            try:
                with open(lbl_p, "r", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            try:
                                w, h = float(parts[3]), float(parts[4])
                                all_areas.append(w * h)
                            except Exception:
                                pass
            except Exception:
                pass


        if cnt > 10:
            heavy_images.append({"filename": img_p.name, "count": cnt})

    total_boxes = sum(counts_per_image)
    annotated_photos = sum(1 for c in counts_per_image if c > 0)
    empty_photos = total_images - annotated_photos

    annotated_counts = [c for c in counts_per_image if c > 0]
    median_val = statistics.median(annotated_counts) if annotated_counts else 0
    max_val = max(counts_per_image) if counts_per_image else 0

    # Histogramme répartition par photo
    distribution_hist = {
        "0": empty_photos,
        "1": sum(1 for c in counts_per_image if c == 1),
        "2-3": sum(1 for c in counts_per_image if 2 <= c <= 3),
        "4-6": sum(1 for c in counts_per_image if 4 <= c <= 6),
        "7-10": sum(1 for c in counts_per_image if 7 <= c <= 10),
        ">10": sum(1 for c in counts_per_image if c > 10)
    }

    # Typologie tailles de bosses (surface normalisée w * h)
    sizes_hist = {
        "micro": sum(1 for a in all_areas if a < 0.005),
        "small": sum(1 for a in all_areas if 0.005 <= a < 0.02),
        "medium": sum(1 for a in all_areas if 0.02 <= a < 0.06),
        "large": sum(1 for a in all_areas if a >= 0.06)
    }

    total_area_boxes = len(all_areas) or 1
    sizes_pct = {k: round(v / total_area_boxes * 100, 1) for k, v in sizes_hist.items()}
    dist_pct = {k: round(v / max(1, total_images) * 100, 1) for k, v in distribution_hist.items()}

    # Bosses filtrées pour entraînement standard (<= 10 bosses) vs grêle (> 10)
    standard_boxes = sum(c for c in counts_per_image if c <= 10)
    standard_photos = sum(1 for c in counts_per_image if 0 < c <= 10)
    heavy_boxes = sum(c for c in counts_per_image if c > 10)
    heavy_photos = len(heavy_images)

    bg_ratio = round((empty_photos / max(1, total_images)) * 100, 1)

    recommendations = []
    if 10.0 <= bg_ratio <= 18.0:
        recommendations.append({
            "status": "success",
            "title": f"Ratio de fond sain optimal ({bg_ratio}%)",
            "desc": "Conforme aux recommandations d'entraînement Ultralytics (10-15%). Le modèle apprend à ne pas halluciner de faux positifs sur la carrosserie saine."
        })
    elif bg_ratio < 10.0:
        recommendations.append({
            "status": "warning",
            "title": f"Taux d'images saines un peu bas ({bg_ratio}%)",
            "desc": "Il est recommandé d'inclure environ 10-15% de photos sans bosse pour réduire les faux positifs."
        })
    else:
        recommendations.append({
            "status": "info",
            "title": f"Taux d'images saines élevé ({bg_ratio}%)",
            "desc": "Le modèle sera prudent et fera très peu de faux positifs."
        })

    micro_pct = sizes_pct.get("micro", 0)
    if micro_pct > 50:
        recommendations.append({
            "status": "info",
            "title": f"Forte proportion de micro-bosses ({micro_pct}%)",
            "desc": "Plus de la moitié des bosses occupent moins de 0.5% de l'image. Un entraînement à 1024px ou 1280px (configuré dans l'export Colab) est indispensable."
        })

    if heavy_photos > 0:
        recommendations.append({
            "status": "success",
            "title": f"Isolation grêle active ({heavy_photos} photos isolées)",
            "desc": f"{heavy_photos} photos comptent plus de 10 bosses ({heavy_boxes} bosses au total). L'exportateur Colab les isole automatiquement pour préserver l'efficacité du détecteur."
        })

    return {
        "overview": {
            "total_images": total_images,
            "total_boxes": total_boxes,
            "annotated_photos": annotated_photos,
            "empty_photos": empty_photos,
            "mean_annotated": round(total_boxes / max(1, annotated_photos), 2) if annotated_photos else 0,
            "mean_total": round(total_boxes / max(1, total_images), 2) if total_images else 0,
            "median_annotated": float(median_val),
            "max_boxes_on_one_photo": int(max_val),
            "standard_train_boxes": standard_boxes,
            "standard_train_photos": standard_photos,
            "heavy_hail_boxes": heavy_boxes,
            "heavy_hail_photos": heavy_photos,
            "background_ratio_pct": bg_ratio
        },
        "distribution": {
            "counts": distribution_hist,
            "percentages": dist_pct
        },
        "sizes": {
            "counts": sizes_hist,
            "percentages": sizes_pct
        },
        "lighting": lighting_stats,
        "sources": source_stats,
        "recommendations": recommendations,
        "top_heavy_images": sorted(heavy_images, key=lambda x: x["count"], reverse=True)[:5]
    }


BACKUP_QUALITY_DIR = DATASET_DIR / "rejected_quality_backup"


class QuarantineQualityRequest(BaseModel):
    filenames: Optional[List[str]] = None
    action: str = "backup"  # "backup" ou "delete"
    preset: str = "standard"


class RestoreQualityRequest(BaseModel):
    filenames: Optional[List[str]] = None


@studio_router.get("/quality")
def get_quality_status(preset: str = "standard", target: str = "all"):
    """
    Analyse approfondie de la qualité du dataset d'entraînement.
    Identifie les photos floues, sous-exposées, surexposées ou dégradées.
    Supporte target: 'all', 'raw', 'zenodo', 'hail', 'train'.
    """
    sys.path.insert(0, str(SCRIPTS_DIR))
    import image_quality

    res = image_quality.scan_dataset_quality(
        preset_name=preset,
        target=target
    )
    return res


@studio_router.post("/quality/quarantine")
def quarantine_quality_endpoint(payload: QuarantineQualityRequest):
    """
    Isole en quarantaine les photos de mauvaise qualité sélectionnées ou détectées.
    Déplace l'image et ses labels dans dataset/rejected_quality_backup/.
    """
    sys.path.insert(0, str(SCRIPTS_DIR))
    import image_quality

    global _quality_cache, _zenodo_filenames_cache, _hail_filenames_cache, _zenodo_labels_cache, _hail_labels_cache
    _quality_cache.clear()
    _zenodo_filenames_cache = None
    _hail_filenames_cache = None
    _zenodo_labels_cache = None
    _hail_labels_cache = None

    res = image_quality.quarantine_bad_images(
        filenames=payload.filenames,
        backup_dir=BACKUP_QUALITY_DIR,
        action=payload.action,
        preset_name=payload.preset
    )
    return res


@studio_router.get("/quality/quarantined")
def get_quarantined_status():
    """Liste les images actuellement isolées en quarantaine avec leurs motifs de rejet."""
    sys.path.insert(0, str(SCRIPTS_DIR))
    import image_quality

    return image_quality.list_quarantined_images(backup_dir=BACKUP_QUALITY_DIR)


@studio_router.post("/quality/restore")
def restore_quality_endpoint(payload: RestoreQualityRequest):
    """Restaure des images depuis la quarantaine vers leur dossier d'origine ou dataset/raw_images/."""
    sys.path.insert(0, str(SCRIPTS_DIR))
    import image_quality

    global _quality_cache, _zenodo_filenames_cache, _hail_filenames_cache, _zenodo_labels_cache, _hail_labels_cache
    _quality_cache.clear()
    _zenodo_filenames_cache = None
    _hail_filenames_cache = None
    _zenodo_labels_cache = None
    _hail_labels_cache = None

    return image_quality.restore_quarantined_images(
        filenames=payload.filenames,
        backup_dir=BACKUP_QUALITY_DIR
    )


@studio_router.get("/quality/quarantined-image/{filename}")
def get_quarantined_image(filename: str):
    """Sert une vignette d'image en quarantaine pour prévisualisation dans le modal."""
    img_path = BACKUP_QUALITY_DIR / "images" / filename
    if not img_path.exists():
        raise HTTPException(status_code=404, detail="Image en quarantaine introuvable.")
    media_type = "image/png" if filename.lower().endswith(".png") else "image/jpeg"
    return FileResponse(
        path=str(img_path),
        media_type=media_type,
        headers={"Cache-Control": "no-cache, no-store, must-revalidate", "Pragma": "no-cache", "Expires": "0"}
    )


# ----------------------------------------------------------------------
# MODULE D'EXTRACTION & D'ANNOTATION DE BOSSES SUR VIDÉOS (STUDIO AI)
# ----------------------------------------------------------------------

@studio_router.post("/video/detect")
async def detect_frame_dents(
    frame: UploadFile = File(...),
    conf: float = Form(default=0.18),
    iou: float = Form(default=0.45),
    model: Optional[str] = Form(default=None)
):
    """
    Détecte automatiquement les bosses sur une frame vidéo avec le modèle YOLO actif.
    Renvoie les coordonnées normalisées [0..1] prêtes pour l'annotation visuelle.
    """
    content = await frame.read()
    if not content:
        raise HTTPException(status_code=400, detail="Contenu de la frame vide.")

    nparr = np.frombuffer(content, np.uint8)
    img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise HTTPException(status_code=400, detail="Impossible de décoder la frame.")

    h, w = img_bgr.shape[:2]
    detector = get_studio_detector()
    detections, _, engine = detector.predict(img_bgr, conf=conf, iou=iou, imgsz=1024, model_name=(model or None))

    boxes = []
    for det in detections:
        bn = det.box_normalized
        boxes.append({
            "class_id": 0,
            "confidence": round(det.confidence, 2),
            "x1": round(bn.x1, 6),
            "y1": round(bn.y1, 6),
            "x2": round(bn.x2, 6),
            "y2": round(bn.y2, 6),
            "part_name": getattr(det, "part_name", None),
            "part_name_fr": getattr(det, "part_name_fr", None),
            "part_icon": getattr(det, "part_icon", None),
            "real_size_mm": getattr(det, "real_size_mm", None),
            "real_size_cm": getattr(det, "real_size_cm", None),
            "scale_calibrated": getattr(det, "scale_calibrated", False),
            "calibration_tag_id": getattr(det, "calibration_tag_id", None)
        })

    aruco_tags = getattr(detector, "last_aruco_tags", [])
    scale_mm = aruco_tags[0]["mm_per_pixel"] if aruco_tags else None

    return {
        "status": "success",
        "total": len(detections),
        "width": w,
        "height": h,
        "engine": engine,
        "aruco_calibrated": len(aruco_tags) > 0,
        "aruco_tags": aruco_tags,
        "scale_mm_per_pixel": scale_mm,
        "boxes": boxes
    }


@studio_router.post("/video/save-frame")
async def save_video_frame_to_dataset(
    frame: UploadFile = File(...),
    boxes: str = Form(default="[]"),
    lighting: str = Form(default="Lampe PDR"),
    video_name: Optional[str] = Form(default="video"),
    timestamp_sec: float = Form(default=0.0),
    target: str = Form(default="dataset")
):
    """
    Enregistre une frame vidéo extraite dans le dataset :
    - Image haute définition sauvegardée dans dataset/raw_images/vid_...jpg
    - Annotations YOLO sauvegardées dans dataset/raw_labels/vid_...txt
    - Source catégorisée automatiquement sous 'Vidéos'
    - Éclairage défini (ex: 'Lampe PDR')
    - Caches et vignettes synchronisés immédiatement.
    """
    content = await frame.read()
    if not content:
        raise HTTPException(status_code=400, detail="Contenu de la frame vide.")

    nparr = np.frombuffer(content, np.uint8)
    img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise HTTPException(status_code=400, detail="Image de frame invalide.")

    h, w = img_bgr.shape[:2]

    # Parsing des boîtes
    try:
        parsed_boxes = json.loads(boxes) if isinstance(boxes, str) else boxes
        if not isinstance(parsed_boxes, list):
            parsed_boxes = []
    except Exception:
        parsed_boxes = []

    # Génération du nom de fichier unique avec timestamp et préfixe vid_
    raw_vname = Path(video_name or "video").stem
    clean_v = re.sub(r'[^a-zA-Z0-9_\-]', '_', raw_vname).strip('_')
    if not clean_v:
        clean_v = "video"
    clean_v = clean_v[:24]

    ts_sec = max(0.0, float(timestamp_sec))
    ts_str = f"{int(ts_sec)}s{int((ts_sec % 1) * 10):01d}"
    uid = uuid.uuid4().hex[:6]

    target_stem = f"vid_{clean_v}_{ts_str}_{uid}"
    target_filename = f"{target_stem}.jpg"
    to_bench = (target or "").strip().lower() in ("benchmark", "bench")
    img_dir = BENCH_IMAGES_DIR if to_bench else RAW_IMAGES_DIR
    lbl_dir = BENCH_LABELS_DIR if to_bench else RAW_LABELS_DIR
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    dest_path = img_dir / target_filename

    # Sauvegarde de l'image haute qualité JPEG
    cv2.imwrite(str(dest_path), img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

    # Génération du fichier d'annotations YOLO (0 xc yc w h)
    label_lines = []
    for b in parsed_boxes:
        try:
            x1 = float(b.get("x1", 0))
            y1 = float(b.get("y1", 0))
            x2 = float(b.get("x2", 0))
            y2 = float(b.get("y2", 0))
            min_x = max(0.0, min(x1, x2))
            max_x = min(1.0, max(x1, x2))
            min_y = max(0.0, min(y1, y2))
            max_y = min(1.0, max(y1, y2))
            bw = max_x - min_x
            bh = max_y - min_y
            if bw > 0.002 and bh > 0.002:
                xc = (min_x + max_x) / 2.0
                yc = (min_y + max_y) / 2.0
                label_lines.append(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
        except Exception:
            pass

    dest_lbl = lbl_dir / f"{target_stem}.txt"
    dest_lbl.write_text("\n".join(label_lines) + ("\n" if label_lines else ""), encoding="utf-8")

    # Métadonnées Source = Vidéos
    if not to_bench:
        source_meta = load_source_metadata()
        source_meta[target_filename] = "Vidéos"
        save_source_metadata(source_meta)

    # Métadonnées Vidéo spécifique
    v_meta = load_video_frames_metadata()
    v_meta[target_filename] = {
        "video_name": video_name or "video",
        "clean_v": clean_v,
        "timestamp_sec": round(ts_sec, 2),
        "boxes_count": len(label_lines)
    }
    save_video_frames_metadata(v_meta)

    # Métadonnées Éclairage
    valid_light = lighting if lighting in ["Lampe PDR", "Jour", "Non précisé"] else "Lampe PDR"
    lighting_meta = load_lighting_metadata()
    lighting_meta[target_filename] = valid_light
    save_lighting_metadata(lighting_meta)

    # Mise à jour des caches
    global _label_counts_cache, _img_dimensions_cache
    _label_counts_cache[target_stem] = (time.time(), len(label_lines))
    _img_dimensions_cache[target_filename] = (w, h)

    # Vignette
    thumb_path = THUMBNAILS_DIR / target_filename
    tw = 240
    th = int(h * (240.0 / max(1, w)))
    thumb_img = cv2.resize(img_bgr, (tw, th), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(thumb_path), thumb_img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])

    print(f"🎥 [Studio Vidéo] Frame ajoutée : {target_filename} ({len(label_lines)} bosse(s), video={clean_v}, {'BENCHMARK' if to_bench else 'source=Vidéos'}, eclairage={valid_light})")

    return {
        "status": "success",
        "filename": target_filename,
        "stem": target_stem,
        "video_clean": clean_v,
        "timestamp_sec": round(ts_sec, 2),
        "dents_count": len(label_lines),
        "boxes_saved": len(label_lines),
        "source": BENCH_SOURCE if to_bench else "Vidéos",
        "target": "benchmark" if to_bench else "dataset",
        "lighting": valid_light,
        "width": w,
        "height": h,
        "message": (f"Frame '{target_filename}' ajoutée au 🎯 benchmark (jamais entraînée) !" if to_bench
                    else f"Frame '{target_filename}' ajoutée au dataset d'entraînement !")
    }


@studio_router.post("/video/scan")
async def scan_video_for_dents(
    video: UploadFile = File(...),
    interval_sec: float = Form(default=1.0),
    conf: float = Form(default=0.18),
    iou: float = Form(default=0.45),
    max_candidates: int = Form(default=30),
    model: Optional[str] = Form(default=None)
):
    """
    Scanne une vidéo complète, extrait des frames échantillonnées à cadence régulière,
    exécute l'IA de détection de bosses et renvoie la liste des frames candidates trouvées.
    """
    import tempfile
    content = await video.read()
    if not content:
        raise HTTPException(status_code=400, detail="Vidéo vide.")

    suffix = Path(video.filename or "video.mp4").suffix or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp_file:
        tmp_file.write(content)
        tmp_path = tmp_file.name

    try:
        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            raise HTTPException(status_code=400, detail="Impossible d'ouvrir le fichier vidéo.")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps if fps > 0 else 0

        step_frames = max(1, int(fps * max(0.3, interval_sec)))
        detector = get_studio_detector()

        candidates = []
        frame_idx = 0

        while cap.isOpened() and len(candidates) < max_candidates:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame_bgr = cap.read()
            if not ret or frame_bgr is None:
                break

            h, w = frame_bgr.shape[:2]
            ts = round(frame_idx / fps, 2)

            detections, _, _ = detector.predict(frame_bgr, conf=conf, iou=iou, imgsz=1024, model_name=(model or None))

            if len(detections) > 0:
                tw = 320
                th = int(h * (320.0 / max(1, w)))
                thumb = cv2.resize(frame_bgr, (tw, th), interpolation=cv2.INTER_AREA)
                _, enc = cv2.imencode(".jpg", thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                b64_thumb = f"data:image/jpeg;base64,{base64.b64encode(enc.tobytes()).decode('utf-8')}"

                boxes = []
                for det in detections:
                    bn = det.box_normalized
                    boxes.append({
                        "class_id": 0,
                        "confidence": round(det.confidence, 2),
                        "x1": round(bn.x1, 6),
                        "y1": round(bn.y1, 6),
                        "x2": round(bn.x2, 6),
                        "y2": round(bn.y2, 6),
                        "real_size_mm": getattr(det, "real_size_mm", None),
                        "real_size_cm": getattr(det, "real_size_cm", None),
                        "scale_calibrated": getattr(det, "scale_calibrated", False),
                        "calibration_tag_id": getattr(det, "calibration_tag_id", None)
                    })

                aruco_tags = getattr(detector, "last_aruco_tags", [])
                candidates.append({
                    "frame_index": frame_idx,
                    "timestamp_sec": ts,
                    "timestamp_label": f"{int(ts // 60):02d}:{ts % 60:04.1f}",
                    "dents_count": len(detections),
                    "boxes": boxes,
                    "aruco_calibrated": len(aruco_tags) > 0,
                    "aruco_tags": aruco_tags,
                    "scale_mm_per_pixel": aruco_tags[0]["mm_per_pixel"] if aruco_tags else None,
                    "thumbnail_base64": b64_thumb,
                    "width": w,
                    "height": h
                })

            frame_idx += step_frames
            if frame_idx >= total_frames:
                break

        cap.release()
        return {
            "status": "success",
            "video_filename": video.filename,
            "duration_sec": round(duration, 2),
            "total_frames": total_frames,
            "fps": round(fps, 1),
            "candidates_found": len(candidates),
            "candidates": candidates
        }

    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass


# Vidéos web (Instagram, TikTok…) : stockage TEMPORAIRE hors du projet, le temps d'extraire les photos.
# Supprimées dès que l'on ferme la vidéo (route /video/cache/{f}/discard) et, par sécurité,
# à chaque nouveau téléchargement / démarrage du serveur si elles ont plus de VIDEO_CACHE_MAX_AGE_SEC.
import tempfile as _tempfile
VIDEO_CACHE_DIR = Path(_tempfile.gettempdir()) / "dentcontext_video_cache"
VIDEO_CACHE_MAX_AGE_SEC = 3 * 3600


def purge_video_cache(max_age_sec: float = VIDEO_CACHE_MAX_AGE_SEC) -> int:
    """Supprime les vidéos temporaires plus vieilles que max_age_sec. Renvoie le nombre supprimé."""
    if not VIDEO_CACHE_DIR.exists():
        return 0
    removed = 0
    now = time.time()
    for p in VIDEO_CACHE_DIR.iterdir():
        try:
            if p.is_file() and now - p.stat().st_mtime > max_age_sec:
                p.unlink()
                removed += 1
        except Exception:
            pass
    return removed


purge_video_cache()



@studio_router.post("/video/download-url")
async def download_video_from_url(url: str = Form(...)):
    """
    Télécharge une vidéo depuis un lien web (Instagram, TikTok, YouTube, etc.)
    en haute qualité originale via yt-dlp dans un dossier TEMPORAIRE (hors projet).
    La vidéo est supprimée quand on la ferme dans le Studio : seules les photos extraites sont gardées.
    """
    clean_url = url.strip()
    if not clean_url or not clean_url.startswith(("http://", "https://")):
        raise HTTPException(status_code=400, detail="Veuillez renseigner une URL valide commençant par http:// ou https://.")

    VIDEO_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    purge_video_cache()

    try:
        import imageio_ffmpeg
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        ffmpeg_exe = None

    try:
        import yt_dlp
    except ImportError:
        raise HTTPException(status_code=500, detail="Le module yt-dlp n'est pas installé sur le serveur.")

    outtmpl = str(VIDEO_CACHE_DIR / "%(extractor)s_%(id)s.%(ext)s")

    ydl_opts = {
        "format": "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
        "outtmpl": outtmpl,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
    }
    if ffmpeg_exe and os.path.exists(ffmpeg_exe):
        ydl_opts["ffmpeg_location"] = ffmpeg_exe

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(clean_url, download=True)
            dest_file = ydl.prepare_filename(info)

            # Cas où ffmpeg fusionne en .mp4
            p = Path(dest_file)
            if not p.exists() and p.with_suffix(".mp4").exists():
                dest_file = str(p.with_suffix(".mp4"))
                p = Path(dest_file)

            if not p.exists():
                candidates = list(VIDEO_CACHE_DIR.glob(f"*{info.get('id', '')}*"))
                if candidates:
                    p = candidates[0]
                    dest_file = str(p)
                else:
                    raise HTTPException(status_code=500, detail="Fichier vidéo introuvable après le téléchargement.")

            filename = p.name
            title = info.get("title") or info.get("id") or "Vidéo importée"

            cap = cv2.VideoCapture(dest_file)
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            duration = total_frames / fps if fps > 0 else 0
            cap.release()

            return {
                "status": "success",
                "video_url": f"/api/v1/studio/video/stream/{filename}",
                "filename": filename,
                "title": title,
                "duration_sec": round(duration, 2),
                "fps": round(fps, 1),
                "total_frames": total_frames,
                "width": w,
                "height": h,
                "temporary": True,
                "message": f"Vidéo chargée ({w}×{h}, {duration:.1f}s) : elle sera supprimée à la fermeture, seules tes photos restent."
            }
    except HTTPException:
        raise
    except Exception as e:
        print(f"[Studio] Erreur téléchargement vidéo {clean_url}: {e}")
        raise HTTPException(status_code=500, detail=f"Erreur lors du téléchargement : {str(e)}")


@studio_router.get("/video/stream/{filename}")
async def stream_video_file(filename: str):
    """
    Sert une vidéo web temporaire (VIDEO_CACHE_DIR).
    FileResponse supporte nativement les requêtes HTTP Range (206) pour la timeline.
    """
    safe_name = Path(filename).name
    video_path = VIDEO_CACHE_DIR / safe_name
    if not video_path.exists():
        raise HTTPException(status_code=404, detail="Fichier vidéo introuvable.")
    return FileResponse(str(video_path), media_type="video/mp4")


@studio_router.post("/video/cache/{filename}/discard")
async def discard_cached_video(filename: str):
    """Supprime la vidéo web temporaire (appelé à la fermeture de la vidéo, aussi via navigator.sendBeacon)."""
    video_path = VIDEO_CACHE_DIR / Path(filename).name
    existed = video_path.exists()
    try:
        if existed:
            video_path.unlink()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Suppression impossible : {e}")
    # Restes éventuels de yt-dlp (.part, pistes audio/vidéo séparées) du même identifiant
    stem = video_path.stem
    for extra in VIDEO_CACHE_DIR.glob(f"{stem}.*"):
        try:
            extra.unlink()
        except Exception:
            pass
    return {"status": "ok", "deleted": existed}



# ════════════════════════════════════════════════════════════════════════════
# 🎯 Jeu de benchmark choisi à la main (dataset_benchmark/)
# ════════════════════════════════════════════════════════════════════════════

def _file_md5(path: Path) -> str:
    import hashlib
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_benchmark_overlaps() -> List[Dict[str, str]]:
    """Photos du benchmark aussi présentes dans l'entraînement (même nom, ou même contenu octet par octet).
    Comparaison par taille d'abord : le MD5 n'est calculé que pour les fichiers de même taille."""
    bench = [BENCH_IMAGES_DIR / n for n in sorted(get_bench_filenames())]
    if not bench:
        return []
    train_dirs = [RAW_IMAGES_DIR, ZENODO_IMAGES_DIR, HAIL_IMAGES_DIR]
    by_size: Dict[int, List[Path]] = {}
    train_names: Dict[str, Path] = {}
    for d in train_dirs:
        if not d.exists():
            continue
        with os.scandir(d) as it:
            for e in it:
                if e.is_file() and not e.name.startswith((".", "__")) and os.path.splitext(e.name)[1].lower() in _BENCH_EXTS:
                    train_names.setdefault(e.name, Path(e.path))
                    try:
                        by_size.setdefault(e.stat().st_size, []).append(Path(e.path))
                    except Exception:
                        pass
    overlaps = []
    for b in bench:
        if b.name in train_names:
            overlaps.append({"benchmark": b.name, "train": str(train_names[b.name].relative_to(WORKSPACE_ROOT)), "reason": "même nom"})
            continue
        try:
            same_size = by_size.get(b.stat().st_size, [])
            if same_size:
                h = _file_md5(b)
                for t in same_size:
                    if _file_md5(t) == h:
                        overlaps.append({"benchmark": b.name, "train": str(t.relative_to(WORKSPACE_ROOT)), "reason": "même contenu"})
                        break
        except Exception:
            pass
    return overlaps


def benchmark_folder_summary(images: Optional[List[dict]] = None) -> Dict[str, Any]:
    names = get_bench_filenames()
    stems = get_bench_label_stems()
    dents = 0
    annotated = 0
    if images is not None:
        for img in images:
            if img.get("is_benchmark"):
                dents += img.get("box_count", 0)
    else:
        for n in names:
            lbl = BENCH_LABELS_DIR / f"{os.path.splitext(n)[0]}.txt"
            if lbl.exists():
                dents += sum(1 for l in lbl.read_text(encoding="utf-8", errors="ignore").splitlines() if len(l.split()) >= 5)
    annotated = sum(1 for n in names if os.path.splitext(n)[0] in stems)
    return {
        "path": str(BENCH_DIR),
        "images_path": str(BENCH_IMAGES_DIR),
        "images": len(names),
        "with_label_file": annotated,
        "without_label_file": len(names) - annotated,
        "dents": dents,
    }


@studio_router.get("/benchmark-folder")
def get_benchmark_folder(check_overlaps: bool = True):
    """Résumé du dossier benchmark + photos qui seraient aussi dans l'entraînement (fuite de données)."""
    out = benchmark_folder_summary()
    out["overlaps"] = find_benchmark_overlaps() if check_overlaps else []
    return out


@studio_router.post("/benchmark-folder/open")
def open_benchmark_folder():
    """Ouvre dataset_benchmark/images/val dans le Finder (macOS) pour y déposer des photos."""
    BENCH_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    BENCH_LABELS_DIR.mkdir(parents=True, exist_ok=True)
    if sys.platform != "darwin":
        return {"status": "manual", "path": str(BENCH_IMAGES_DIR)}
    try:
        import subprocess
        subprocess.run(["open", str(BENCH_IMAGES_DIR)], check=True)
        return {"status": "success", "path": str(BENCH_IMAGES_DIR)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erreur Finder : {e}")


@studio_router.post("/benchmark-folder/add/{filename}")
def move_to_benchmark(filename: str):
    """Déplace une photo de mes photos (raw_images) vers le benchmark, avec son annotation.
    Elle quitte l'entraînement : c'est un déplacement, pas une copie."""
    src_img = RAW_IMAGES_DIR / filename
    if filename in get_bench_filenames():
        raise HTTPException(status_code=400, detail="Cette photo est déjà dans le benchmark.")
    if not src_img.is_file():
        raise HTTPException(status_code=400, detail="Seules les photos de « mes photos » (raw_images) peuvent être déplacées. Les jeux Zenodo et Grêle restent à part.")
    stem = src_img.stem
    dst_img = BENCH_IMAGES_DIR / filename
    dst_lbl = BENCH_LABELS_DIR / f"{stem}.txt"
    if dst_img.exists() or dst_lbl.exists():
        raise HTTPException(status_code=409, detail=f"Un fichier « {stem} » existe déjà dans le benchmark.")
    others_same_stem = [p for p in RAW_IMAGES_DIR.iterdir() if p.is_file() and p.stem == stem and p.name != filename]
    BENCH_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    BENCH_LABELS_DIR.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src_img), str(dst_img))
    src_lbl = RAW_LABELS_DIR / f"{stem}.txt"
    if src_lbl.exists():
        if others_same_stem:
            shutil.copy2(str(src_lbl), str(dst_lbl))
        else:
            shutil.move(str(src_lbl), str(dst_lbl))
    _label_counts_cache.pop(stem, None)
    return {"status": "ok", "filename": filename, "benchmark": benchmark_folder_summary()}


@studio_router.post("/benchmark-folder/remove/{filename}")
def move_out_of_benchmark(filename: str):
    """Remet une photo du benchmark dans « mes photos » (elle redevient utilisable pour l'entraînement)."""
    src_img = BENCH_IMAGES_DIR / filename
    if filename not in get_bench_filenames() or not src_img.is_file():
        raise HTTPException(status_code=404, detail="Photo absente du benchmark.")
    stem = src_img.stem
    dst_img = RAW_IMAGES_DIR / filename
    dst_lbl = RAW_LABELS_DIR / f"{stem}.txt"
    if dst_img.exists() or dst_lbl.exists():
        raise HTTPException(status_code=409, detail=f"Un fichier « {stem} » existe déjà dans mes photos : renomme la photo du benchmark d'abord.")
    shutil.move(str(src_img), str(dst_img))
    src_lbl = BENCH_LABELS_DIR / f"{stem}.txt"
    if src_lbl.exists():
        shutil.move(str(src_lbl), str(dst_lbl))
    _label_counts_cache.pop(stem, None)
    return {"status": "ok", "filename": filename, "benchmark": benchmark_folder_summary()}
