#!/usr/bin/env python3
"""
DentContext AI - Exportateur de Dataset Haute Performance pour Google Colab
Prépare le dataset en mémoire : toutes les photos du dataset en Train, le benchmark choisi à la main en Val,
génère directement l'archive 'dataset_colab.zip' SANS copie intermédiaire sur disque,
éliminant les ralentissements liés à iCloud Drive et Spotlight sur macOS.
"""

import os
import sys
import json
import datetime
import re
import random
import hashlib
import shutil
import zipfile
from pathlib import Path
from typing import Optional, Callable, Dict, Any, List

ROOT_DIR = Path(__file__).resolve().parent.parent  # racine du projet (ce script est dans scripts/)
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from train_yolo import polygon_to_bbox_str

# Configuration Tâche 1 & Tâche 2
MAX_BOSSES_PAR_PHOTO = 15  # Seuil fixé à 15 : exclut les photos à forte densité (> 15) et la grêle de la validation principale pour ne pas plomber les métriques
METADATA_ECLAIRAGE_FILE = ROOT_DIR / "dataset" / "metadata_eclairage.json"
EVAL_DIR = ROOT_DIR / "jeux_de_test"            # jeux de test / validation générés + benchmark perso
EXPORT_DIR = ROOT_DIR / "dataset" / "export_colab"  # sorties de l'export (zip, photos denses exclues)
EXCLUDED_HEAVY_DIR = EXPORT_DIR / "exclues_beaucoup_de_bosses"
RAPPORT_EXCLUSIONS_FILE = EXPORT_DIR / "rapport_exclusions.txt"
EXPORT_HISTORY_FILE = ROOT_DIR / "dataset" / "export_history.json"  # taille du dataset à chaque export (docs/EVOLUTION.md)
DATASET_DIR = ROOT_DIR / "dataset"
RAW_IMAGES_DIR = DATASET_DIR / "raw_images"
BENCH_IMAGES_DIR = EVAL_DIR / "dataset_benchmark" / "images" / "val"


def benchmark_overlap_names() -> set:
    """Noms des photos d'entraînement identiques à une photo du benchmark (même nom ou même contenu)."""
    import hashlib
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".avif", ".tif", ".tiff", ".jfif"}
    if not BENCH_IMAGES_DIR.exists():
        return set()
    bench = [p for p in BENCH_IMAGES_DIR.iterdir() if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in exts]
    if not bench:
        return set()

    def md5(path):
        h = hashlib.md5()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    bench_names = {p.name for p in bench}
    bench_sizes = {}
    for p in bench:
        bench_sizes.setdefault(p.stat().st_size, []).append(p)
    out = set()
    for d in (RAW_IMAGES_DIR, DATASET_DIR / "zenodo" / "images", DATASET_DIR / "hail_damage" / "images"):
        if not d.exists():
            continue
        for e in os.scandir(d):
            if not e.is_file() or e.name.startswith(".") or os.path.splitext(e.name)[1].lower() not in exts:
                continue
            if e.name in bench_names:
                out.add(e.name)
                continue
            cands = bench_sizes.get(e.stat().st_size)
            if cands:
                h = md5(e.path)
                if any(md5(c) == h for c in cands):
                    out.add(e.name)
    return out
RAW_LABELS_DIR = DATASET_DIR / "raw_labels"
ZENODO_DIR = DATASET_DIR / "zenodo"
ZENODO_IMAGES_DIR = ZENODO_DIR / "images"
ZENODO_LABELS_DIR = ZENODO_DIR / "labels"
HAIL_DIR = DATASET_DIR / "hail_damage"
HAIL_IMAGES_DIR = HAIL_DIR / "images"
HAIL_LABELS_DIR = HAIL_DIR / "labels"
ANNOTATIONS_CACHE_FILE = DATASET_DIR / ".annotations_cache.json"
QUALITY_CACHE_FILE = DATASET_DIR / ".quality_cache.json"
METADATA_SOURCE_FILE = DATASET_DIR / "metadata_source.json"
METADATA_COLAB_CONFIG_FILE = DATASET_DIR / "metadata_colab_config.json"
ZIP_OUTPUT_PATH = EXPORT_DIR / "dataset_colab.zip"
METADATA_VIDEO_FRAMES_FILE = DATASET_DIR / "metadata_video_frames.json"
TEST_MANIFEST_FILE = DATASET_DIR / "test_split_manifest.json"
# Négatifs difficiles : photos SANS bosse sur lesquelles un modèle s'est trompé (reflets, joints, logos…)
# Rempli par mine_hard_negatives.py. Ces images sont exportées comme fonds (label vide).
HARD_NEG_DIR = DATASET_DIR / "hard_negatives"
HARD_NEG_IMAGES_DIR = HARD_NEG_DIR / "images"

# Répartition par groupe (pourcentages des GROUPES, pas des images)
TEST_PCT = 10.0
VAL_PCT = 20.0
SPLIT_SALT = "dentcontext-v1"   # Changer le sel = nouvelle répartition complète (à éviter)


_VID_FRAME_RE = re.compile(r"^vid_(.+?)_\d+s\d+_[0-9a-f]+$", re.IGNORECASE)
_COPY_SUFFIX_RE = re.compile(r"(?:[ _-]copy(?: ?\d+)?|[ _]\(\d+\)| \d+)$", re.IGNORECASE)


def group_key_for(filename: str, video_meta: Optional[Dict[str, Any]] = None) -> str:
    """
    Clé de groupe anti-fuite : deux images du même groupe vont TOUJOURS dans le même split.
      • frames d'une même vidéo           → 'vid:<nom vidéo>'
      • export Roboflow / Zenodo augmenté → 'img:<image source>' (partie avant '.rf.')
      • copies ("101 3.jpg", "x_copy.jpg") → même groupe que l'original
    """
    if video_meta and filename in video_meta:
        v = video_meta[filename].get("clean_v") or video_meta[filename].get("video_name")
        if v:
            return f"vid:{Path(str(v)).stem.lower()}"
    stem = Path(filename).stem
    while Path(stem).suffix.lower() in VALID_EXTS:   # "x.jpg.webp" → "x"
        stem = Path(stem).stem
    m = _VID_FRAME_RE.match(stem)
    if m:
        return f"vid:{m.group(1).lower()}"
    stem = stem.split(".rf.")[0]
    prev = None
    while prev != stem:
        prev = stem
        stem = _COPY_SUFFIX_RE.sub("", stem)
    return f"img:{stem.strip().lower()}"


def split_for_group(group_key: str) -> str:
    """Split déterministe et stable : hash(groupe) → train / val / test."""
    h = int(hashlib.md5(f"{SPLIT_SALT}:{group_key}".encode("utf-8")).hexdigest(), 16) % 10000 / 100.0
    if h < TEST_PCT:
        return "test"
    if h < TEST_PCT + VAL_PCT:
        return "val"
    return "train"


def subset_yaml(dir_name: str) -> str:
    return f"path: ./{dir_name}\ntrain: images/val\nval: images/val\n\nnc: 1\nnames:\n  0: bosse\n"

VALID_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".avif", ".tif", ".tiff"}


def get_google_drive_dataset_dir() -> Optional[Path]:
    """
    Détecte automatiquement le dossier local synchronisé avec Google Drive (Mon Drive / My Drive)
    et prépare le sous-dossier 'YOLO_Dataset' pour y enregistrer 'dataset_colab.zip'.
    """
    env_dir = os.environ.get("GOOGLE_DRIVE_DATASET_DIR")
    if env_dir:
        p = Path(env_dir)
        try:
            p.mkdir(parents=True, exist_ok=True)
            return p
        except Exception:
            pass

    candidates = []
    # 1. macOS CloudStorage (GoogleDrive-<compte>/My Drive ou Mon Drive)
    cs = Path.home() / "Library" / "CloudStorage"
    if cs.exists():
        for d in cs.iterdir():
            if "GoogleDrive" in d.name:
                for sub in ["My Drive", "Mon Drive"]:
                    p = d / sub
                    if p.exists():
                        candidates.append(p)
    # 2. Volumes macOS (/Volumes/GoogleDrive/My Drive ou Mon Drive)
    vol = Path("/Volumes/GoogleDrive")
    if vol.exists():
        for sub in ["My Drive", "Mon Drive"]:
            p = vol / sub
            if p.exists():
                candidates.append(p)
    # 3. Dossier utilisateur standard (~/Google Drive/My Drive ou ~/Mon Drive)
    for sub in ["Google Drive", "GoogleDrive", "Mon Drive"]:
        p = Path.home() / sub
        if p.exists():
            for s2 in ["My Drive", "Mon Drive"]:
                if (p / s2).exists():
                    candidates.append(p / s2)
            candidates.append(p)

    for drive_root in candidates:
        target_dir = drive_root / "YOLO_Dataset"
        try:
            target_dir.mkdir(parents=True, exist_ok=True)
            return target_dir
        except Exception as e:
            print(f"⚠️ Erreur création dossier Drive {target_dir} : {e}")

    return None


def load_colab_export_config() -> Dict[str, Any]:
    """Charge la configuration d'export Colab (sources incluses, exclusions)."""
    default_cfg = {
        "sources": {
            "mes_photos": True,
            "videos": True,
            "internet": True,
            "zenodo": True,
            "hail": True
        },
        "excluded_filenames": []
    }
    if METADATA_COLAB_CONFIG_FILE.exists():
        try:
            cfg = json.loads(METADATA_COLAB_CONFIG_FILE.read_text(encoding="utf-8"))
            if isinstance(cfg, dict):
                merged_sources = default_cfg["sources"].copy()
                if "sources" in cfg and isinstance(cfg["sources"], dict):
                    merged_sources.update(cfg["sources"])
                return {
                    "sources": merged_sources,
                    "excluded_filenames": cfg.get("excluded_filenames", [])
                }
        except Exception:
            pass
    return default_cfg


def save_colab_export_config(config: Dict[str, Any]) -> None:
    """Sauvegarde la configuration d'export Colab."""
    try:
        METADATA_COLAB_CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = METADATA_COLAB_CONFIG_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(METADATA_COLAB_CONFIG_FILE)
    except Exception as e:
        print(f"[Export Colab] Erreur sauvegarde configuration : {e}")


def load_or_build_annotations_cache(known_stems: Optional[List[str]] = None) -> Dict[str, List[str]]:
    """Charge les annotations depuis le cache JSON optimisé ou le reconstruit si absent."""
    cache = {}
    if ANNOTATIONS_CACHE_FILE.exists():
        try:
            cache = json.loads(ANNOTATIONS_CACHE_FILE.read_text(encoding="utf-8"))
        except Exception:
            cache = {}

    # Si on a la liste des stems à exporter et qu'ils sont tous en cache, retour immédiat (0.001s)
    if known_stems and cache:
        missing_stems = [s for s in known_stems if s not in cache]
        if not missing_stems:
            return cache
        cache_updated = False
        raw_labels_set = {e.name for e in os.scandir(RAW_LABELS_DIR)} if RAW_LABELS_DIR.exists() else set()
        zenodo_labels_set = {e.name for e in os.scandir(ZENODO_LABELS_DIR)} if ZENODO_LABELS_DIR.exists() else set()
        hail_labels_set = {e.name for e in os.scandir(HAIL_LABELS_DIR)} if HAIL_LABELS_DIR.exists() else set()
        for stem in missing_stems:
            txt_name = f"{stem}.txt"
            lbl_path = None
            if txt_name in raw_labels_set:
                lbl_path = RAW_LABELS_DIR / txt_name
            elif txt_name in zenodo_labels_set:
                lbl_path = ZENODO_LABELS_DIR / txt_name
            elif txt_name in hail_labels_set:
                lbl_path = HAIL_LABELS_DIR / txt_name
            boxes = []
            if lbl_path and lbl_path.stat().st_size > 0:
                try:
                    for line in lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                        b = polygon_to_bbox_str(line.strip().split())
                        if b:
                            boxes.append(b)
                except Exception:
                    pass
            cache[stem] = boxes
            cache_updated = True
        if cache_updated:
            try:
                ANNOTATIONS_CACHE_FILE.write_text(json.dumps(cache), encoding="utf-8")
            except Exception:
                pass
        return cache

    # Fallback si le cache est totalement vide
    if not cache:
        cache_updated = False
        label_dirs = [RAW_LABELS_DIR]
        if ZENODO_LABELS_DIR.exists():
            label_dirs.append(ZENODO_LABELS_DIR)
        if HAIL_LABELS_DIR.exists():
            label_dirs.append(HAIL_LABELS_DIR)
        for l_dir in label_dirs:
            for e in os.scandir(l_dir):
                if e.name.startswith(".") or not e.name.lower().endswith(".txt"):
                    continue
                lbl_path = Path(e.path)
                stem = os.path.splitext(e.name)[0]
                boxes = []
                if lbl_path.stat().st_size > 0:
                    try:
                        for line in lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                            b = polygon_to_bbox_str(line.strip().split())
                            if b:
                                boxes.append(b)
                    except Exception:
                        pass
                cache[stem] = boxes
                cache_updated = True
        if cache_updated:
            try:
                ANNOTATIONS_CACHE_FILE.write_text(json.dumps(cache), encoding="utf-8")
            except Exception:
                pass

    return cache


def create_colab_package(
    on_progress: Optional[Callable[[str, float, str, Dict[str, Any]], None]] = None,
    include_sources: Optional[List[str]] = None,
    excluded_filenames: Optional[List[str]] = None
) -> Path:
    """
    Génère l'archive dataset_colab.zip et configure les sous-ensembles :
    1. Filtrage optionnel par source ('mes_photos', 'internet', 'zenodo', 'hail') et exclusions ciblées
    2. Audit et stratification en mémoire vive
    3. Exclusion stricte des photos > MAX_BOSSES_PAR_PHOTO vers exclues_beaucoup_de_bosses/
    4. Génération du rapport_exclusions.txt
    5. Découpage train/val 80/20 sur les photos conservées
    6. Génération des sous-ensembles de validation 'dataset_avec_lampe' et 'dataset_sans_lampe'
    7. Injection directe dans le ZIP en flux rapide
    """
    if on_progress:
        on_progress("audit", 10.0, "Audit & stratification du dataset en mémoire...", {})

    print("\n🔍 [1/3] Audit & Préparation stratifiée du dataset...")

    # Empêcher Spotlight de ralentir les opérations I/O
    never_index_file = DATASET_DIR / ".metadata_never_index"
    if not never_index_file.exists():
        try:
            never_index_file.touch()
        except Exception:
            pass

    # Normalisation des sources autorisées
    if include_sources is not None:
        allowed_sources = set()
        for s in include_sources:
            s_clean = str(s).strip().lower().replace("-", "_").replace(" ", "_")
            if "zenodo" in s_clean:
                allowed_sources.add("zenodo")
            elif "video" in s_clean or "vidéo" in s_clean:
                allowed_sources.add("videos")
            elif "mes" in s_clean or "perso" in s_clean or "photo" in s_clean:
                allowed_sources.add("mes_photos")
            elif "internet" in s_clean or "web" in s_clean:
                allowed_sources.add("internet")
            elif "hail" in s_clean or "grele" in s_clean or "grêle" in s_clean:
                allowed_sources.add("hail")
    else:
        cfg = load_colab_export_config()
        allowed_sources = {k for k, v in cfg.get("sources", {}).items() if v}
        if not allowed_sources:
            allowed_sources = {"mes_photos", "videos", "internet", "zenodo", "hail"}

    # Exclusions individuelles de fichiers
    if excluded_filenames is None:
        cfg = load_colab_export_config()
        excluded_set = set(cfg.get("excluded_filenames", []))
    else:
        excluded_set = set(excluded_filenames)

    # Photos « écartées » dans le Studio (ambiguës, floues, hors sujet) : jamais exportées
    review_file = DATASET_DIR / "metadata_review.json"
    if review_file.exists():
        try:
            review_meta = json.loads(review_file.read_text(encoding="utf-8"))
            skipped = {fn for fn, v in review_meta.items() if isinstance(v, dict) and v.get("status") == "skip"}
            if skipped:
                print(f"[Export Colab] {len(skipped)} photo(s) écartée(s) dans le Studio exclue(s) de l'export")
            excluded_set |= skipped
        except Exception:
            pass

    # Photos du benchmark choisi à la main (dataset_benchmark/) : jamais dans l'entraînement,
    # ni sous le même nom, ni en copie identique ailleurs dans le dataset (fuite de données)
    bench_excluded = benchmark_overlap_names()
    if bench_excluded:
        print(f"[Export Colab] {len(bench_excluded)} photo(s) aussi présente(s) dans dataset_benchmark/ exclue(s) de l'entraînement")
        excluded_set |= bench_excluded

    # Chargement métadonnées d'origine pour raw_images
    source_meta = {}
    if METADATA_SOURCE_FILE.exists():
        try:
            source_meta = json.loads(METADATA_SOURCE_FILE.read_text(encoding="utf-8"))
        except Exception:
            source_meta = {}

    def get_source_category(filename: str) -> str:
        if filename in source_meta:
            src = source_meta[filename].lower()
            if "video" in src or "vidéo" in src:
                return "videos"
            if "mes" in src:
                return "mes_photos"
            return "internet"
        name_upper = filename.upper()
        if name_upper.startswith(("VID_", "VIDEO_")) or "_VID_" in name_upper:
            return "videos"
        if name_upper.startswith(("IMG_", "PHOTO_", "MY_", "PERSO_")):
            return "mes_photos"
        return "internet"

    # 1. Récupération des images valides selon les sources sélectionnées
    all_raw_images = []
    if RAW_IMAGES_DIR.exists():
        for e in os.scandir(RAW_IMAGES_DIR):
            if not e.name.startswith(".") and os.path.splitext(e.name)[1].lower() in VALID_EXTS:
                if e.name in excluded_set or os.path.splitext(e.name)[0] in excluded_set:
                    continue
                cat = get_source_category(e.name)
                if cat in allowed_sources:
                    all_raw_images.append(Path(e.path))

    if ZENODO_IMAGES_DIR.exists() and "zenodo" in allowed_sources:
        for e in os.scandir(ZENODO_IMAGES_DIR):
            if not e.name.startswith(".") and os.path.splitext(e.name)[1].lower() in VALID_EXTS:
                if e.name in excluded_set or os.path.splitext(e.name)[0] in excluded_set:
                    continue
                all_raw_images.append(Path(e.path))

    if HAIL_IMAGES_DIR.exists() and "hail" in allowed_sources:
        for e in os.scandir(HAIL_IMAGES_DIR):
            if not e.name.startswith(".") and os.path.splitext(e.name)[1].lower() in VALID_EXTS:
                if e.name in excluded_set or os.path.splitext(e.name)[0] in excluded_set:
                    continue
                all_raw_images.append(Path(e.path))

    if HARD_NEG_IMAGES_DIR.exists():
        for e in os.scandir(HARD_NEG_IMAGES_DIR):
            if not e.name.startswith(".") and os.path.splitext(e.name)[1].lower() in VALID_EXTS:
                if e.name in excluded_set or os.path.splitext(e.name)[0] in excluded_set:
                    continue
                all_raw_images.append(Path(e.path))

    known_stems = [p.stem for p in all_raw_images]

    # 2. Chargement instantané des annotations depuis le cache
    annotations_cache = load_or_build_annotations_cache(known_stems=known_stems)

    # 3. Identification des photos à qualité imparfaite / bruitées
    # Option 1 : Conservées à 100% dans le TRAIN pour enrichir l'apprentissage,
    # mais exclues de la VAL/TEST à 0% afin de ne pas fausser le mAP50 / mAP50-95.
    quality_imperfect_names = set()
    if QUALITY_CACHE_FILE.exists():
        try:
            q_data = json.loads(QUALITY_CACHE_FILE.read_text(encoding="utf-8"))
            for name, entry in q_data.items():
                if isinstance(entry, (list, tuple)) and len(entry) == 2:
                    if entry[1].get("is_bad") or entry[1].get("quality_score", 100) < 45.0:
                        quality_imperfect_names.add(name)
        except Exception:
            pass

    # Déduplication par nom de fichier (si une même image est présente sous plusieurs dossiers)
    seen_names = set()
    unique_raw_images = []
    for p in all_raw_images:
        if p.name not in seen_names:
            seen_names.add(p.name)
            unique_raw_images.append(p)

    # 3.bis Élimination stricte des doublons et quasi-doublons (évite toute fuite Train ↔ Val)
    duplicate_names_to_skip = set()
    try:
        import detect_duplicates
        dup_res = detect_duplicates.scan_images_duplicates(unique_raw_images, similarity_threshold=0.90)
        for g in dup_res.get("duplicate_groups", []):
            for d in g.get("duplicates", []):
                duplicate_names_to_skip.add(d["filename"])
    except Exception as e:
        print("[Export Colab] Avertissement scan doublons:", e)

    if duplicate_names_to_skip:
        print(f"🛡️  [Doublons écartés] {len(duplicate_names_to_skip)} photo(s) en double exclue(s) de l'export Colab (intégrité 100% garantie).")
        valid_images = [p for p in unique_raw_images if p.name not in duplicate_names_to_skip]
    else:
        valid_images = unique_raw_images

    # ------------------------------------------------------------------
    # Catégorisation de chaque photo (sert aux sous-benchmarks, PLUS à exclure de la validation)
    # ------------------------------------------------------------------
    # Ancienne logique : grêle, photos denses (> 15 bosses) et photos de qualité secondaire étaient
    # envoyées à 100 % dans le Train « pour protéger les métriques ». Résultat : la validation ne
    # contenait que les cas faciles et le mAP affiché surestimait la performance réelle.
    # Nouvelle logique : TOUTES les catégories sont réparties Train / Val / Test, puis mesurées
    # séparément (Val Bosses Simples, Val Difficile, Val Grêle, Lampe, Jour).
    categorized = []   # (img_p, boxes, nb, category)
    total_bosses_kept = 0
    for img_p in valid_images:
        boxes = annotations_cache.get(img_p.stem, [])
        nb = len(boxes)
        is_hail = (img_p.parent == HAIL_IMAGES_DIR or "hail" in img_p.name.lower() or "grele" in img_p.name.lower())
        if img_p.parent == HARD_NEG_IMAGES_DIR:
            cat, boxes, nb = "hard_negative", [], 0
        elif is_hail:
            cat = "hail"
        elif nb > MAX_BOSSES_PAR_PHOTO:
            cat = "dense"
        elif img_p.name in quality_imperfect_names:
            cat = "low_quality"
        elif nb > 0:
            cat = "clean"
        else:
            cat = "background"
        categorized.append((img_p, boxes, nb, cat))
        total_bosses_kept += nb

    hail_pairs = [c for c in categorized if c[3] == "hail"]
    excluded_heavy = [c[:3] for c in categorized if c[3] == "dense"]
    quality_train_items = [c[:3] for c in categorized if c[3] == "low_quality"]
    annotated_pairs = [c[:3] for c in categorized if c[3] == "clean"]
    background_pairs = [c[:3] for c in categorized if c[3] == "background"]
    hard_negative_pairs = [c[:3] for c in categorized if c[3] == "hard_negative"]

    # Copie de référence des photos denses vers exclues_beaucoup_de_bosses/ (inchangé, pour consultation)
    excluded_img_dir = EXCLUDED_HEAVY_DIR / "images"
    excluded_lbl_dir = EXCLUDED_HEAVY_DIR / "labels"
    excluded_img_dir.mkdir(parents=True, exist_ok=True)
    excluded_lbl_dir.mkdir(parents=True, exist_ok=True)
    for f in list(excluded_img_dir.glob("*")) + list(excluded_lbl_dir.glob("*")):
        if f.is_file():
            try:
                f.unlink()
            except Exception:
                pass
    for img_p, boxes, nb in excluded_heavy:
        shutil.copy2(img_p, excluded_img_dir / img_p.name)
        (excluded_lbl_dir / f"{img_p.stem}.txt").write_text(
            "\n".join(boxes) + ("\n" if boxes else ""),
            encoding="utf-8"
        )

    # ------------------------------------------------------------------
    # Répartition Train / Val / Test PAR GROUPE (anti-fuite) et STABLE dans le temps
    # ------------------------------------------------------------------
    # • Toutes les frames d'une même vidéo, et les copies d'une même photo ("101.jpg" / "101 3.jpg"),
    #   partagent un groupe → elles tombent toujours dans le même split.
    # • Le split est un hash du groupe : une nouvelle photo ne déplace pas les anciennes.
    # • Le TEST est figé : une image entrée en test y reste (manifeste test_split_manifest.json).
    #   Il ne sert JAMAIS à l'entraînement ni au choix d'un modèle pendant l'entraînement :
    #   c'est l'arbitre final pour comparer les modèles entre eux.
    video_meta = {}
    if METADATA_VIDEO_FRAMES_FILE.exists():
        try:
            video_meta = json.loads(METADATA_VIDEO_FRAMES_FILE.read_text(encoding="utf-8"))
        except Exception:
            video_meta = {}

    # Plus de test figé ni de val prise dans le dataset : TOUTES les photos servent à l'entraînement.
    # La validation (choix de best.pt + seuil + métriques Colab) = ton benchmark choisi à la main
    # (jeux_de_test/dataset_benchmark), qui n'est jamais entraîné.
    split_of_group: Dict[str, str] = {}
    train_items, val_items, test_items = [], [], []
    for img_p, boxes, nb, cat in categorized:
        g = group_key_for(img_p.name, video_meta)
        split_of_group[g] = "train"
        train_items.append((img_p, boxes, "train"))

    bench_lbl_dir = BENCH_IMAGES_DIR.parent.parent / "labels" / "val"
    bench_cats: Dict[Path, str] = {}
    if BENCH_IMAGES_DIR.exists():
        for bp in sorted(BENCH_IMAGES_DIR.iterdir()):
            if not bp.is_file() or bp.name.startswith(".") or bp.suffix.lower() not in VALID_EXTS:
                continue
            lf = bench_lbl_dir / f"{bp.stem}.txt"
            b_lines = [l.strip() for l in lf.read_text(encoding="utf-8", errors="ignore").splitlines()
                       if len(l.split()) >= 5] if lf.exists() else []
            val_items.append((bp, b_lines, "val"))
            bench_cats[bp] = "background" if not b_lines else ("dense" if len(b_lines) > MAX_BOSSES_PAR_PHOTO else "clean")
    if not val_items:
        msg = ("Le benchmark est vide : ajoute des photos annotées dans jeux_de_test/dataset_benchmark "
               "(Studio > dossier 🎯 Benchmark). Il sert de validation pendant l'entraînement.")
        if on_progress:
            on_progress("error", 0.0, msg, {})
        raise RuntimeError(msg)
    val_categories: Dict[str, str] = {p.name: c for p, c in bench_cats.items()}

    n_groups = len(split_of_group)
    n_multi_frame_groups = sum(1 for g in split_of_group if g.startswith("vid:"))

    # Sous-ensembles de validation (issus de la Val honnête)
    lighting_meta = {}
    if METADATA_ECLAIRAGE_FILE.exists():
        try:
            lighting_meta = json.loads(METADATA_ECLAIRAGE_FILE.read_text(encoding="utf-8"))
        except Exception:
            lighting_meta = {}

    val_bosses_simples = val_difficile = val_grele = val_avec_lampe = val_sans_lampe = []

    cat_of = {c[0]: c[3] for c in categorized}
    cat_of.update(bench_cats)
    def split_counts(cat):
        return (sum(1 for it in train_items if cat_of[it[0]] == cat),
                sum(1 for it in val_items if cat_of[it[0]] == cat),
                sum(1 for it in test_items if cat_of[it[0]] == cat))

    rapport_lines = [
        "=" * 70,
        "RAPPORT DE RÉPARTITION DU DATASET (DentContext AI)",
        f"Sources incluses : {', '.join(sorted(allowed_sources))}",
        f"Photos exportées : {len(valid_images)} | Groupes : {n_groups} (dont {n_multi_frame_groups} vidéos)",
        "Répartition : 100 % des photos en Train ; Val = ton benchmark (jeux_de_test/dataset_benchmark, jamais entraîné)",
        "=" * 70,
        "",
        f"{'Catégorie':<28} {'Train':>6} {'Val':>6} {'Test':>6}",
    ]
    for cat, label in [("clean", "Bosses simples (<=15)"), ("dense", f"Denses (>{MAX_BOSSES_PAR_PHOTO} bosses)"),
                       ("hail", "Grêle"), ("low_quality", "Qualité secondaire"),
                       ("background", "Fonds (0 bosse)"), ("hard_negative", "Négatifs difficiles")]:
        tr_n, va_n, te_n = split_counts(cat)
        rapport_lines.append(f"{label:<28} {tr_n:>6} {va_n:>6} {te_n:>6}")
    rapport_lines.extend([
        f"{'TOTAL':<28} {len(train_items):>6} {len(val_items):>6} {len(test_items):>6}",
        "",
        "Validation / test : uniquement ton benchmark choisi à la main (jeux_de_test/dataset_benchmark).",
        "",
        "Photos denses (copie de référence dans exclues_beaucoup_de_bosses/) :",
    ])
    for img_p, boxes, nb in sorted(excluded_heavy, key=lambda x: x[2], reverse=True):
        rapport_lines.append(f"  • {img_p.name} : {nb} bosses")
    rapport_lines.extend(["", "=" * 70, ""])
    rapport_text = "\n".join(rapport_lines)
    RAPPORT_EXCLUSIONS_FILE.write_text(rapport_text, encoding="utf-8")
    (EXCLUDED_HEAVY_DIR / "rapport_exclusions.txt").write_text(rapport_text, encoding="utf-8")
    print(rapport_text)

    # Création physique sur disque des sous-ensembles (benchmark local) avec leur data.yaml Ultralytics
    subsets = []   # plus de sous-jeux générés : le seul jeu d'évaluation est le benchmark (maintenu à la main)
    for dir_name, sub_items in subsets:
        base_dir = EVAL_DIR / dir_name
        val_img_d = base_dir / "images" / "val"
        val_lbl_d = base_dir / "labels" / "val"
        val_img_d.mkdir(parents=True, exist_ok=True)
        val_lbl_d.mkdir(parents=True, exist_ok=True)
        for f in list(val_img_d.glob("*")) + list(val_lbl_d.glob("*")):
            if f.is_file():
                try:
                    f.unlink()
                except Exception:
                    pass
        for img_p, boxes, _ in sub_items:
            shutil.copy2(img_p, val_img_d / img_p.name)
            (val_lbl_d / f"{img_p.stem}.txt").write_text(
                "\n".join(boxes) + ("\n" if boxes else ""),
                encoding="utf-8"
            )
        (base_dir / "data.yaml").write_text(subset_yaml(dir_name), encoding="utf-8")
        (base_dir / "categories.json").write_text(
            json.dumps({p.name: cat_of[p] for p, _, _ in sub_items}, indent=1, ensure_ascii=False), encoding="utf-8")

    stats = {
        "total_images": len(valid_images),
        "annotated_images": sum(1 for c in categorized if c[2] > 0),
        "background_images": sum(1 for c in categorized if c[2] == 0),
        "total_bosses": total_bosses_kept,
        "train_count": len(train_items),
        "val_count": len(val_items),
        "test_count": len(test_items),
        "groups_count": n_groups,
        "heavy_train_count": len(excluded_heavy),
        "quality_train_count": len(quality_train_items),
        "hard_negative_count": len(hard_negative_pairs),
        "val_avec_lampe_count": len(val_avec_lampe),
        "val_sans_lampe_count": len(val_sans_lampe),
        "val_grele_count": len(val_grele),
        "val_difficile_count": len(val_difficile),
        "excluded_bad_quality": 0
    }

    if on_progress:
        on_progress(
            "config",
            25.0,
            f"{len(train_items)} photos en Train / {len(val_items)} photos de ton benchmark en Val. Préparation ZIP...",
            stats
        )

    # 5. Configuration data.yaml Colab
    colab_yaml_content = (
        "path: ./dataset\n"
        "train: images/train\n"
        "val: images/val\n"
        "\n"
        "nc: 1\n"
        "names:\n"
        "  0: bosse\n"
    )

    all_zip_entries = train_items + val_items
    random.seed(42)
    random.shuffle(all_zip_entries)

    total_files = len(all_zip_entries) + 1  # + data.yaml

    # Modèle checkpoint pré-entraîné
    model_checkpoint = ROOT_DIR / "yolo26s_dents.pt"
    if not model_checkpoint.exists():
        model_checkpoint = ROOT_DIR / "backend" / "models" / "yolo26s_dents.pt"
    has_checkpoint = model_checkpoint.exists()
    if has_checkpoint:
        total_files += 1

    # Fichiers des sous-ensembles (benchmarks + test figé) dans le ZIP
    for _, sub_items in subsets:
        total_files += len(sub_items) * 2 + 1
    total_files += 2  # rapports

    if on_progress:
        on_progress("compress_start", 30.0, f"Compression ultra-rapide de l'archive complète ({total_files} fichiers)...", {"total": total_files})

    print(f"\n📦 [2/3] Compression directe dans {ZIP_OUTPUT_PATH.name}...")

    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    temp_zip = EXPORT_DIR / ".dataset_colab_tmp.zip"
    if temp_zip.exists():
        try:
            temp_zip.unlink()
        except Exception:
            pass

    with zipfile.ZipFile(temp_zip, "w") as zf:
        # 1. Dataset principal
        zf.writestr("dataset/data.yaml", colab_yaml_content)

        # Rapport d'exclusions à la racine
        zf.writestr("rapport_exclusions.txt", rapport_text)

        # Modèle si présent
        if has_checkpoint:
            zf.write(model_checkpoint, "dataset/yolo26s_dents.pt", compress_type=zipfile.ZIP_STORED)
            print(f"   • Checkpoint inclus : yolo26s_dents.pt ({model_checkpoint.stat().st_size / (1024*1024):.1f} Mo)")

        # Écriture des images Train & Val principales
        for idx, (img_p, boxes, split) in enumerate(all_zip_entries):
            arc_img_name = f"dataset/images/{split}/{img_p.name}"
            zf.write(img_p, arc_img_name, compress_type=zipfile.ZIP_STORED)

            arc_lbl_name = f"dataset/labels/{split}/{img_p.stem}.txt"
            lbl_content = "\n".join(boxes) + ("\n" if boxes else "")
            zf.writestr(arc_lbl_name, lbl_content)

            if on_progress and (idx % 25 == 0 or idx == len(all_zip_entries) - 1):
                cur_pct = 30.0 + ((idx + 1) / len(all_zip_entries)) * 50.0
                on_progress(
                    "compressing",
                    round(cur_pct, 1),
                    f"Archivage : {idx + 1} / {len(all_zip_entries)} images ({int(cur_pct)}%)...",
                    {"current": idx + 1, "total": len(all_zip_entries)}
                )

        # 2. Sous-benchmarks de validation + TEST figé (chacun avec son data.yaml)
        for dir_name, sub_items in subsets:
            zf.writestr(f"{dir_name}/data.yaml", subset_yaml(dir_name))
            zf.writestr(f"{dir_name}/categories.json",
                        json.dumps({p.name: cat_of[p] for p, _, _ in sub_items}, ensure_ascii=False))
            for img_p, boxes, _ in sub_items:
                zf.write(img_p, f"{dir_name}/images/val/{img_p.name}", compress_type=zipfile.ZIP_STORED)
                zf.writestr(f"{dir_name}/labels/val/{img_p.stem}.txt", "\n".join(boxes) + ("\n" if boxes else ""))

        # Marqueur lu par le notebook : la Val est le benchmark choisi à la main
        zf.writestr("dataset/VAL_EST_LE_BENCHMARK.txt",
                    "La validation de ce zip = jeux_de_test/dataset_benchmark (photos choisies à la main, jamais entraînées).\n")
        # Catégorie de chaque image de la Val principale (sert aux métriques par tranche dans le notebook)
        zf.writestr("dataset/categories_val.json",
                    json.dumps({p.name: cat_of[p] for p, _, _ in val_items}, ensure_ascii=False))

        # 3. Référence des photos denses
        zf.writestr("exclues_beaucoup_de_bosses/rapport_exclusions.txt", rapport_text)

    # Remplacement atomique du fichier final
    if ZIP_OUTPUT_PATH.exists():
        try:
            ZIP_OUTPUT_PATH.unlink()
        except Exception:
            pass
    temp_zip.rename(ZIP_OUTPUT_PATH)

    size_mb = round(ZIP_OUTPUT_PATH.stat().st_size / (1024 * 1024), 2)
    print(f"   ✅ Archive créée avec succès : {ZIP_OUTPUT_PATH.name} ({size_mb} Mo, {total_files} fichiers)")

    # Historique des exports : sert à docs/EVOLUTION.md (taille du dataset de chaque modèle)
    try:
        history = json.loads(EXPORT_HISTORY_FILE.read_text(encoding="utf-8")) if EXPORT_HISTORY_FILE.exists() else []
        history.append({
            "date": datetime.datetime.now().isoformat(timespec="seconds"),
            "train_images": len(train_items),
            "train_dents": sum(len(b) for _, b, _ in train_items),
            "val_images": len(val_items),
            "sources": sorted(allowed_sources),
        })
        EXPORT_HISTORY_FILE.write_text(json.dumps(history[-200:], indent=1, ensure_ascii=False), encoding="utf-8")
    except Exception as e:
        print(f"   ⚠️  Historique des exports non mis à jour : {e}")

    # Synchronisation directe vers le dossier local Google Drive (Mon Drive / YOLO_Dataset /)
    drive_dir = get_google_drive_dataset_dir()
    drive_zip_path = None
    if drive_dir is not None:
        try:
            drive_zip_path = drive_dir / "dataset_colab.zip"
            temp_drive_zip = drive_dir / ".dataset_colab_tmp.zip"
            if temp_drive_zip.exists():
                try:
                    temp_drive_zip.unlink()
                except Exception:
                    pass
            shutil.copy2(ZIP_OUTPUT_PATH, temp_drive_zip)
            if drive_zip_path.exists():
                try:
                    drive_zip_path.unlink()
                except Exception:
                    pass
            temp_drive_zip.rename(drive_zip_path)
            print(f"   ☁️  Synchronisé directement dans Google Drive : {drive_zip_path}")
        except Exception as e:
            print(f"   ⚠️  Erreur synchronisation Google Drive : {e}")
            drive_zip_path = None

    drive_synced = bool(drive_zip_path and drive_zip_path.exists())

    if on_progress:
        msg = (
            f"Archive prête ({size_mb} Mo) ! Synchronisée directement dans Google Drive (Mon Drive/YOLO_Dataset/dataset_colab.zip)"
            if drive_synced else
            f"Archive prête ({size_mb} Mo) ! Prête pour le téléchargement."
        )
        on_progress(
            "complete",
            100.0,
            msg,
            {
                "download_url": "/api/v1/studio/export-colab/download",
                "filename": "dataset_colab.zip",
                "size_mb": size_mb,
                "total_files": total_files,
                "train_count": len(train_items),
                "val_count": len(val_items),
                "test_count": len(test_items),
                "groups_count": n_groups,
                "hard_negative_count": len(hard_negative_pairs),
                "excluded_heavy_count": len(excluded_heavy),
                "quality_train_count": len(quality_train_items),
                "val_avec_lampe": len(val_avec_lampe),
                "val_sans_lampe": len(val_sans_lampe),
                "drive_synced": drive_synced,
                "drive_path": str(drive_zip_path) if drive_zip_path else None,
                "drive_rel_path": "Mon Drive/YOLO_Dataset/dataset_colab.zip"
            }
        )

    print("\n🚀 [3/3] Prêt pour Google Colab !")
    if drive_synced:
        print("   1. ✅ Fichier enregistré directement dans : Mon Drive/YOLO_Dataset/dataset_colab.zip")
        print("   2. Google Drive pour Mac le synchronise automatiquement avec le cloud.")
        print("   3. Ouvre 'google_colab_sheet.ipynb' dans Colab et clique 'Tout exécuter' (aucun upload manuel requis !)\n")
    else:
        print("   1. Ouvre Google Colab : https://colab.research.google.com/")
        print("   2. Ouvre le notebook : google_colab_sheet.ipynb")
        print(f"   3. Glisse le fichier '{ZIP_OUTPUT_PATH.name}' dans l'explorateur de fichiers de Colab.")
        print("   4. Lance l'entraînement (Tout exécuter).\n")

    return ZIP_OUTPUT_PATH


if __name__ == "__main__":
    import time
    import argparse

    parser = argparse.ArgumentParser(description="Exportation optimisée pour Google Colab")
    parser.add_argument("--sources", type=str, default=None, help="Sources incluses séparées par virgules (ex: mes_photos,internet,zenodo,hail)")
    parser.add_argument("--exclude-sources", type=str, default=None, help="Sources à exclure séparées par virgules (ex: zenodo)")
    args = parser.parse_args()

    inc_sources = None
    if args.sources:
        inc_sources = [s.strip() for s in args.sources.split(",") if s.strip()]
    elif args.exclude_sources:
        excl = {s.strip().lower() for s in args.exclude_sources.split(",") if s.strip()}
        all_s = ["mes_photos", "internet", "zenodo", "hail"]
        inc_sources = [s for s in all_s if s not in excl]

    t0 = time.time()
    create_colab_package(include_sources=inc_sources)
    print(f"Terminé en {time.time() - t0:.2f} secondes !")
