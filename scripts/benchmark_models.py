#!/usr/bin/env python3
"""
DentContext AI — Benchmark local de TOUS les modèles sur le même jeu de test.

Tourne sur le Mac (inférence seulement, MPS / CPU) : l'entraînement reste sur Colab.

Pour chaque modèle .pt de backend/models/ (ou ceux passés en argument) :
  • une seule passe d'inférence à conf très basse, puis toutes les métriques en sont déduites :
  • AP50 (aire sous la courbe précision/rappel, IoU 0,5)
  • seuil de confiance calibré = meilleur F1 (+ P, R, F1 à ce seuil)
  • rappel par taille de bosse (petite / moyenne / grande, en % du côté de l'image)
  • fausses détections par image sur les photos SANS bosse (reflets…)
Résultats : tableau console + backend/models/benchmark_results.json (lu par l'app :
seuil recommandé et métriques affichés dans le choix du modèle).

Usage :
    python scripts/benchmark_models.py               # tous les modèles, sur ton benchmark (jeux_de_test/dataset_benchmark)
    python scripts/benchmark_models.py --models NEW.pt 17-11-26_16h00.pt
    python scripts/benchmark_models.py --imgsz 1024 --device mps

Prérequis : des photos annotées dans jeux_de_test/dataset_benchmark (dossier 🎯 du Studio).
Une photo sans fichier .txt est considérée comme NON ANNOTÉE et ignorée ; une photo saine = .txt vide.
"""

import argparse
import datetime
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent  # racine du projet (ce script est dans scripts/)
MODELS_DIR = ROOT / "backend" / "models"
RESULTS_FILE = MODELS_DIR / "benchmark_results.json"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
SKIP_MODELS = {"car_parts_seg.pt"}

# Taille relative de la bosse = sqrt(aire boîte / aire image)
SIZE_BINS = [("petite", 0.0, 0.03), ("moyenne", 0.03, 0.08), ("grande", 0.08, 10.0)]
IOU_THR = 0.5


def load_set(data_dir: Path) -> List[Tuple[Path, np.ndarray]]:
    """Charge images + boîtes vérité terrain (YOLO normalisé → xyxy normalisé)."""
    img_dir = data_dir / "images" / "val"
    lbl_dir = data_dir / "labels" / "val"
    if not img_dir.exists():
        msg = f"{img_dir} introuvable. Lance d'abord l'export Colab (il crée {data_dir.name}/)."
        emit("error", message=msg)
        sys.exit(f"❌ {msg}")
    items = []
    not_annotated = []
    for p in sorted(img_dir.iterdir()):
        if p.suffix.lower() not in IMG_EXTS or p.name.startswith("."):
            continue
        gts = []
        lbl = lbl_dir / f"{p.stem}.txt"
        if not lbl.exists():
            # Pas de .txt = pas encore annotée (une photo saine a un .txt vide) : la compter comme
            # « sans bosse » transformerait les bonnes détections en fausses alertes.
            not_annotated.append(p.name)
            continue
        for line in lbl.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.split()
            if len(parts) >= 5:
                _, cx, cy, w, h = map(float, parts[:5])
                gts.append([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
        items.append((p, np.array(gts, dtype=np.float32).reshape(-1, 4)))
    if not_annotated:
        print(f"⚠️  {len(not_annotated)} photo(s) non annotée(s) ignorée(s) : {', '.join(not_annotated)}", flush=True)
    return items


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def size_bin(box: np.ndarray) -> str:
    rel = float(np.sqrt(max(0.0, (box[2] - box[0]) * (box[3] - box[1]))))
    for name, lo, hi in SIZE_BINS:
        if lo <= rel < hi:
            return name
    return SIZE_BINS[-1][0]


def emit(event: str, **kw):
    """Ligne de progression JSON (option --progress-json, lue par l'onglet Benchmark de l'app)."""
    if PROGRESS_JSON:
        print("@@" + json.dumps({"event": event, **kw}, ensure_ascii=False), flush=True)


PROGRESS_JSON = False


def evaluate(model, items, imgsz: int, device: str, on_image=None) -> Dict:
    """Une passe d'inférence (conf=0.01), puis appariement glouton par confiance décroissante."""
    records = []          # (conf, is_tp, img_idx) pour chaque prédiction
    gt_matched_conf = []  # pour chaque GT : (taille, conf max de la prédiction qui l'a apparié ou 0)
    n_gt = 0
    neg_imgs = []         # indices des images sans bosse
    t0 = time.perf_counter()

    for idx, (img_path, gts) in enumerate(items):
        res = model.predict(str(img_path), imgsz=imgsz, conf=0.01, iou=0.6, max_det=500,
                            device=device, verbose=False, agnostic_nms=True)[0]
        preds = res.boxes.xyxyn.cpu().numpy() if res.boxes is not None else np.zeros((0, 4))
        confs = res.boxes.conf.cpu().numpy() if res.boxes is not None else np.zeros((0,))
        order = np.argsort(-confs)
        preds, confs = preds[order], confs[order]

        n_gt += len(gts)
        if len(gts) == 0:
            neg_imgs.append(idx)
        ious = iou_matrix(preds, gts)
        gt_best = np.zeros(len(gts), dtype=np.float32)
        taken = np.zeros(len(gts), dtype=bool)
        for i in range(len(preds)):
            tp = False
            if len(gts):
                cand = np.where((ious[i] >= IOU_THR) & (~taken))[0]
                if len(cand):
                    j = cand[np.argmax(ious[i, cand])]
                    taken[j] = True
                    gt_best[j] = confs[i]
                    tp = True
            records.append((float(confs[i]), tp, idx))
        for j, g in enumerate(gts):
            gt_matched_conf.append((size_bin(g), float(gt_best[j])))
        if on_image and (idx % 5 == 0 or idx == len(items) - 1):
            on_image(idx + 1, len(items))

    infer_s = time.perf_counter() - t0
    if not records or n_gt == 0:
        return {"error": "aucune prédiction ou aucune bosse annotée dans ce jeu"}

    records.sort(key=lambda r: -r[0])
    confs = np.array([r[0] for r in records])
    tps = np.array([r[1] for r in records], dtype=np.float64)
    ctp = np.cumsum(tps)
    cfp = np.cumsum(1 - tps)
    recall = ctp / n_gt
    precision = ctp / np.maximum(ctp + cfp, 1e-9)

    # AP50 (interpolation 101 points, comme COCO)
    mpre = np.concatenate([[1.0], precision, [0.0]])
    mrec = np.concatenate([[0.0], recall, [recall[-1]]])
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    rs = np.linspace(0, 1, 101)
    ap50 = float(np.mean(np.interp(rs, mrec, mpre)))

    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    i_best = int(np.argmax(f1))
    best_conf = float(confs[i_best])

    # Rappel par taille au seuil calibré
    by_size = {}
    for name, _, _ in SIZE_BINS:
        vals = [c for s, c in gt_matched_conf if s == name]
        if vals:
            by_size[name] = {"n": len(vals), "recall": round(float(np.mean([c >= best_conf for c in vals])), 3)}

    # Fausses détections / image sans bosse au seuil calibré
    neg_set = set(neg_imgs)
    fp_neg = sum(1 for c, tp, idx in records if idx in neg_set and c >= best_conf)
    fp_per_neg = round(fp_neg / len(neg_imgs), 3) if neg_imgs else None
    imgs_with_fp = len({idx for c, tp, idx in records if idx in neg_set and c >= best_conf})

    return {
        "images": len(items),
        "dents": n_gt,
        "negative_images": len(neg_imgs),
        "AP50": round(ap50, 4),
        "recommended_conf": round(best_conf, 3),
        "P": round(float(precision[i_best]), 4),
        "R": round(float(recall[i_best]), 4),
        "F1": round(float(f1[i_best]), 4),
        "recall_by_size": by_size,
        "fp_per_negative_image": fp_per_neg,
        "negative_images_with_fp": imgs_with_fp,
        "ms_per_image": round(infer_s * 1000 / max(1, len(items)), 1),
    }


def main():
    ap = argparse.ArgumentParser(description="Benchmark de tous les modèles sur le test figé")
    ap.add_argument("--data", default="dataset_benchmark", help="Dossier du jeu dans jeux_de_test/ (défaut : ton benchmark)")
    ap.add_argument("--models", nargs="*", default=None, help="Fichiers .pt (défaut : tous ceux de backend/models)")
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--device", default=None, help="mps / cpu / cuda (défaut : auto)")
    ap.add_argument("--progress-json", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    global PROGRESS_JSON
    PROGRESS_JSON = args.progress_json

    import torch
    from ultralytics import YOLO

    device = args.device or ("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    if Path(args.data).is_absolute():
        data_dir = Path(args.data)
    else:
        # Les jeux sont rangés dans jeux_de_test/ ; on accepte aussi un chemin relatif à la racine
        data_dir = ROOT / "jeux_de_test" / args.data
        if not data_dir.exists() and (ROOT / args.data).exists():
            data_dir = ROOT / args.data
    items = load_set(data_dir)

    if args.models:
        model_paths = []
        for m in args.models:
            # Priorité à backend/models (c'est ce que l'app utilise) ; un chemin explicite reste possible
            candidates = [Path(m)] if ("/" in m or Path(m).is_absolute()) else [MODELS_DIR / m, ROOT / m]
            p = next((c for c in candidates if c.exists()), None)
            if p is None:
                sys.exit(f"❌ Modèle introuvable : {m}")
            model_paths.append(p)
    else:
        model_paths = [p for p in sorted(MODELS_DIR.glob("*.pt")) if p.name not in SKIP_MODELS and "seg" not in p.name.lower()]

    n_gt = sum(len(g) for _, g in items)
    print(f"📊 Jeu : {data_dir.name} — {len(items)} images, {n_gt} bosses, "
          f"{sum(1 for _, g in items if len(g) == 0)} images sans bosse | imgsz={args.imgsz} | {device}")
    if len(items) < 100:
        print(f"⚠️  Seulement {len(items)} images : des écarts de quelques points entre modèles ne sont pas significatifs.")

    all_results = {}
    if RESULTS_FILE.exists():
        try:
            all_results = json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
        except Exception:
            all_results = {}
    bench_key = f"{data_dir.name}@{args.imgsz}"
    all_results.setdefault(bench_key, {})

    emit("start", data=data_dir.name, imgsz=args.imgsz, device=device, images=len(items), dents=n_gt,
         models=[p.name for p in model_paths], bench_key=bench_key)
    rows = []
    for i_model, mp in enumerate(model_paths):
        print(f"   → {mp.name} ...", flush=True)
        emit("model_start", model=mp.name, index=i_model, total=len(model_paths))
        try:
            model = YOLO(str(mp), task="detect")
            r = evaluate(model, items, args.imgsz, device,
                         on_image=lambda done, tot, _n=mp.name: emit("image", model=_n, done=done, total=tot))
        except Exception as e:
            r = {"error": str(e).replace(f"{Path(__file__).resolve().parent.parent}/", "")}
        r["evaluated_at"] = datetime.datetime.now().isoformat(timespec="seconds")
        r["model_mtime"] = datetime.datetime.fromtimestamp(mp.stat().st_mtime).isoformat(timespec="seconds")
        all_results[bench_key][mp.name] = r
        rows.append((mp.name, r))
        # Sauvegarde après CHAQUE modèle : l'app affiche les résultats au fil de l'eau
        RESULTS_FILE.write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8")
        emit("model_done", model=mp.name, index=i_model, total=len(model_paths), result=r)
        if device == "mps":
            try:
                torch.mps.empty_cache()
            except Exception:
                pass

    RESULTS_FILE.write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8")

    ok_rows = [(n, r) for n, r in rows if "error" not in r]
    ok_rows.sort(key=lambda x: -x[1]["F1"])
    print("\n" + "=" * 118)
    print(f"{'Modèle':<28} {'AP50':>6} {'F1':>6} {'P':>6} {'R':>6} {'conf*':>6} "
          f"{'R petite':>9} {'R moy.':>7} {'R grande':>9} {'FP/img saine':>13} {'ms/img':>7}")
    print("-" * 118)
    for name, r in ok_rows:
        bs = r["recall_by_size"]
        g = lambda k: f"{bs[k]['recall']:.2f}" if k in bs else "  -"
        fp = f"{r['fp_per_negative_image']:.2f}" if r["fp_per_negative_image"] is not None else "-"
        print(f"{name[:28]:<28} {r['AP50']:>6.3f} {r['F1']:>6.3f} {r['P']:>6.3f} {r['R']:>6.3f} {r['recommended_conf']:>6.3f} "
              f"{g('petite'):>9} {g('moyenne'):>7} {g('grande'):>9} {fp:>13} {r['ms_per_image']:>7}")
    for name, r in rows:
        if "error" in r:
            print(f"{name[:28]:<28} ❌ {r['error'][:80]}")
    print("=" * 118)
    print("conf* = seuil calibré (meilleur F1). R petite/moy./grande = rappel par taille à ce seuil.")
    print(f"💾 Résultats enregistrés : {RESULTS_FILE.relative_to(ROOT)} (clé « {bench_key} », lue par l'app)")
    emit("done", bench_key=bench_key)


if __name__ == "__main__":
    main()
