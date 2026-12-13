#!/usr/bin/env python3
"""
DentContext AI — Récolte de « négatifs difficiles » (hard negative mining).

Principe : on fait tourner un modèle sur des photos de carrosserie SANS bosse.
Chaque détection y est forcément une fausse alerte (reflet, joint, logo, poussière…).
Les photos qui piègent le modèle sont copiées dans dataset/hard_negatives/images/ ;
export_for_colab.py les ajoute automatiquement comme images de fond (label vide).
Au prochain entraînement Colab, le modèle apprend explicitement à ne plus s'y tromper.

⚠️ Le dossier source ne doit contenir QUE des carrosseries saines (vérifie bien :
une vraie bosse mise en négatif apprend au modèle à l'ignorer).

Usage :
    python scripts/mine_hard_negatives.py --source ~/Desktop/voitures_saines
    python scripts/mine_hard_negatives.py --source ~/Desktop/voitures_saines --model NEW.pt --conf 0.15
    python scripts/mine_hard_negatives.py --source frames_saines/ --dry-run      # rapport sans copie
"""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # racine du projet (ce script est dans scripts/)
MODELS_DIR = ROOT / "backend" / "models"
HARD_NEG_IMAGES_DIR = ROOT / "dataset" / "hard_negatives" / "images"
REPORT_FILE = ROOT / "dataset" / "hard_negatives" / "mining_report.json"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def main():
    ap = argparse.ArgumentParser(description="Récolte des fausses détections sur carrosseries saines")
    ap.add_argument("--source", required=True, help="Dossier de photos de carrosseries SANS bosse")
    ap.add_argument("--model", default="NEW.pt", help="Modèle à piéger (défaut : NEW.pt)")
    ap.add_argument("--conf", type=float, default=None,
                    help="Seuil : détections au-dessus = fausses alertes (défaut : seuil recommandé du benchmark, sinon 0.18)")
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--dry-run", action="store_true", help="N'écrit rien, affiche seulement le rapport")
    args = ap.parse_args()

    src = Path(args.source).expanduser()
    if not src.is_dir():
        sys.exit(f"❌ Dossier introuvable : {src}")
    model_path = Path(args.model) if "/" in args.model else MODELS_DIR / args.model
    if not model_path.exists():
        sys.exit(f"❌ Modèle introuvable : {args.model}")

    conf = args.conf
    if conf is None:
        conf = 0.18
        bench = MODELS_DIR / "benchmark_results.json"
        if bench.exists():
            try:
                res = json.loads(bench.read_text(encoding="utf-8"))
                for key in sorted(res):
                    if key.startswith("dataset_benchmark@") and model_path.name in res[key]:
                        conf = res[key][model_path.name].get("recommended_conf", conf)
            except Exception:
                pass

    import torch
    from ultralytics import YOLO
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    model = YOLO(str(model_path), task="detect")

    images = sorted(p for p in src.rglob("*") if p.suffix.lower() in IMG_EXTS and not p.name.startswith("."))
    print(f"🔍 {len(images)} photos saines | modèle {model_path.name} | conf ≥ {conf:.2f} | {device}")

    if not args.dry_run:
        HARD_NEG_IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    report = []
    n_fp_total = 0
    for p in images:
        r = model.predict(str(p), imgsz=args.imgsz, conf=conf, device=device, verbose=False, agnostic_nms=True)[0]
        n = 0 if r.boxes is None else len(r.boxes)
        if n == 0:
            continue
        n_fp_total += n
        max_conf = float(r.boxes.conf.max()) if n else 0.0
        # Nom unique et stable (préfixe hn_ : pas de collision avec les labels existants)
        digest = hashlib.md5(p.read_bytes()).hexdigest()[:8]
        dest_name = f"hn_{p.stem[:60]}_{digest}{p.suffix.lower()}"
        report.append({"source": str(p), "dest": dest_name, "false_detections": n, "max_conf": round(max_conf, 3)})
        if not args.dry_run:
            shutil.copy2(p, HARD_NEG_IMAGES_DIR / dest_name)

    report.sort(key=lambda x: -x["max_conf"])
    print(f"\n👻 {len(report)} / {len(images)} photos piègent le modèle ({n_fp_total} fausses détections)")
    for item in report[:15]:
        print(f"   • {Path(item['source']).name:<50} {item['false_detections']:>3} FP (max {item['max_conf']:.2f})")
    if len(report) > 15:
        print(f"   … et {len(report) - 15} autres")

    if args.dry_run:
        print("\n(dry-run : aucune copie)")
        return
    existing = []
    if REPORT_FILE.exists():
        try:
            existing = json.loads(REPORT_FILE.read_text(encoding="utf-8"))
        except Exception:
            existing = []
    REPORT_FILE.write_text(json.dumps(existing + [{"model": model_path.name, "conf": conf, "items": report}],
                                      indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n✅ Copiées dans {HARD_NEG_IMAGES_DIR.relative_to(ROOT)}/ — elles seront incluses au prochain export Colab.")
    print("   Vérifie-les rapidement : supprime toute photo qui contiendrait en fait une vraie bosse.")


if __name__ == "__main__":
    main()
