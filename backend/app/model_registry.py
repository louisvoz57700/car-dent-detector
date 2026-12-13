"""
DentContext AI - Registre des modèles : fiche Colab (<modèle>.json) + benchmark local.

Sources (par ordre de priorité pour le seuil recommandé) :
  1. backend/models/benchmark_results.json  → clé "dataset_benchmark@1024" (benchmark_models.py, ton benchmark)
  2. backend/models/<stem>.json             → fiche modèle produite par le notebook Colab (cellule 4)
"""

import json
from pathlib import Path
from typing import Any, Dict, Optional

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
BENCHMARK_FILE = MODELS_DIR / "benchmark_results.json"
BENCH_KEY = "dataset_benchmark@1024"   # ton benchmark choisi à la main = seul juge entre modèles

_cache: Dict[str, Any] = {"mtime": None, "data": {}}


def _benchmarks() -> Dict[str, Any]:
    try:
        mtime = BENCHMARK_FILE.stat().st_mtime
    except OSError:
        return {}
    if _cache["mtime"] != mtime:
        try:
            _cache["data"] = json.loads(BENCHMARK_FILE.read_text(encoding="utf-8")).get(BENCH_KEY, {})
        except Exception:
            _cache["data"] = {}
        _cache["mtime"] = mtime
    return _cache["data"]


def _card(filename: str) -> Optional[Dict[str, Any]]:
    stem = Path(filename).stem
    for base in (MODELS_DIR, MODELS_DIR.parent.parent):
        p = base / f"{stem}.json"
        if p.is_file():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                return None
    return None


def get_model_info(filename: str) -> Dict[str, Any]:
    """Infos affichables d'un modèle : seuil recommandé + métriques du test figé (si connues)."""
    info: Dict[str, Any] = {"recommended_conf": None, "test_metrics": None, "metrics_source": None}
    bench = _benchmarks().get(filename)
    if bench and "error" not in bench:
        info["recommended_conf"] = bench.get("recommended_conf")
        info["test_metrics"] = {k: bench.get(k) for k in ("AP50", "F1", "P", "R", "fp_per_negative_image", "recall_by_size", "images")}
        info["metrics_source"] = "benchmark_local"
        return info
    card = _card(filename)
    if card:
        info["recommended_conf"] = card.get("recommended_conf")
        t = card.get("test") or {}
        if t:
            p, r = t.get("P"), t.get("R")
            f1 = round(2 * p * r / (p + r), 4) if p and r else None
            info["test_metrics"] = {"AP50": t.get("mAP50"), "F1": f1, "P": p, "R": r}
        info["metrics_source"] = "fiche_colab"
    return info
