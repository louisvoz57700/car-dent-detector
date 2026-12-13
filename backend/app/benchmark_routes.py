"""
DentContext AI - Onglet « Benchmark » : lance benchmark_models.py depuis l'interface web.

Le benchmark tourne dans un SOUS-PROCESSUS (même Python que le serveur) :
  • le serveur reste réactif pendant les minutes de calcul ;
  • la mémoire GPU/MPS est libérée à la fin du processus ;
  • on peut l'annuler proprement.
La progression est lue sur sa sortie standard (lignes "@@{json}" émises avec --progress-json).
"""

import json
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent.parent
SCRIPT = WORKSPACE_ROOT / "scripts" / "benchmark_models.py"
EVOLUTION_SCRIPT = WORKSPACE_ROOT / "scripts" / "update_evolution.py"
MODELS_DIR = WORKSPACE_ROOT / "backend" / "models"
RESULTS_FILE = MODELS_DIR / "benchmark_results.json"
EVAL_DIR = WORKSPACE_ROOT / "jeux_de_test"  # jeux générés par l'export + benchmark perso
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

# Jeux proposés dans l'interface (dossiers créés par export_for_colab.py)
DATASETS = [
    ("dataset_benchmark", "🎯 Mon benchmark (photos choisies à la main)"),
]

benchmark_router = APIRouter(prefix="/api/v1/benchmark", tags=["Benchmark modèles"])

_lock = threading.Lock()
_state = {
    "running": False,
    "proc": None,
    "data": None,
    "imgsz": None,
    "bench_key": None,
    "models": [],
    "current_model": None,
    "model_index": 0,
    "model_total": 0,
    "images_done": 0,
    "images_total": 0,
    "started_at": None,
    "finished_at": None,
    "error": None,
    "cancelled": False,
    "log": deque(maxlen=60),
}


def _count_set(dir_name: str):
    img_dir = EVAL_DIR / dir_name / "images" / "val"
    lbl_dir = EVAL_DIR / dir_name / "labels" / "val"
    if not img_dir.is_dir():
        return None
    imgs = [p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS]
    dents = 0
    negatives = 0
    for p in imgs:
        lbl = lbl_dir / f"{p.stem}.txt"
        n = 0
        if lbl.exists():
            n = sum(1 for line in lbl.read_text(encoding="utf-8", errors="ignore").splitlines() if line.strip())
        dents += n
        negatives += (n == 0)
    return {"images": len(imgs), "dents": dents, "negative_images": negatives}


@benchmark_router.get("/datasets")
def list_datasets():
    """Jeux disponibles sur le disque + modèles .pt évaluables."""
    sets = []
    for name, label in DATASETS:
        c = _count_set(name)
        if c is not None and c["images"] > 0:
            sets.append({"name": name, "label": label, **c})
    models = []
    for p in sorted(MODELS_DIR.glob("*.pt")):
        if p.name == "car_parts_seg.pt" or "seg" in p.name.lower():
            continue
        models.append({
            "filename": p.name,
            "size_mb": round(p.stat().st_size / 1e6, 1),
            "mtime": time.strftime("%Y-%m-%d %H:%M", time.localtime(p.stat().st_mtime)),
            "has_card": (MODELS_DIR / f"{p.stem}.json").exists(),
        })
    return {
        "datasets": sets,
        "models": models,
        "test_frozen": (WORKSPACE_ROOT / "dataset" / "test_split_manifest.json").exists(),
    }


@benchmark_router.get("/results")
def get_results(data: str = "dataset_benchmark", imgsz: int = 1024):
    key = f"{data}@{imgsz}"
    if not RESULTS_FILE.exists():
        return {"bench_key": key, "results": {}}
    try:
        all_res = json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {"bench_key": key, "results": {}}
    return {"bench_key": key, "results": all_res.get(key, {})}


class StartRequest(BaseModel):
    data: str = Field(default="dataset_benchmark")
    imgsz: int = Field(default=1024, ge=320, le=1536)
    models: Optional[List[str]] = None


def _reader(proc: subprocess.Popen):
    for raw in proc.stdout:
        line = raw.rstrip("\n")
        if not line:
            continue
        if line.startswith("@@"):
            try:
                ev = json.loads(line[2:])
            except Exception:
                continue
            with _lock:
                e = ev.get("event")
                if e == "start":
                    _state["bench_key"] = ev.get("bench_key")
                    _state["images_total"] = ev.get("images", 0)
                    _state["model_total"] = len(ev.get("models", []))
                elif e == "model_start":
                    _state["current_model"] = ev.get("model")
                    _state["model_index"] = ev.get("index", 0)
                    _state["images_done"] = 0
                elif e == "image":
                    _state["images_done"] = ev.get("done", 0)
                    _state["images_total"] = ev.get("total", _state["images_total"])
                elif e == "model_done":
                    _state["model_index"] = ev.get("index", 0) + 1
                elif e == "error":
                    _state["error"] = ev.get("message")
            continue
        # Lignes texte utiles (on filtre le bruit des bibliothèques)
        if any(w in line for w in ("has not been tested", "is not supported", "Disabling scikit")):
            continue
        with _lock:
            _state["log"].append(line)
    code = proc.wait()
    with _lock:
        _state["running"] = False
        _state["proc"] = None
        _state["current_model"] = None
        _state["finished_at"] = time.time()
        if code != 0 and not _state["cancelled"] and not _state["error"]:
            tail = " | ".join(list(_state["log"])[-3:])
            _state["error"] = f"Le benchmark s'est arrêté (code {code}). {tail}"


@benchmark_router.post("/start")
def start_benchmark(req: StartRequest):
    if req.data not in {n for n, _ in DATASETS}:
        raise HTTPException(status_code=400, detail="Jeu de données inconnu.")
    if _count_set(req.data) is None:
        raise HTTPException(status_code=400, detail=f"{req.data}/ introuvable : lance d'abord l'export Colab.")
    models = None
    if req.models:
        allowed = {p.name for p in MODELS_DIR.glob("*.pt")}
        bad = [m for m in req.models if m not in allowed]
        if bad:
            raise HTTPException(status_code=400, detail=f"Modèle(s) inconnu(s) : {', '.join(bad)}")
        models = req.models

    with _lock:
        if _state["running"]:
            raise HTTPException(status_code=409, detail="Un benchmark est déjà en cours.")
        cmd = [sys.executable, "-u", str(SCRIPT), "--data", req.data, "--imgsz", str(req.imgsz), "--progress-json"]
        if models:
            cmd += ["--models", *models]
        try:
            proc = subprocess.Popen(cmd, cwd=str(WORKSPACE_ROOT), stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, bufsize=1)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Impossible de lancer le benchmark : {e}")
        _state.update({
            "running": True, "proc": proc, "data": req.data, "imgsz": req.imgsz,
            "bench_key": f"{req.data}@{req.imgsz}", "models": models or [],
            "current_model": None, "model_index": 0, "model_total": len(models) if models else 0,
            "images_done": 0, "images_total": 0, "started_at": time.time(), "finished_at": None,
            "error": None, "cancelled": False,
        })
        _state["log"].clear()
    threading.Thread(target=_reader, args=(proc,), daemon=True).start()
    return {"started": True}


@benchmark_router.post("/update-evolution")
def update_evolution():
    """Régénère docs/EVOLUTION.md (+ courbe, + ligne « Modèle actuel » du README) depuis les résultats."""
    with _lock:
        if _state["running"]:
            raise HTTPException(status_code=409, detail="Attends la fin du benchmark en cours.")
    try:
        r = subprocess.run([sys.executable, str(EVOLUTION_SCRIPT)], cwd=str(WORKSPACE_ROOT),
                           capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired:
        raise HTTPException(status_code=500, detail="La mise à jour a pris trop de temps.")
    out = (r.stdout + r.stderr).strip()
    if r.returncode != 0:
        raise HTTPException(status_code=500, detail=out or f"Échec (code {r.returncode}).")
    return {"ok": True, "message": out.splitlines()[-1] if out else "Évolution mise à jour."}


@benchmark_router.post("/cancel")
def cancel_benchmark():
    with _lock:
        proc = _state["proc"]
        if not _state["running"] or proc is None:
            return {"cancelled": False}
        _state["cancelled"] = True
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
    return {"cancelled": True}


@benchmark_router.get("/status")
def benchmark_status():
    with _lock:
        s = {k: v for k, v in _state.items() if k not in ("proc", "log")}
        s["log"] = list(_state["log"])[-12:]
    if s["started_at"]:
        s["elapsed_sec"] = round((s["finished_at"] or time.time()) - s["started_at"], 1)
    return s
