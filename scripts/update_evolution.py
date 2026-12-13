"""
DentContext AI - Génère docs/EVOLUTION.md : l'historique des modèles, une ligne par modèle.

Sources (rien n'est tenu à la main, sauf tes notes) :
  • backend/models/benchmark_results.json  → scores (rempli par l'onglet Benchmark / benchmark_models.py)
      - "dataset_benchmark@1024" : 🎯 benchmark choisi à la main = LA référence
      - "dataset_test@1024"      : ancien test figé (historique, comparable seulement après son gel)
  • backend/models/<modèle>.json           → fiche Colab (date d'entraînement exacte), si présente
  • dataset/export_history.json            → taille du dataset à chaque export Colab (rempli par l'export)
  • docs/notes_modeles.json                → tes notes ; le script y ajoute une entrée vide pour chaque nouveau modèle

Sorties : docs/EVOLUTION.md, docs/evolution_score.svg, ligne « Default model » du README (pages en anglais, pour le dépôt public).

Usage : python scripts/update_evolution.py   (depuis la racine du projet ; aussi appelé par l'onglet Benchmark)
"""

import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "backend" / "models"
RESULTS_FILE = MODELS_DIR / "benchmark_results.json"
EXPORT_HISTORY_FILE = ROOT / "dataset" / "export_history.json"
NOTES_FILE = ROOT / "docs" / "notes_modeles.json"
OUT_MD = ROOT / "docs" / "EVOLUTION.md"
OUT_SVG = ROOT / "docs" / "evolution_score.svg"
README = ROOT / "README.md"

BENCH_KEY = "dataset_benchmark@1024"
TEST_KEY = "dataset_test@1024"
README_START = "<!-- modele-actuel:debut -->"
README_END = "<!-- modele-actuel:fin -->"
# Même ordre que backend/app/detector.py pour le modèle chargé par défaut
DEFAULT_MODEL_CANDIDATES = ["NEW.pt", "new_train.pt", "yolo26s_dents_box.pt", "yolo26s_dents.pt"]
BENCH_RELIABLE_IMAGES = 30

DEFAULT_NOTES = {
    "_aide": (
        "Notes per model. 'note': a few words ('added hail photos', 'imgsz 1280'). "
        "'photos' / 'bosses': size of the training dataset (photos / dents) if the export did not record it. "
        "'masquer': true to hide a model from the page. 'modele_actuel': null = the one the app loads by default. "
        "'test_fige_le': date the old test set was frozen (YYYY-MM-DD); earlier models are not comparable on it. "
        "'score_biaise': why this model's benchmark score cannot be trusted (e.g. it was used to pre-label the "
        "benchmark); the score is then shown with a warning sign and never highlighted."
    ),
    "modele_actuel": None,
    "test_fige_le": "2026-11-15",
    "modeles": {},
}


# ---------------------------------------------------------------- lecture
def load_json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default
    except Exception as e:
        print(f"⚠️  {path.relative_to(ROOT)} illisible ({e}) : ignoré", file=sys.stderr)
        return default


def parse_date(s: Optional[str]) -> Optional[dt.datetime]:
    if not s:
        return None
    try:
        return dt.datetime.fromisoformat(str(s))
    except ValueError:
        return None


def model_card(filename: str) -> Dict[str, Any]:
    return load_json(MODELS_DIR / f"{Path(filename).stem}.json", {}) or {}


def dataset_at(trained: Optional[dt.datetime], history: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Dernier export Colab fait AVANT l'entraînement du modèle (c'est ce dataset-là qu'il a vu)."""
    if not trained:
        return None
    best = None
    for h in history:
        d = parse_date(h.get("date"))
        if d and d <= trained and (best is None or d > parse_date(best["date"])):
            best = h
    return best


def current_model(notes: Dict[str, Any]) -> Optional[str]:
    if notes.get("modele_actuel"):
        return notes["modele_actuel"]
    for name in DEFAULT_MODEL_CANDIDATES:
        if (MODELS_DIR / name).exists():
            return name
    return None


# ---------------------------------------------------------------- assemblage
def build_rows(results, notes, history) -> List[Dict[str, Any]]:
    bench = results.get(BENCH_KEY, {})
    test = results.get(TEST_KEY, {})
    frozen = parse_date(notes.get("test_fige_le"))
    names = set(bench) | set(test)
    # Le benchmark grandit : seuls les scores mesurés sur sa version la plus récente sont comparables entre eux
    latest = max((b for b in bench.values() if "error" not in b), key=lambda b: b.get("evaluated_at") or "", default={})
    version = (latest.get("images"), latest.get("dents"))
    rows = []
    for name in names:
        n = notes["modeles"].get(name, {})
        if n.get("masquer"):
            continue
        b = bench.get(name) or {}
        t = test.get(name) or {}
        if "error" in b:
            b = {}
        if "error" in t:
            t = {}
        card = model_card(name)
        trained = parse_date(card.get("created")) or parse_date(b.get("model_mtime")) or parse_date(t.get("model_mtime"))
        exp = dataset_at(trained, history)
        photos = n.get("photos") if n.get("photos") is not None else (exp or {}).get("train_images")
        bosses = n.get("bosses") if n.get("bosses") is not None else (exp or {}).get("train_dents")
        rows.append({
            "name": name,
            "trained": trained,
            "on_disk": (MODELS_DIR / name).exists(),
            "photos": photos,
            "bosses": bosses,
            "test_AP50": t.get("AP50"),
            "test_F1": t.get("F1"),
            "test_comparable": bool(t) and bool(frozen and trained and trained > frozen),
            "bench_AP50": b.get("AP50"),
            "bench_F1": b.get("F1"),
            "bench_images": b.get("images"),
            "bench_old": bool(b) and (b.get("images"), b.get("dents")) != version,
            "biased": n.get("score_biaise") or "",
            "conf": b.get("recommended_conf") if b else t.get("recommended_conf"),
            "note": n.get("note", ""),
        })
    rows.sort(key=lambda r: (r["trained"] or dt.datetime.min, r["name"]))
    # Copies : même fichier sous deux noms → mêmes scores partout
    seen = {}
    for r in rows:
        sig = (r["bench_AP50"], r["bench_F1"], r["test_AP50"], r["test_F1"])
        if r["bench_AP50"] is not None and sig in seen:
            r["copy_of"] = seen[sig]
        else:
            seen.setdefault(sig, r["name"])
    return rows


def sync_notes(notes, rows_names) -> bool:
    """Ajoute une entrée vide pour chaque nouveau modèle (pour que tu n'aies qu'à écrire la note)."""
    changed = False
    for name in sorted(rows_names):
        if name not in notes["modeles"]:
            notes["modeles"][name] = {"note": "", "photos": None, "bosses": None}
            changed = True
    return changed


# ---------------------------------------------------------------- rendu
def fmt(v, digits=2) -> str:
    return "—" if v is None else f"{v:.{digits}f}"


def reliable(r) -> bool:
    """Score benchmark utilisable pour comparer les modèles (même version du benchmark, pas de biais connu)."""
    return r["bench_F1"] is not None and not r["bench_old"] and not r["biased"]


def fmt_bench(r, key) -> str:
    v = fmt(r[key])
    return f"⚠️ {v}" if r[key] is not None and not reliable(r) else v


def fmt_int(v) -> str:
    return "—" if v is None else f"{v:,}"


def fmt_date(d: Optional[dt.datetime]) -> str:
    return d.strftime("%Y-%m-%d %H:%M") if d else "—"


def render_svg(rows, cur: Optional[str]) -> Optional[str]:
    pts = [r for r in rows if reliable(r) and r["trained"] and not r.get("copy_of")]
    if len(pts) < 2:
        return None
    W, H = 760, 330
    L, R, T, B = 56, 90, 48, 54
    pw, ph = W - L - R, H - T - B
    t0 = min(r["trained"] for r in pts).timestamp()
    t1 = max(r["trained"] for r in pts).timestamp()
    span = max(t1 - t0, 1)
    x = lambda r: L + (r["trained"].timestamp() - t0) / span * pw
    y = lambda v: T + (1 - v) * ph
    series = [("bench_F1", "F1", "#257de0"), ("bench_AP50", "AP50", "#f47230")]
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
         f'font-family="-apple-system, Segoe UI, Helvetica, Arial, sans-serif" font-size="12">',
         f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
         f'<text x="{L}" y="22" font-size="14" font-weight="600" fill="#191919">'
         f'Benchmark score by training date</text>']
    for v in (0, 0.25, 0.5, 0.75, 1):
        o.append(f'<line x1="{L}" x2="{L + pw}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="#e7e7e7" stroke-width="1"/>')
        o.append(f'<text x="{L - 8}" y="{y(v) + 4:.1f}" text-anchor="end" fill="#666666">{fmt(v)}</text>')
    # Graduations de dates (début, fin, et quelques intermédiaires)
    ticks = 5
    for i in range(ticks):
        ts = t0 + span * i / (ticks - 1)
        xx = L + pw * i / (ticks - 1)
        o.append(f'<text x="{xx:.1f}" y="{T + ph + 20}" text-anchor="middle" fill="#666666">'
                 f'{dt.datetime.fromtimestamp(ts).strftime("%b %d")}</text>')
    # Étiquettes de fin de ligne : écartées d'au moins 14 px pour ne pas se chevaucher
    last = pts[-1]
    ends = sorted((y(last[k]), k) for k, _, _ in series if last[k] is not None)
    label_y = {k: v for v, k in ends}
    if len(ends) == 2 and ends[1][0] - ends[0][0] < 14:
        mid = (ends[0][0] + ends[1][0]) / 2
        label_y = {ends[0][1]: mid - 7, ends[1][1]: mid + 7}
    for key, label, color in series:
        p = [(x(r), y(r[key]), r) for r in pts if r[key] is not None]
        path = " ".join(f"{'M' if i == 0 else 'L'}{a:.1f},{b:.1f}" for i, (a, b, _) in enumerate(p))
        o.append(f'<path d="{path}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round"/>')
        for a, b, r in p:
            o.append(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="4.5" fill="{color}" stroke="#ffffff" stroke-width="2">'
                     f'<title>{r["name"]} — {label} {fmt(r[key])} ({fmt_date(r["trained"])})</title></circle>')
        la, lb, lr = p[-1]
        o.append(f'<text x="{la + 10:.1f}" y="{label_y.get(key, lb) + 4:.1f}" fill="#191919">{label} {fmt(lr[key])}</text>')
    # Point du modèle actuel étiqueté (les deux lignes sont déjà nommées à leur extrémité : pas de légende)
    c = next((r for r in pts if r["name"] == cur), None)
    if c:
        o.append(f'<text x="{x(c):.1f}" y="{y(c["bench_F1"]) - 12:.1f}" text-anchor="middle" fill="#191919">'
                 f'{c["name"]} (default)</text>')
    o.append(f'<text x="{L}" y="{H - 10}" fill="#666666">Higher is better. Scores that are not comparable (⚠️ in the table) '
             f'are not plotted.</text>')
    o.append("</svg>")
    return "\n".join(o)


def render_md(rows, notes, cur, bench_images, svg_ok) -> str:
    frozen = notes.get("test_fige_le") or "?"
    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    out = [
        "# Model history",
        "",
        f"> Generated by `scripts/update_evolution.py` on {now}. **Do not edit by hand**: notes go in "
        "[notes_modeles.json](notes_modeles.json), then run the script again "
        "(or use the “Mettre à jour l'évolution” button in the Benchmark tab).",
        "",
    ]
    cur_row = next((r for r in rows if r["name"] == cur), None)
    if cur_row:
        out += [f"**Default model: `{cur}`** (benchmark 🎯 F1 {fmt_bench(cur_row, 'bench_F1')}, "
                f"AP50 {fmt_bench(cur_row, 'bench_AP50')}, recommended threshold {fmt(cur_row['conf'])}).", ""]
        if cur_row["biased"]:
            out += [f"> ⚠️ The score of `{cur}` is not reliable: {cur_row['biased']}", ""]
    best = max((r for r in rows if reliable(r)), key=lambda r: r["bench_F1"], default=None)
    if best and best["name"] != cur:
        out += [f"Best F1 among comparable scores: `{best['name']}` ({fmt(best['bench_F1'])}).", ""]

    out += ["## How to read this table", "",
            "- **🎯 Benchmark = the reference.** Hand-picked photos that the export never puts in the training set.",
            "- **⚠️ next to a 🎯 score**: do not compare it with the others. It was either measured on an older version "
            "of the benchmark (fewer photos) or it is biased (see the explanations below the table)."]
    if bench_images is not None:
        warn = (f" It only has **{bench_images} photos**, so a gap of a few points is not significant "
                f"(goal: {BENCH_RELIABLE_IMAGES} to 50 varied photos)."
                if bench_images < BENCH_RELIABLE_IMAGES else "")
        out[-2] += warn
    out += [f"- **Frozen test (historical).** Frozen on {frozen}. Models trained before that date had probably already "
            "seen these photos, so their score is inflated (⚠️ not comparable). The current export no longer builds this test.",
            "- **Threshold**: the confidence threshold that gives the best F1 on the benchmark (applied automatically in the app).",
            "- **Dataset**: training photos / dents, read from the Colab export history (or from the notes for older models).",
            ""]
    if svg_ok:
        out += ["## Chart", "", "![Benchmark score over time](evolution_score.svg)", ""]

    out += ["## All models (oldest to newest)", "",
            "| Model | Trained on | Dataset (photos / dents) | 🎯 F1 | 🎯 AP50 | Frozen test AP50 | Frozen test F1 | Threshold | Note |",
            "|---|---|---|---:|---:|---:|---:|---:|---|"]
    for r in rows:
        name = f"`{r['name']}`"
        if r["name"] == cur:
            name = f"**{name}** ⭐"
        tags = []
        if not r["on_disk"]:
            tags.append("archived")
        if r.get("copy_of"):
            tags.append(f"copy of `{r['copy_of']}`")
        if tags:
            name += f" <sub>({', '.join(tags)})</sub>"
        ds = "—" if r["photos"] is None else f"{fmt_int(r['photos'])} / {fmt_int(r['bosses'])}"
        if r["test_AP50"] is None:
            tap, tf1 = "—", "—"
        elif r["test_comparable"]:
            tap, tf1 = fmt(r["test_AP50"]), fmt(r["test_F1"])
        else:
            tap, tf1 = f"⚠️ {fmt(r['test_AP50'])}", f"⚠️ {fmt(r['test_F1'])}"
        note = (r["note"] or "").replace("|", "\\|").replace("\n", " ")
        out.append(f"| {name} | {fmt_date(r['trained'])} | {ds} | {fmt_bench(r, 'bench_F1')} | {fmt_bench(r, 'bench_AP50')} "
                   f"| {tap} | {tf1} | {fmt(r['conf'])} | {note} |")
    out += ["", "⭐ = model loaded by default in the app.", "", "Why some scores carry a ⚠️:", "",
            "- **Frozen test**: the model was trained before the test was frozen, so it had probably already seen these photos."]
    old = sorted({r["bench_images"] for r in rows if r["bench_old"]})
    if old:
        out.append(f"- **🎯 Benchmark, archived models**: measured when it only had "
                   f"{', '.join(str(v) for v in old)} photos.")
    out += [f"- **🎯 Benchmark, `{r['name']}`**: {r['biased']}" for r in rows if r["biased"]]
    out.append("")
    return "\n".join(out)


def update_readme(rows, cur) -> bool:
    if not README.exists():
        return False
    text = README.read_text(encoding="utf-8")
    r = next((x for x in rows if x["name"] == cur), None)
    if r:
        score = ("benchmark score biased, so not shown here" if not reliable(r) else
                 f"benchmark 🎯 F1 {fmt(r['bench_F1'])}, AP50 {fmt(r['bench_AP50'])}")
        line = (f"**Default model: `{cur}`** (trained on {fmt_date(r['trained'])}). {score[0].upper() + score[1:]}; "
                f"recommended threshold {fmt(r['conf'])}. [Details and model history](docs/EVOLUTION.md)")
    else:
        line = "**Default model:** not evaluated yet. [Model history](docs/EVOLUTION.md)"
    block = f"{README_START}\n{line}\n{README_END}"
    if README_START in text and README_END in text:
        a = text.index(README_START)
        b = text.index(README_END) + len(README_END)
        new = text[:a] + block + text[b:]
    else:
        # Juste après le paragraphe d'introduction (avant le premier séparateur)
        i = text.find("\n---")
        new = (text[:i] + "\n" + block + "\n" + text[i:]) if i != -1 else (text.rstrip() + "\n\n" + block + "\n")
    if new != text:
        README.write_text(new, encoding="utf-8")
        return True
    return False


def main() -> int:
    results = load_json(RESULTS_FILE, {})
    if not results:
        print("❌ Aucun résultat de benchmark : lance d'abord un benchmark (onglet Benchmark).")
        return 1
    notes = load_json(NOTES_FILE, None) or json.loads(json.dumps(DEFAULT_NOTES))
    notes.setdefault("modeles", {})
    history = load_json(EXPORT_HISTORY_FILE, [])

    names = set(results.get(BENCH_KEY, {})) | set(results.get(TEST_KEY, {}))
    if sync_notes(notes, names) or not NOTES_FILE.exists():
        NOTES_FILE.parent.mkdir(parents=True, exist_ok=True)
        NOTES_FILE.write_text(json.dumps(notes, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    rows = build_rows(results, notes, history)
    cur = current_model(notes)
    svg = render_svg(rows, cur)
    if svg:
        OUT_SVG.write_text(svg, encoding="utf-8")
    bench_images = next((r["bench_images"] for r in rows if r["bench_images"] and not r["bench_old"]), None)
    OUT_MD.write_text(render_md(rows, notes, cur, bench_images, bool(svg)), encoding="utf-8")
    readme_changed = update_readme(rows, cur)

    print(f"✅ {OUT_MD.relative_to(ROOT)} : {len(rows)} modèles"
          f"{' + courbe' if svg else ''}{' • README mis à jour' if readme_changed else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
