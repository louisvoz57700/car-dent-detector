"""
DentContext AI - Génère docs/EVOLUTION.md : l'historique des modèles, une ligne par modèle.

Sources (rien n'est tenu à la main, sauf tes notes) :
  • backend/models/benchmark_results.json  → scores (rempli par l'onglet Benchmark / benchmark_models.py)
      - "dataset_benchmark@1024" : 🎯 benchmark choisi à la main = LA référence
      - "dataset_test@1024"      : ancien test figé (historique, comparable seulement après son gel)
  • backend/models/<modèle>.json           → fiche Colab (date d'entraînement exacte), si présente
  • dataset/export_history.json            → taille du dataset à chaque export Colab (rempli par l'export)
  • docs/notes_modeles.json                → tes notes ; le script y ajoute une entrée vide pour chaque nouveau modèle

Sorties : docs/EVOLUTION.md, docs/evolution_score.svg, ligne « Modèle actuel » du README.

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
        "Tes notes par modèle. 'note' : quelques mots (« ajout de la grêle », « imgsz 1280 »). "
        "'photos' / 'bosses' : taille du dataset d'entraînement si l'export ne l'a pas enregistrée. "
        "'masquer' : true pour retirer un modèle de la page. 'modele_actuel' : null = celui chargé par défaut "
        "par l'app. 'test_fige_le' : date du gel du test (AAAA-MM-JJ) ; avant, le test figé n'est pas comparable. "
        "'score_biaise' : raison pour laquelle le score benchmark de ce modèle n'est pas fiable (ex. il a servi à "
        "pré-annoter le benchmark) ; le score est alors affiché avec ⚠️ et jamais mis en avant."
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
    return "—" if v is None else f"{v:.{digits}f}".replace(".", ",")


def reliable(r) -> bool:
    """Score benchmark utilisable pour comparer les modèles (même version du benchmark, pas de biais connu)."""
    return r["bench_F1"] is not None and not r["bench_old"] and not r["biased"]


def fmt_bench(r, key) -> str:
    v = fmt(r[key])
    return f"⚠️ {v}" if r[key] is not None and not reliable(r) else v


def fmt_int(v) -> str:
    return "—" if v is None else f"{v:,}".replace(",", " ")


def fmt_date(d: Optional[dt.datetime]) -> str:
    return d.strftime("%d/%m/%Y %Hh%M") if d else "—"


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
         f'Score sur le benchmark par date d\'entraînement</text>']
    for v in (0, 0.25, 0.5, 0.75, 1):
        o.append(f'<line x1="{L}" x2="{L + pw}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="#e7e7e7" stroke-width="1"/>')
        o.append(f'<text x="{L - 8}" y="{y(v) + 4:.1f}" text-anchor="end" fill="#666666">{fmt(v)}</text>')
    # Graduations de dates (début, fin, et quelques intermédiaires)
    ticks = 5
    for i in range(ticks):
        ts = t0 + span * i / (ticks - 1)
        xx = L + pw * i / (ticks - 1)
        o.append(f'<text x="{xx:.1f}" y="{T + ph + 20}" text-anchor="middle" fill="#666666">'
                 f'{dt.datetime.fromtimestamp(ts).strftime("%d/%m")}</text>')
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
                 f'{c["name"]} (chargé par défaut)</text>')
    o.append(f'<text x="{L}" y="{H - 10}" fill="#666666">Plus haut = mieux. Les scores non comparables (⚠️ dans le tableau) '
             f'ne sont pas tracés.</text>')
    o.append("</svg>")
    return "\n".join(o)


def render_md(rows, notes, cur, bench_images, svg_ok) -> str:
    frozen = notes.get("test_fige_le") or "?"
    now = dt.datetime.now().strftime("%d/%m/%Y %Hh%M")
    out = [
        "# Évolution des modèles",
        "",
        f"> Page générée par `scripts/update_evolution.py` le {now}. **Ne pas modifier à la main** : "
        "les notes vont dans [notes_modeles.json](notes_modeles.json), puis on relance le script "
        "(ou le bouton « Mettre à jour l'évolution » de l'onglet Benchmark).",
        "",
    ]
    cur_row = next((r for r in rows if r["name"] == cur), None)
    if cur_row:
        out += [f"**Modèle chargé par défaut : `{cur}`** — benchmark 🎯 F1 {fmt_bench(cur_row, 'bench_F1')}, "
                f"AP50 {fmt_bench(cur_row, 'bench_AP50')}, seuil conseillé {fmt(cur_row['conf'])}.", ""]
        if cur_row["biased"]:
            out += [f"> ⚠️ Score de `{cur}` non fiable : {cur_row['biased']}", ""]
    best = max((r for r in rows if reliable(r)), key=lambda r: r["bench_F1"], default=None)
    if best and best["name"] != cur:
        out += [f"Meilleur F1 parmi les scores comparables : `{best['name']}` ({fmt(best['bench_F1'])}).", ""]

    out += ["## Comment lire ce tableau", "",
            "- **🎯 Benchmark = la référence.** Photos choisies à la main ; l'export garantit qu'elles ne servent "
            "jamais à l'entraînement.",
            "- **⚠️ devant un score 🎯** : ne pas le comparer aux autres. Soit il a été mesuré sur une ancienne version "
            "du benchmark (moins de photos), soit il est faussé (voir les explications sous le tableau)."]
    if bench_images is not None:
        warn = (f" Il ne contient que **{bench_images} photos** : un écart de quelques points n'est pas "
                f"significatif (objectif : {BENCH_RELIABLE_IMAGES} à 50 photos variées)."
                if bench_images < BENCH_RELIABLE_IMAGES else "")
        out[-2] += warn
    out += [f"- **Test figé (historique).** Figé le {frozen}. Les modèles entraînés avant cette date avaient "
            "probablement déjà vu ces photos : leur score est gonflé (⚠️ non comparable). Ce test n'est plus "
            "régénéré par l'export actuel.",
            "- **Seuil** : seuil de confiance qui maximise le F1 sur le benchmark (appliqué automatiquement dans l'app).",
            "- **Dataset** : photos / bosses d'entraînement, lues dans l'historique des exports Colab "
            "(ou dans les notes pour les anciens modèles).",
            ""]
    if svg_ok:
        out += ["## Courbe", "", "![Score sur le benchmark dans le temps](evolution_score.svg)", ""]

    out += ["## Tous les modèles (du plus ancien au plus récent)", "",
            "| Modèle | Entraîné le | Dataset (photos / bosses) | 🎯 F1 | 🎯 AP50 | Test figé AP50 | Test figé F1 | Seuil | Note |",
            "|---|---|---|---:|---:|---:|---:|---:|---|"]
    for r in rows:
        name = f"`{r['name']}`"
        if r["name"] == cur:
            name = f"**{name}** ⭐"
        tags = []
        if not r["on_disk"]:
            tags.append("archivé")
        if r.get("copy_of"):
            tags.append(f"copie de `{r['copy_of']}`")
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
    out += ["", "⭐ = modèle chargé par défaut par l'app.", "", "Pourquoi certains scores portent un ⚠️ :", "",
            "- **Test figé** : le modèle a été entraîné avant le gel du test, il avait probablement déjà vu ces photos."]
    old = sorted({r["bench_images"] for r in rows if r["bench_old"]})
    if old:
        out.append(f"- **🎯 Benchmark, modèles archivés** : mesurés quand il ne contenait que "
                   f"{', '.join(str(v) for v in old)} photos.")
    out += [f"- **🎯 Benchmark, `{r['name']}`** : {r['biased']}" for r in rows if r["biased"]]
    out.append("")
    return "\n".join(out)


def update_readme(rows, cur) -> bool:
    if not README.exists():
        return False
    text = README.read_text(encoding="utf-8")
    r = next((x for x in rows if x["name"] == cur), None)
    if r:
        score = ("score benchmark faussé, donc non affiché ici" if not reliable(r) else
                 f"benchmark 🎯 F1 {fmt(r['bench_F1'])}, AP50 {fmt(r['bench_AP50'])}")
        line = (f"**Modèle chargé par défaut : `{cur}`** (entraîné le {fmt_date(r['trained'])}) — {score}, "
                f"seuil conseillé {fmt(r['conf'])} · [pourquoi, et historique des modèles](docs/EVOLUTION.md)")
    else:
        line = "**Modèle chargé par défaut :** pas encore évalué · [historique des modèles](docs/EVOLUTION.md)"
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
