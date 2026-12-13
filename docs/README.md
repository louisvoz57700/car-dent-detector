# docs

| File | Content |
|---|---|
| [EVOLUTION.md](EVOLUTION.md) | History of all models and their scores. Generated page, do not edit by hand |
| `evolution_score.svg` | Score chart, generated at the same time |
| `notes_modeles.json` | Notes on each model, included in the history |
| `banner.svg` | Banner of the main README |
| `screenshots/` | Screenshots of the interface shown in the main README |

To regenerate the history after a benchmark:

```bash
python scripts/update_evolution.py
```

The same command updates the "Default model" line of the main README.
