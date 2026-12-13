# scripts

Command-line tools. Most of them are also available as a button in the app or the studio. Run them **from the repository root**.

| Script | Purpose |
|---|---|
| `export_for_colab.py` | Builds the training zip for Google Colab |
| `benchmark_models.py` | Evaluates all models on the benchmark |
| `update_evolution.py` | Regenerates the model history in `docs/` |
| `detect_duplicates.py` | Finds duplicate or nearly identical photos |
| `image_quality.py` | Finds blurry, too dark, overexposed or too small photos |
| `mine_hard_negatives.py` | Collects dent-free photos that fool the model |
| `train_yolo.py` | Local training (training is normally done on Colab) |
| `server_sam.py` | SAM segmentation route, loaded by the server |

## Training export

```bash
python scripts/export_for_colab.py
```

- All dataset photos go into training. The benchmark is used for validation.
- Any photo identical to a benchmark photo, by name or by content, is removed from training.
- The zip is written to `dataset/export_colab/`, and copied to Google Drive (`My Drive/YOLO_Dataset/`) if Drive is installed. **It replaces the previous zip.**
- `--sources mes_photos,internet` or `--exclude-sources zenodo` restricts the sources.

## Benchmark

```bash
python scripts/benchmark_models.py                      # all models
python scripts/benchmark_models.py --models NEW.pt      # a single one
python scripts/update_evolution.py                      # update the history
```

For each model: AP50, precision, recall and F1 at the best threshold, recall by dent size, and false alarms on dent-free photos. Photos without an annotation file are skipped.

## Duplicates and quality

```bash
python scripts/detect_duplicates.py --raw       # analyse without changing anything
python scripts/detect_duplicates.py --backup    # move duplicates to dataset/duplicates_backup/
python scripts/image_quality.py                 # analyse without changing anything
python scripts/image_quality.py --quarantine    # set bad photos aside
python scripts/image_quality.py --restore-all   # put them back
```

The `--delete` option of both scripts deletes files **permanently**. Prefer `--backup` and `--quarantine`.

## Hard negatives

```bash
python scripts/mine_hard_negatives.py --source path/to/undamaged_cars --dry-run
```

The model is run on car bodies without dents, so every detection is a false alarm. Those photos are added to training as dent-free examples. The source folder must contain **only** undamaged car bodies.
