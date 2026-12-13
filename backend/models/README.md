# backend/models

Trained models go here. They are **not in the repository**: each dent model is about 20 MB.

## Adding a model

Copy the `.pt` file into this folder and restart the server. It then appears in the app's model list.

The app loads `NEW.pt` by default if it exists. Otherwise it looks for a few known names, then uses the first model it finds.

## Expected files

| File | Required | Purpose |
|---|---|---|
| `<name>.pt` | yes, at least one | Dent detection (YOLO26s, one class, 1024 px) |
| `<name>.json` | no | Model card produced by the notebook: recommended threshold and scores |
| `<name>.mlpackage` | no | CoreML export, used for the live camera on Mac |
| `car_parts_seg.pt` | no | Body part segmentation (33 classes). Without it, the affected part is not shown |
| `sam/mobile_sam.pt` | no | Assisted segmentation in the studio, downloaded automatically if missing |

## Benchmark results

`benchmark_results.json` is published. It holds the scores of each model and is filled in by `scripts/benchmark_models.py` or by the Benchmark tab. A readable version is in [docs/EVOLUTION.md](../../docs/EVOLUTION.md).
