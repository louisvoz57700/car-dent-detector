# dataset

Training photos and annotations. **Nothing is published here** except this README: neither the photos nor the annotations, which contain the original file names.

## Expected layout

```text
dataset/
├── raw_images/        photos added through the studio
├── raw_labels/        annotations, one .txt per photo, same name
├── zenodo/            external dataset: images/ and labels/
├── hail_damage/       external dataset: images/ and labels/
├── hard_negatives/    dent-free photos that fool the model
├── export_colab/      generated training zip
└── metadata_*.json    origin, lighting and review status of the photos
```

The main folders are created the first time the server starts. The easiest way to add photos is through the studio at <http://localhost:8000/studio>.

## Annotation format

YOLO format: one line per dent, with values between 0 and 1.

```text
0 center_x center_y width height
```

The class is always `0` (dent). A photo whose `.txt` file is **empty or missing** is exported as a dent-free photo. The studio creates an empty file for every photo it imports, so annotate new photos before exporting.

## Current content

| Source | Photos | Used for training |
|---|---:|---|
| Studio photos: personal photos, video frames, images found online | 910 | yes |
| Minor Dents Detection Dataset (Zenodo) | 1,249 | not by default |
| Hail Damage (Roboflow) | 245 | not by default |

Sources are selected in the studio before exporting. The export also removes near-duplicates, which leaves 891 training photos as of 13 December 2026. The full breakdown is in the [main README](../README.md#dataset).

## External dataset credits

- **Minor Dents Detection Dataset for Car Body Panels**, M. D. Z. Baig, 2025, [doi:10.5281/zenodo.16654735](https://doi.org/10.5281/zenodo.16654735). Presented in the paper [arXiv:2508.15431](https://arxiv.org/abs/2508.15431).
- **Hail Damage**, Roboflow Universe, [alexaholly/hail-damage-anbzr](https://universe.roboflow.com/alexaholly/hail-damage-anbzr). The original outlines were converted to boxes.

These datasets are not redistributed here. See their pages for downloads and terms of use.
