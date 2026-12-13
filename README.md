<p align="center">
  <img src="docs/banner.svg" alt="DentContext AI: find the dents on a car body and measure them in millimetres" width="100%">
</p>

# DentContext AI

**A car-body dent detector that estimates dent size using an ArUco tag.**

Take a photo or a video of a door, a fender or a hood, and the model draws a box around each dent. If a small printed 30 mm tag is placed next to them, the app also gives the diameter of each dent in millimetres.

[Screenshots](#screenshots) · [Progress](#progress) · [How it works](#how-it-works) · [Dataset](#dataset) · [Installation](#installation) · [Measuring a dent](#measuring-a-dent) · [Training your own model](#training-your-own-model) · [Repository layout](#repository-layout)

## What it does

| | |
|---|---|
| **Photo** | Detects dents on one or several photos, names the body part they are on, and can compare two models on the same image. |
| **Real size** | Computes the diameter in mm from a 30 mm ArUco tag, and flags approximate measurements. |
| **Video** | Tracks each dent from frame to frame so it is not counted twice, and builds a panorama of the filmed panel. |
| **Live camera** | Runs detection continuously on the computer's webcam. |
| **Studio** | Photo annotation with AI pre-detection and SAM segmentation, duplicate search, quality checks, training export. |
| **Benchmark** | Compares all models on the same photos, which are never used for training. |

The app interface, the code comments and a few folder names are in French.

## Screenshots

**Photo analysis.** Each dent gets a box, a confidence score and a diameter in millimetres, calibrated here by the ArUco tag on the hood.

![Photo analysis: two dents found on a hood, measured at 19.3 and 23 mm](docs/screenshots/photo-analysis.webp)

**Model comparison.** Two models on the same photo. Green boxes are dents found by both, red ones by the second model only.

![Model comparison: one model finds 2 dents, the other finds 5](docs/screenshots/model-comparison.webp)

**Annotation studio.** Photos are sorted by origin and lighting. Boxes are drawn by hand, with SAM, or pre-filled by the detector.

![Annotation studio: a door under a repair lamp, with one annotated dent](docs/screenshots/annotation-studio.webp)

**Benchmark.** All models are scored on the same photos. Read this table with care: the first place of `NEW.pt` is biased, as explained in [Results](#results).

![Benchmark: table of models sorted by F1 score](docs/screenshots/benchmark.webp)

The photos shown are personal ones from the training set, so these screenshots illustrate the interface, not the accuracy of the models.

## Progress

Personal project, under development since autumn 2026.

**Done**

- [x] Detection on single photos, batches, videos and live camera
- [x] Measurement in millimetres with an ArUco tag, including perspective correction
- [x] Video tracking and panorama, with dent re-identification
- [x] Body part recognition (33 classes: hood, doors, fenders and more)
- [x] Annotation studio: about 900 photos prepared ([composition](#dataset)), plus 1,500 from two public datasets
- [x] Training on Google Colab and model history
- [x] Light patterns to project on the panel to make dents stand out

**In progress**

- [ ] Rebuild a reliable benchmark: 30 to 50 varied photos, annotated entirely by hand

**To do**

- [ ] Check ArUco sizes against real caliper measurements
- [ ] Improve detection of large deformations, which are found less often than small dents
- [ ] Miss fewer dents without adding false alarms on reflections

### Results

The cleanest measurement so far comes from the model `17-11-26_16h00.pt`, tested on 83 photos set aside before it was trained. They contain 197 dents in total, and 20 of the photos have no dent at all:

| Precision | Recall | F1 | AP50 | False alarms on dent-free photos |
|---:|---:|---:|---:|---:|
| 0.87 | 0.55 | 0.67 | 0.61 | 0 |

**In plain terms**: when it reports a dent, it is right almost 9 times out of 10, but it still misses nearly half of them. The confidence threshold was tuned on these same photos, which slightly favours these numbers.

<p align="center"><img src="docs/evolution_score.svg" alt="F1 and AP50 of the models on the benchmark, from 6 to 17 November 2026" width="720"></p>

This chart uses the current benchmark (27 photos, 392 dents as of 13 December 2026), which has two known flaws: it is small, and about 70% of its annotations were pre-filled by one of the tested models. Read it as a trend, not a ranking. Details for each model are in [docs/EVOLUTION.md](docs/EVOLUTION.md).

<!-- modele-actuel:debut -->
**Default model: `NEW.pt`** (trained on 2026-11-06 22:06). Benchmark score biased, so not shown here; recommended threshold 0.20. [Details and model history](docs/EVOLUTION.md)
<!-- modele-actuel:fin -->

## How it works

```mermaid
flowchart LR
    A[Photos and videos] --> B[Studio<br/>annotation]
    B --> C[Dataset<br/>export]
    C --> D[Google Colab<br/>YOLO26s training]
    D --> E[.pt model]
    E --> F[Benchmark<br/>comparison]
    E --> G[App<br/>photo, video, live]
    E -. pre-detection .-> B
    T[30 mm ArUco tag] --> G
```

The model is a **YOLO26s** trained on a single class, "dent", at 1024 px. Dents are small and often only visible through a distorted reflection, hence the high resolution.

## Dataset

Composition as of 13 December 2026:

| | Training | Validation | Test |
|---|---:|---:|---:|
| **Photos** | **891** | **27** | **none** |
| **Annotated dents** | **3,301** | **392** | |
| Photos with no dent | 166 | 0 | |
| Photos with 1 dent | 517 | 17 | |
| Photos with 2 to 15 dents | 162 | 4 | |
| Photos with more than 15 dents | 46 | 6 | |

- **Training**: 625 images found online, 203 frames taken from 66 videos and 63 personal photos. At least 383 were taken under a dent repair lamp and 252 in daylight; the others are not tagged. Near-duplicates are already removed from these counts.
- **Validation**: the hand-picked [benchmark](jeux_de_test/README.md). None of its photos are in the training set.
- **Test**: there is no separate test set at the moment. The benchmark plays both roles: it selects the best version of a model during training, sets its confidence threshold, then compares the models. Scores measured on it are therefore slightly optimistic.

The next model will be trained with this split. The current ones date from November and used earlier splits. The most recent one was tested on a separate set, the 83 photos in [Results](#results), which have since been moved to training.

The 1,500 photos from the two public datasets are not included in this table, because they are not used for training by default.

## Installation

Requires Python 3.12 or newer. The project is developed on an Apple Silicon Mac (GPU through Metal). The code also supports CUDA and CPU, but neither has been tested.

```bash
git clone https://github.com/louisvoz57700/car-dent-detector.git
cd car-dent-detector

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r backend/requirements.txt
```

**Add a model.** Trained weights are not included in the repository. Put a YOLO dent detection model (`.pt`) in `backend/models/`, for example one trained with [the notebook](notebooks/README.md). Without a model, the app opens but cannot detect anything.

**Start the app** from the repository root:

```bash
uvicorn backend.app.main:app --port 8000
```

| Address | Content |
|---|---|
| <http://localhost:8000> | App: photos, video, live camera, benchmark |
| <http://localhost:8000/studio> | Annotation studio |
| <http://localhost:8000/docs> | Interactive API documentation |

> [!WARNING]
> The app has **no accounts and no password**, and the studio can modify or delete photos. It is meant to run on your own machine. Do not expose it to the Internet.

## Measuring a dent

1. Print an ArUco tag from the `DICT_4X4_50` dictionary, ID 0, 1 or 2. The black square must be exactly **30 mm** wide, with a white margin around it. Check it with a ruler after printing.
2. Lay the tag **flat on the panel**, next to the dents.
3. Take the photo, with the tag and the dents both visible and in focus.

<details>
<summary>Generate a printable tag</summary>

```bash
python -c "
import cv2
d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
tag = cv2.aruco.generateImageMarker(d, 0, 600)
cv2.imwrite('tag_0.png', cv2.copyMakeBorder(tag, 120, 120, 120, 120, cv2.BORDER_CONSTANT, value=255))
"
```

The black square takes up 600 of the image's 840 pixels, so print the image **42 mm** wide to get a 30 mm square.
</details>

The four corners of the tag are used to correct the perspective, then to convert the box around the dent to millimetres. Two limits to keep in mind:

- **Distance to the tag matters.** Beyond about 12 cm, the panel is no longer flat enough for the calculation to hold, and the measurement is flagged as approximate.
- **It measures the box, not the dent itself.** The diameter shown is the longest side of the detection box. It has not been checked against real measurements yet.

## Training your own model

1. Add your photos in the studio and annotate them.
2. Pick 30 to 50 varied photos for the benchmark and annotate them **by hand**, without the AI pre-detection.
3. Export the dataset from the studio.
4. Open [the notebook](notebooks/README.md) in Google Colab and run all cells.
5. Put the resulting `.pt` in `backend/models/`, then run the benchmark.

## Repository layout

| Folder | Content |
|---|---|
| [backend/](backend/README.md) | FastAPI server, web interfaces, detection, measurement, video tracking |
| [scripts/](scripts/README.md) | Export, benchmark, duplicates, photo quality, model history |
| [notebooks/](notebooks/README.md) | Training on Google Colab |
| [dataset/](dataset/README.md) | Where training photos go, and their format (not published) |
| [jeux_de_test/](jeux_de_test/README.md) | Test sets: benchmark location and rules (photos not published) |
| [projection_motifs/](projection_motifs/README.md) | Light patterns to project on the panel |
| [docs/](docs/README.md) | Model history |
| [samples/](samples/README.md) | Demo photos for the interface (not published) |

## Photos and data

**The dataset is not published here**: no photo, no video. The only images are the four [screenshots](#screenshots) of the interface. The `.gitignore` blocks all other images and videos, as well as the annotations, which contain the original file names. Each affected folder keeps a README describing what it should contain.

Two external datasets were also converted to the project's format. They are described and credited in [dataset/README.md](dataset/README.md).

## License and credits

Released under the [AGPL-3.0](LICENSE) license. The project is built on [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), which uses the same license; Ultralytics also applies it to models trained with its tools. It also relies on [FastAPI](https://fastapi.tiangolo.com/), [OpenCV](https://opencv.org/), [PyTorch](https://pytorch.org/) and [MobileSAM](https://github.com/ChaoningZhang/MobileSAM).
