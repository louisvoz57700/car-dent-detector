# jeux_de_test (test sets)

Holds the **benchmark**: hand-picked photos that the model never learns from. They serve as the validation set during training, then to compare models. There is no separate test set at the moment. The photos are not published.

```text
jeux_de_test/
└── dataset_benchmark/
    ├── images/val/    photos
    └── labels/val/    annotations, one .txt per photo
```

## Rules

1. **Never in training.** The export automatically leaves out any photo identical to a benchmark photo.
2. **Annotate by hand.** If a model pre-fills the annotations, it is then graded on its own answers and its score is inflated.
3. **Vary the photos**: hail, single dents, large deformations, with and without a lamp, several body colours.
4. **Include undamaged car bodies**, with an empty `.txt`, to count false alarms. A photo without a `.txt` is considered not annotated and is skipped.
5. **Aim for 30 to 50 photos.** Below that, a gap of a few points between two models means nothing.

## Current state

As of 13 December 2026, the benchmark has 27 photos and 392 dents. About 70% of the boxes were pre-filled by the model `NEW.pt`, and there is no photo of an undamaged car body yet. Rules 2, 4 and 5 are therefore not met, and the scores should be read as a trend. Rebuilding it is the project's next step.

## Usage

Photos are added and annotated in the studio (Benchmark folder). Run the evaluation from the app's Benchmark tab, or with:

```bash
python scripts/benchmark_models.py
```
