# backend/app

Server code. The entry point is `main.py`.

## Modules

| File | Purpose |
|---|---|
| `main.py` | FastAPI application: web pages and photo analysis |
| `detector.py` | Loads YOLO26s models, runs detection, reads ArUco tags, draws annotated images |
| `measure.py` | Converts a box to millimetres using the nearest tag |
| `car_parts.py` | Segments body parts and assigns each dent to one of them |
| `video_tracker.py` | Converts videos to 30 fps, tracks dents, renders the annotated video |
| `video_scene.py` | Merges dents seen several times, votes on the body part |
| `panorama.py` | Rebuilds the filmed panel as a single image |
| `video_routes.py` | Video and live camera routes |
| `studio.py` | Studio routes: photos, annotations, duplicates, quality, export, video import |
| `benchmark_routes.py` | Starts the benchmark and reads its results |
| `model_registry.py` | Recommended threshold and scores of each model |
| `schemas.py` | API response formats |
| `dent_tracker_botsort.yaml` | Video tracking settings (BoT-SORT, compensates for camera motion) |
| `dent_tracker.yaml` | Previous ByteTrack settings, kept for comparison |
| `templates/index.html` | App: photos, video, live camera, benchmark |
| `templates/studio.html` | Annotation studio |

## Main routes

The full list is at <http://localhost:8000/docs> while the server is running.

| Method | Route | Purpose |
|---|---|---|
| `POST` | `/api/v1/analyze` | Analyse one photo |
| `POST` | `/api/v1/analyze-batch` | Analyse several photos |
| `GET` | `/api/v1/analyses/{analysis_id}/annotated.jpg` | Annotated image of an analysis |
| `GET` | `/api/v1/models` | Available models and their scores |
| `POST` | `/api/v1/video/upload` | Upload a video |
| `GET` | `/api/v1/video/stream/{session_id}` | Follow the video analysis live |
| `POST` | `/api/v1/benchmark/start` | Start the benchmark |
| `GET` | `/health` | Server and model status |

Example:

```bash
curl -F "image=@my_photo.jpg" http://localhost:8000/api/v1/analyze
```

Each returned dent has its position, its confidence and, if an ArUco tag is visible, `real_size_mm`. The `measure_reliable` field is `false` when the dent is too far from the tag for an accurate measurement.

> [!CAUTION]
> Some of the studio's `GET` routes have side effects: `/api/v1/studio/export-colab` and `/api/v1/studio/export-colab/progress` run a full export and replace the previous zip, including the copy on Google Drive if it is synced. Do not call them as a test.

## How size is computed

1. The four corners of the tag, whose real size is known (30 mm), give the transformation between the image and the plane of the panel.
2. The corners of the dent's box are projected onto that plane, which corrects the perspective.
3. The diameter is the longest resulting side.
4. The measurement is considered reliable if the dent is within 4 tag widths, about 12 cm. In simulation, the error stays under 7% at that distance and grows to 10–30% beyond it.
