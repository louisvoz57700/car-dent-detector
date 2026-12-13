# backend

The project's server: a FastAPI API that detects and measures dents, and serves the two web interfaces (app and studio).

| Item | Purpose |
|---|---|
| [app/](app/README.md) | Server code and web interfaces |
| [models/](models/README.md) | Trained models (not published) and benchmark results |
| [storage/](storage/README.md) | Files produced by analyses (not published) |
| [requirements.txt](requirements.txt) | Python dependencies |

## Starting the server

From the **repository root** (not from `backend/`):

```bash
pip install -r backend/requirements.txt
uvicorn backend.app.main:app --port 8000
```

On first start, the MobileSAM segmentation model (about 40 MB) is downloaded automatically if it is not already in `backend/models/sam/`.

To open the app from another device on the local network, add `--host 0.0.0.0`. Every device on that network will then be able to modify the studio's photos, since there is no authentication.
