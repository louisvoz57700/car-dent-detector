# notebooks

`google_colab_sheet.ipynb` trains the dent detector on Google Colab with a T4 GPU. The comments and messages inside the notebook are in French.

## Setup

1. Build the training zip with the studio or with [`scripts/export_for_colab.py`](../scripts/README.md).
2. Open the notebook in Colab and choose **Runtime → Change runtime type → T4 GPU**.
3. Give it access to the zip in one of three ways:
   - drop it into Colab's Files panel;
   - mount Google Drive, if the zip is in `YOLO_Dataset/`;
   - add the Drive file ID to Colab's **Secrets** (key icon) under the name `DATASET_FILE_ID`.
4. **Runtime → Run all**.

## Content

| Cell | Purpose |
|---|---|
| 1 | Fetches and checks the dataset |
| 2 | Installs Ultralytics and checks the GPU |
| 2b | Telegram notifications (optional) |
| 3 | Trains the model |
| 4 | Evaluates by photo type and dent size, and tunes the confidence threshold |
| 5 | Try it on your own photos |
| 6 | Downloads the model, its model card and the CoreML export |

## Main settings

| Setting | Value |
|---|---|
| Starting model | `yolo26s.pt` |
| Resolution | 1024 px |
| Epochs | 120, with early stopping after 50 without improvement |
| Batch size | 16 (use 8 if memory runs out) |
| Optimizer | AdamW, learning rate 0.0005 |

Colour changes and image distortions are deliberately mild: a dent is read in the reflections, and heavily altered images erase that information.

## Secrets

No credentials are stored in the notebook. Everything goes through Colab's **Secrets**.

| Secret | Purpose |
|---|---|
| `DATASET_FILE_ID` | Google Drive ID of the zip |
| `TELEGRAM_TOKEN`, `TELEGRAM_CHAT_ID` | Notifications (optional) |
| `TELEGRAM_TOPIC_ID` | Specific topic in a Telegram group (optional) |

Note: a zip shared with "anyone with the link" is open to whoever gets this ID. Do not publish it.
