# Industrial Safety Monitor

Streamlit dashboard for person-level PPE detection with a YOLO11s model.

## Supported dashboard checks

- Face guard
- Glasses
- Helmet
- Safety suit
- Safety vest

## Setup

1. Create and activate a Python virtual environment.
2. Install the dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

3. Put the trained model at `models/best.pt`.
4. Start the dashboard:

   ```powershell
   streamlit run dashboard/app.py
   ```

## Dataset layout

`data.yaml` expects the following local YOLO structure:

```text
dataset/yolo/
  images/train/
  images/val/
  labels/train/
  labels/val/
```

The dataset, model weights, caches, and training output are excluded from Git because they are large generated or private files. Keep them in local or cloud storage and add them after cloning.

## Classes

The trained model contains 17 classes, including `safety-suit` (15) and `safety-vest` (16).
