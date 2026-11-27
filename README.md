# AI Based Brain Tumor Detection and Classification

Full-stack Deep Learning web application comparing **Custom CNN**, **MobileNetV2**, **EfficientNetB0**, and **ConvNeXt Tiny** on 4-class Brain MRI scans (**Glioma**, **Meningioma**, **Pituitary Tumor**, **No Tumor**).

## Architecture (Separated Training vs. Render Inference)
- `shared/`: Canonical class labels, config, and exact `full_preprocess()` pipeline (128×128 `INTER_AREA`, grayscale, median blur k=3, CLAHE 2.0/8×8, Gaussian blur 3×3, `[0,1]` float32) shared verbatim by both training and inference.
- `training/`: Offline/Colab training with per-epoch checkpoint persistence (`models/<model>/checkpoints/epoch_XX.keras`, `best_model/model.keras`, `training_history.json`, `config.json`) and `--resume` support.
- `backend/`: Lightweight FastAPI server designed for **Render Free Tier** (inference only, lazy single-model caching, external model downloads via `MODEL_STORAGE_URL`).
- `frontend/`: 9-page medical AI dashboard.

## 1. Resume / Run Training (Colab or Local GPU)
```bash
pip install -r training/requirements-train.txt
# Train or auto-resume all 4 models from latest epoch
python -m training.train --dataset-dir /path/to/dataset --models all --epochs 10 --resume-latest

# Resume a specific model from epoch 20 to epoch 30 (starts at epoch 21)
python -m training.train --dataset-dir /path/to/dataset --models mobilenetv2 \
  --epochs 30 --resume models/mobilenetv2/checkpoints/epoch_20

# Evaluate all trained models and regenerate backend/artifacts/evaluation_summary.json
python -m training.evaluate --dataset-dir /path/to/dataset --output backend/artifacts/evaluation_summary.json
```

## 2. Run Web Application Locally
```bash
pip install -r backend/requirements.txt
uvicorn backend.main:app --reload --port 8000
```
Open `http://localhost:8000`.

## 3. Deploy to Render (Free Tier)
1. Push this repo (WITHOUT large `.keras` files or dataset folders) to GitHub.
2. Upload trained `best_model/model.keras` files to Google Drive, Hugging Face, or GitHub Releases.
3. Create a Render Web Service from `render.yaml` and set `MODEL_STORAGE_PROVIDER` and `MODEL_STORAGE_URL` in Render Environment Variables.
