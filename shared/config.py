"""Shared configuration for both Training and Render Web Inference systems."""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Canonical sorted class names matching the training notebook exactly
CLASS_NAMES = ["glioma", "meningioma", "notumor", "pituitary"]

CLASS_DISPLAY_NAMES = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "notumor": "No Tumor",
    "pituitary": "Pituitary Tumor",
}

IMG_SIZE = (128, 128)
INPUT_SHAPE = (128, 128, 1)
NUM_CLASSES = len(CLASS_NAMES)
RANDOM_SEED = 42

MODEL_REGISTRY = {
    "custom_cnn": {
        "display_name": "Custom CNN",
        "filename": "Custom_CNN.keras",
        "type": "custom",
    },
    "mobilenetv2": {
        "display_name": "MobileNetV2",
        "filename": "MobileNetV2.keras",
        "type": "transfer",
        "keras_name": "MobileNetV2",
    },
    "efficientnetb0": {
        "display_name": "EfficientNetB0",
        "filename": "EfficientNetB0.keras",
        "type": "transfer",
        "keras_name": "EfficientNetB0",
    },
    "convnext_tiny": {
        "display_name": "ConvNeXt Tiny",
        "filename": "ConvNeXt-Tiny.keras",
        "type": "transfer",
        "keras_name": "ConvNeXt-Tiny",
    },
}

# Environment-variable driven model storage configuration (never hardcode credentials)
MODELS_DIR = Path(os.getenv("MODELS_DIR", str(PROJECT_ROOT / "models")))
ARTIFACTS_DIR = Path(os.getenv("ARTIFACTS_DIR", str(PROJECT_ROOT / "backend" / "artifacts")))
MODEL_STORAGE_PROVIDER = os.getenv("MODEL_STORAGE_PROVIDER", "local").lower()
MODEL_STORAGE_URL = os.getenv("MODEL_STORAGE_URL", "")
MODEL_VERSION = os.getenv("MODEL_VERSION", "v1")
MODEL_CHECKPOINT_PATH = os.getenv("MODEL_CHECKPOINT_PATH", "")
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "10"))
