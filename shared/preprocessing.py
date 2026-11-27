"""Exact MRI image preprocessing pipeline shared between training and inference.

Reuses the exact full_preprocess() logic from the reference notebook so that
training and production inference remain 100% compatible.
"""
from typing import Tuple, Dict
import cv2
import numpy as np
from shared.config import IMG_SIZE


def decode_image_bytes(image_bytes: bytes) -> np.ndarray:
    """Decode uploaded image bytes (JPG/JPEG/PNG) into an OpenCV BGR array."""
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Unable to decode image. Please upload a valid JPG, JPEG, or PNG MRI scan.")
    return bgr


def full_preprocess(image_bgr: np.ndarray, target_size: Tuple[int, int] = IMG_SIZE) -> np.ndarray:
    """Exact preprocessing pipeline used during model training:
      1. Resize to (128, 128) using cv2.INTER_AREA
      2. Convert BGR to Grayscale
      3. Median filter (ksize=3) to suppress salt-and-pepper noise
      4. CLAHE histogram equalization (clipLimit=2.0, tileGridSize=(8, 8))
      5. Gaussian blur (3x3) for light smoothing
      6. Normalize pixel intensities to [0.0, 1.0] float32

    Returns:
        np.ndarray of shape (128, 128, 1), dtype float32.
    """
    img = cv2.resize(image_bgr, target_size, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    denoised = cv2.medianBlur(gray, 3)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    equalized = clahe.apply(denoised)
    smoothed = cv2.GaussianBlur(equalized, (3, 3), 0)
    normalized = smoothed.astype(np.float32) / 255.0
    return normalized[..., np.newaxis]


def preprocess_for_inference(image_bytes: bytes) -> Tuple[np.ndarray, Dict[str, int]]:
    """Decode uploaded bytes and return (batch_tensor (1,128,128,1), original_dimensions)."""
    bgr = decode_image_bytes(image_bytes)
    h, w = bgr.shape[:2]
    tensor = full_preprocess(bgr, target_size=IMG_SIZE)
    batch = np.expand_dims(tensor, axis=0)
    return batch, {"width": int(w), "height": int(h)}
