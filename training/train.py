"""Standalone Training & Checkpoint-Resume CLI (run locally or on Google Colab, NEVER on Render).

Examples:
  # Train all 4 models for 10 epochs (auto-resuming if checkpoints already exist)
  python -m training.train --dataset-dir /content/dataset --models all --epochs 10 --resume-latest

  # Resume MobileNetV2 from epoch 20 to epoch 30 (continues from epoch 21, never restarts epoch 1)
  python -m training.train --dataset-dir /content/dataset --models mobilenetv2 \
      --epochs 30 --resume models/mobilenetv2/checkpoints/epoch_20
"""
import argparse
import time
from pathlib import Path
from typing import Tuple
import cv2
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

from shared.config import CLASS_NAMES, IMG_SIZE, MODEL_REGISTRY, MODELS_DIR, RANDOM_SEED
from shared.preprocessing import full_preprocess
from training.model_builders import build_model_by_key
from training.checkpoint_manager import (
    PersistentEpochCheckpointCallback,
    get_model_dirs,
    resolve_resume_checkpoint,
    save_model_config,
)


def load_split(dataset_dir: Path, split: str) -> Tuple[np.ndarray, np.ndarray]:
    """Load and preprocess all images for 'train' or 'test' split using exact full_preprocess."""
    X, y = [], []
    split_dir = dataset_dir / split
    for idx, cls_name in enumerate(CLASS_NAMES):
        cls_dir = split_dir / cls_name
        if not cls_dir.exists():
            raise FileNotFoundError(f"Expected class directory not found: {cls_dir}")
        imgs = (
            list(cls_dir.glob("*.jpg"))
            + list(cls_dir.glob("*.jpeg"))
            + list(cls_dir.glob("*.png"))
        )
        for p in sorted(imgs):
            bgr = cv2.imread(str(p))
            if bgr is None:
                continue
            X.append(full_preprocess(bgr, target_size=IMG_SIZE))
            y.append(idx)
        print(f"  [{split}] {cls_name}: {len(imgs)} images")
    return np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.int32)


def train_single_model(
    model_key: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    models_root: Path,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    resume_path: str = "",
    resume_latest: bool = False,
) -> None:
    print("\n" + "=" * 64)
    print(f"MODEL: {MODEL_REGISTRY[model_key]['display_name']} ({model_key})")
    print("=" * 64)

    tf.keras.backend.clear_session()
    dirs = get_model_dirs(models_root, model_key)

    loaded_model, initial_epoch, history, best_val_loss = resolve_resume_checkpoint(
        models_root=models_root,
        model_key=model_key,
        resume_path=resume_path or None,
        resume_latest=resume_latest,
    )

    if loaded_model is not None:
        model = loaded_model
        print(f"Resumed from epoch {initial_epoch}. Continuing from epoch {initial_epoch + 1} -> {epochs}.")
    else:
        model = build_model_by_key(model_key, learning_rate=learning_rate)
        print(f"Starting fresh training from epoch 1 -> {epochs}.")

    if initial_epoch >= epochs:
        print(f"Model already trained through epoch {initial_epoch} (target={epochs}). Skipping.")
        return

    save_model_config(
        dirs,
        model_key,
        extra={
            "optimizer": "Adam",
            "initial_learning_rate": learning_rate,
            "batch_size": batch_size,
            "target_epochs": epochs,
            "dataset_train_samples": int(len(X_train)),
            "dataset_val_samples": int(len(X_val)),
            "parameters_m": round(model.count_params() / 1e6, 4),
        },
    )

    cb_list = [
        PersistentEpochCheckpointCallback(dirs=dirs, history=history, best_val_loss=best_val_loss),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=4, restore_best_weights=True, verbose=1
        ),
    ]

    t0 = time.perf_counter()
    model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        initial_epoch=initial_epoch,
        epochs=epochs,
        batch_size=batch_size,
        callbacks=cb_list,
        verbose=1,
    )
    elapsed_min = round((time.perf_counter() - t0) / 60.0, 2)
    save_model_config(
        dirs,
        model_key,
        extra={
            "optimizer": "Adam",
            "initial_learning_rate": learning_rate,
            "batch_size": batch_size,
            "completed_epochs": len(history.get("accuracy", [])),
            "last_session_minutes": elapsed_min,
            "best_val_loss": round(min(history["val_loss"]), 4) if history.get("val_loss") else None,
            "parameters_m": round(model.count_params() / 1e6, 4),
        },
    )
    print(f"Completed {model_key} in {elapsed_min} min. Best model: {dirs['best_model_file']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train or resume Brain Tumor MRI models with epoch checkpoints.")
    parser.add_argument("--dataset-dir", type=Path, required=True, help="Root folder containing train/ and test/ subfolders.")
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR, help="Directory to store models/checkpoints.")
    parser.add_argument("--models", nargs="+", default=["all"], help="Model keys (custom_cnn mobilenetv2 efficientnetb0 convnext_tiny) or 'all'.")
    parser.add_argument("--epochs", type=int, default=10, help="Total target epochs.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--resume", type=str, default="", help="Specific checkpoint path, e.g. models/mobilenetv2/checkpoints/epoch_20")
    parser.add_argument("--resume-latest", action="store_true", help="Automatically resume from the latest saved epoch per model.")
    args = parser.parse_args()

    selected = list(MODEL_REGISTRY.keys()) if "all" in args.models else args.models
    if args.resume and len(selected) > 1:
        raise ValueError("--resume can only be used when training a single model.")

    print("Loading dataset with exact notebook split (85/15 stratified, seed=42)...")
    X_train_full, y_train_full = load_split(args.dataset_dir, "train")
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.15, random_state=RANDOM_SEED, stratify=y_train_full
    )
    print(f"Train: {X_train.shape} | Val: {X_val.shape}")

    for key in selected:
        train_single_model(
            model_key=key,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            models_root=args.models_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            resume_path=args.resume,
            resume_latest=args.resume_latest,
        )


if __name__ == "__main__":
    main()
