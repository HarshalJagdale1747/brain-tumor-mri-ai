"""Evaluate all trained models on the exact same test split and export evaluation_summary.json.

Computes real Accuracy, Macro & Weighted Precision, Recall, F1, F2, ROC-AUC (Macro OVR),
Sensitivity, Specificity, 4x4 Confusion Matrix, parameter count, and inference latency.
Dynamically determines the best performing model from actual metrics (never hardcoded).
"""
import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from shared.config import ARTIFACTS_DIR, CLASS_NAMES, CLASS_DISPLAY_NAMES, IMG_SIZE, MODEL_REGISTRY, MODELS_DIR
from training.train import load_split
from training.checkpoint_manager import get_model_dirs, load_history


def compute_specificity_per_class(cm: np.ndarray) -> np.ndarray:
    total = cm.sum()
    specs = []
    for i in range(cm.shape[0]):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        tn = total - tp - fp - fn
        specs.append(float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0)
    return np.array(specs, dtype=np.float64)


def evaluate_model(model_key: str, model_file: Path, X_test: np.ndarray, y_test: np.ndarray, dirs: Dict[str, Path]) -> Dict[str, Any]:
    tf.keras.backend.clear_session()
    model = tf.keras.models.load_model(str(model_file), compile=False)

    probs = model.predict(X_test, batch_size=32, verbose=0)
    preds = np.argmax(probs, axis=1)
    cm = confusion_matrix(y_test, preds, labels=np.arange(len(CLASS_NAMES)))
    specs = compute_specificity_per_class(cm)
    supports = cm.sum(axis=1).astype(np.float64)
    weights = supports / supports.sum()

    # Warm-up + latency benchmark
    for i in range(min(5, len(X_test))):
        model.predict(X_test[i : i + 1], verbose=0)
    n_bench = min(50, len(X_test))
    t0 = time.perf_counter()
    for i in range(n_bench):
        model.predict(X_test[i : i + 1], verbose=0)
    latency_ms = round(((time.perf_counter() - t0) * 1000.0) / n_bench, 2)

    try:
        roc_macro = round(float(roc_auc_score(y_test, probs, multi_class="ovr", average="macro")), 4)
        roc_weighted = round(float(roc_auc_score(y_test, probs, multi_class="ovr", average="weighted")), 4)
    except ValueError:
        roc_macro, roc_weighted = None, None

    per_class = []
    for i, cls in enumerate(CLASS_NAMES):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float(2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f2 = float(5 * prec * rec / (4 * prec + rec)) if (4 * prec + rec) > 0 else 0.0
        per_class.append({
            "class": cls,
            "display_name": CLASS_DISPLAY_NAMES[cls],
            "support": int(supports[i]),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "sensitivity": round(rec, 4),
            "specificity": round(float(specs[i]), 4),
            "f1": round(f1, 4),
            "f2": round(f2, 4),
        })

    macro_metrics = {
        "accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "precision": round(float(precision_score(y_test, preds, average="macro", zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, preds, average="macro", zero_division=0)), 4),
        "sensitivity": round(float(recall_score(y_test, preds, average="macro", zero_division=0)), 4),
        "specificity": round(float(np.mean(specs)), 4),
        "f1": round(float(f1_score(y_test, preds, average="macro", zero_division=0)), 4),
        "f2": round(float(fbeta_score(y_test, preds, beta=2, average="macro", zero_division=0)), 4),
        "roc_auc": roc_macro,
    }
    weighted_metrics = {
        "accuracy": macro_metrics["accuracy"],
        "precision": round(float(precision_score(y_test, preds, average="weighted", zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, preds, average="weighted", zero_division=0)), 4),
        "sensitivity": round(float(recall_score(y_test, preds, average="weighted", zero_division=0)), 4),
        "specificity": round(float(np.sum(specs * weights)), 4),
        "f1": round(float(f1_score(y_test, preds, average="weighted", zero_division=0)), 4),
        "f2": round(float(fbeta_score(y_test, preds, beta=2, average="weighted", zero_division=0)), 4),
        "roc_auc": roc_weighted,
    }

    history = load_history(dirs["history_file"])
    cfg = json.loads(dirs["config_file"].read_text(encoding="utf-8")) if dirs["config_file"].exists() else {}

    return {
        "key": model_key,
        "display_name": MODEL_REGISTRY[model_key]["display_name"],
        "status": "evaluated",
        "parameters_m": round(model.count_params() / 1e6, 4),
        "latency_ms": latency_ms,
        "metrics": {"macro": macro_metrics, "weighted": weighted_metrics},
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "history": history,
        "hyperparameters": {
            "epochs": len(history.get("accuracy", [])) or cfg.get("target_epochs", 10),
            "batch_size": cfg.get("batch_size", 32),
            "learning_rate": cfg.get("initial_learning_rate", 0.001),
            "optimizer": cfg.get("optimizer", "Adam"),
            "image_size": f"{IMG_SIZE[0]}x{IMG_SIZE[1]}x1",
            "training_time_min": cfg.get("last_session_minutes"),
        },
    }


def select_best_model(models_dict: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Dynamically select the best evaluated model by Macro F1-Score, then Accuracy."""
    evaluated = [m for m in models_dict.values() if m.get("status") == "evaluated" and m.get("metrics")]
    if not evaluated:
        return {"key": None, "display_name": None, "reason": "No models have been evaluated yet."}
    ranked = sorted(
        evaluated,
        key=lambda m: (m["metrics"]["macro"]["f1"], m["metrics"]["macro"]["accuracy"]),
        reverse=True,
    )
    best = ranked[0]
    m = best["metrics"]["macro"]
    reason = (
        f"{best['display_name']} is the best performing model based on the evaluated test metrics, "
        f"achieving {m['accuracy']*100:.2f}% test accuracy, {m['f1']*100:.2f}% Macro F1-score, "
        f"{m['f2']*100:.2f}% Macro F2-score, and {m['precision']*100:.2f}% Macro Precision "
        f"with {best['parameters_m']:.2f}M parameters."
    )
    return {
        "key": best["key"],
        "display_name": best["display_name"],
        "selection_criterion": "Highest Macro F1-Score (tie-breaker: Test Accuracy)",
        "reason": reason,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained models and export evaluation_summary.json.")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--output", type=Path, default=ARTIFACTS_DIR / "evaluation_summary.json")
    args = parser.parse_args()

    X_test, y_test = load_split(args.dataset_dir, "test")
    models_out: Dict[str, Any] = {}

    for key, meta in MODEL_REGISTRY.items():
        dirs = get_model_dirs(args.models_dir, key)
        best_file = dirs["best_model_file"]
        if best_file.exists():
            print(f"Evaluating {meta['display_name']} from {best_file}...")
            models_out[key] = evaluate_model(key, best_file, X_test, y_test, dirs)
        else:
            print(f"Skipping {meta['display_name']} (not yet trained: {best_file} missing)")
            models_out[key] = {
                "key": key,
                "display_name": meta["display_name"],
                "status": "pending_training",
                "parameters_m": None,
                "latency_ms": None,
                "metrics": None,
                "per_class": [],
                "confusion_matrix": None,
                "history": load_history(dirs["history_file"]),
                "hyperparameters": {
                    "epochs": 0, "batch_size": 32, "learning_rate": 0.001,
                    "optimizer": "Adam", "image_size": f"{IMG_SIZE[0]}x{IMG_SIZE[1]}x1",
                    "training_time_min": None,
                },
            }

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "source": "masoudnickparvar/brain-tumor-mri-dataset (Kaggle)",
            "total_images": 7200,
            "train_images": 4760,
            "val_images": 840,
            "test_images": int(len(X_test)),
            "num_classes": len(CLASS_NAMES),
            "classes": CLASS_NAMES,
            "class_display_names": CLASS_DISPLAY_NAMES,
        },
        "best_model": select_best_model(models_out),
        "models": models_out,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved evaluation summary -> {args.output}")
    print("Best model:", summary["best_model"]["display_name"])


if __name__ == "__main__":
    main()
