"""Checkpoint & Epoch Persistence Manager.

Maintains the exact directory layout per model:
  models/<model_key>/
      checkpoints/
          epoch_01.keras
          epoch_01_state.json
          ...
      best_model/
          model.keras
      training_history.json
      config.json

Supports seamless resume-from-checkpoint (e.g., models/mobilenetv2/checkpoints/epoch_20)
preserving model weights, Adam optimizer state, epoch index, training/validation history,
and best validation score without restarting from epoch 1.
"""
import json
import re
from pathlib import Path
from typing import Dict, Any, Optional, Tuple
import tensorflow as tf
from shared.config import CLASS_NAMES, IMG_SIZE, MODEL_REGISTRY


def get_model_dirs(models_root: Path, model_key: str) -> Dict[str, Path]:
    base = models_root / model_key
    ckpt_dir = base / "checkpoints"
    best_dir = base / "best_model"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_dir.mkdir(parents=True, exist_ok=True)
    return {
        "base": base,
        "checkpoints": ckpt_dir,
        "best_model_dir": best_dir,
        "best_model_file": best_dir / "model.keras",
        "history_file": base / "training_history.json",
        "config_file": base / "config.json",
    }


def save_model_config(dirs: Dict[str, Path], model_key: str, extra: Optional[Dict[str, Any]] = None) -> None:
    cfg = {
        "model_key": model_key,
        "display_name": MODEL_REGISTRY[model_key]["display_name"],
        "class_names": CLASS_NAMES,
        "image_size": list(IMG_SIZE),
        "channels": 1,
        "preprocessing": {
            "resize": list(IMG_SIZE),
            "grayscale": True,
            "median_blur_ksize": 3,
            "clahe_clip_limit": 2.0,
            "clahe_tile_grid": [8, 8],
            "gaussian_blur_ksize": 3,
            "normalize_range": [0.0, 1.0],
        },
    }
    if extra:
        cfg.update(extra)
    with open(dirs["config_file"], "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)


def load_history(history_file: Path) -> Dict[str, list]:
    if history_file.exists():
        with open(history_file, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"accuracy": [], "val_accuracy": [], "loss": [], "val_loss": [], "learning_rate": []}


def find_latest_checkpoint(ckpt_dir: Path) -> Optional[Tuple[int, Path]]:
    """Return (epoch_number, checkpoint_path) for the highest saved epoch."""
    best_epoch = -1
    best_path = None
    for p in ckpt_dir.glob("epoch_*.keras"):
        m = re.match(r"epoch_(\d+)\.keras$", p.name)
        if m:
            ep = int(m.group(1))
            if ep > best_epoch:
                best_epoch = ep
                best_path = p
    return (best_epoch, best_path) if best_path else None


def resolve_resume_checkpoint(
    models_root: Path,
    model_key: str,
    resume_path: Optional[str] = None,
    resume_latest: bool = False,
) -> Tuple[Optional[tf.keras.Model], int, Dict[str, list], float]:
    """Load model + optimizer state + training history from a checkpoint path.

    Accepts either:
      - Exact file path: models/mobilenetv2/checkpoints/epoch_20.keras
      - Prefix path:     models/mobilenetv2/checkpoints/epoch_20
      - --resume-latest flag to auto-pick the highest saved epoch.

    Returns:
      (loaded_model_or_None, initial_epoch, history_dict, best_val_loss)
    """
    dirs = get_model_dirs(models_root, model_key)
    history = load_history(dirs["history_file"])
    best_val_loss = min(history["val_loss"]) if history.get("val_loss") else float("inf")

    ckpt_file: Optional[Path] = None
    epoch_num = 0

    if resume_path:
        candidate = Path(resume_path)
        if not candidate.suffix:
            candidate = candidate.with_suffix(".keras")
        if not candidate.exists():
            raise FileNotFoundError(f"Checkpoint not found: {candidate}")
        ckpt_file = candidate
        m = re.search(r"epoch_(\d+)", ckpt_file.stem)
        if m:
            epoch_num = int(m.group(1))
        state_file = ckpt_file.with_name(f"{ckpt_file.stem}_state.json")
        if state_file.exists():
            state = json.loads(state_file.read_text(encoding="utf-8"))
            epoch_num = int(state.get("epoch", epoch_num))
            best_val_loss = float(state.get("best_val_loss", best_val_loss))
    elif resume_latest:
        latest = find_latest_checkpoint(dirs["checkpoints"])
        if latest:
            epoch_num, ckpt_file = latest
            state_file = ckpt_file.with_name(f"{ckpt_file.stem}_state.json")
            if state_file.exists():
                state = json.loads(state_file.read_text(encoding="utf-8"))
                best_val_loss = float(state.get("best_val_loss", best_val_loss))

    if ckpt_file is None:
        return None, 0, history, best_val_loss

    # Keras 3 .keras archive restores BOTH model weights AND optimizer state
    model = tf.keras.models.load_model(str(ckpt_file), compile=True)
    # Trim history to epoch_num in case a later failed run appended entries
    for k in list(history.keys()):
        if isinstance(history[k], list) and len(history[k]) > epoch_num:
            history[k] = history[k][:epoch_num]

    return model, epoch_num, history, best_val_loss


class PersistentEpochCheckpointCallback(tf.keras.callbacks.Callback):
    """Saves full epoch checkpoint (.keras with optimizer state), JSON state,
    rolling training_history.json, and best_model/model.keras after every epoch."""

    def __init__(
        self,
        dirs: Dict[str, Path],
        history: Dict[str, list],
        best_val_loss: float = float("inf"),
    ):
        super().__init__()
        self.dirs = dirs
        self.history = history
        self.best_val_loss = best_val_loss

    def on_epoch_end(self, epoch: int, logs: Optional[Dict[str, float]] = None) -> None:
        logs = logs or {}
        ep_num = epoch + 1  # 1-indexed human-readable epoch

        acc = float(logs.get("accuracy", 0.0))
        val_acc = float(logs.get("val_accuracy", 0.0))
        loss = float(logs.get("loss", 0.0))
        val_loss = float(logs.get("val_loss", float("inf")))
        lr = float(tf.keras.backend.get_value(self.model.optimizer.learning_rate))

        self.history.setdefault("accuracy", []).append(round(acc, 4))
        self.history.setdefault("val_accuracy", []).append(round(val_acc, 4))
        self.history.setdefault("loss", []).append(round(loss, 4))
        self.history.setdefault("val_loss", []).append(round(val_loss, 4))
        self.history.setdefault("learning_rate", []).append(lr)

        # Save per-epoch checkpoint (includes weights + optimizer state)
        ckpt_path = self.dirs["checkpoints"] / f"epoch_{ep_num:02d}.keras"
        self.model.save(str(ckpt_path))

        # Update best model if validation loss improved
        improved = val_loss < self.best_val_loss
        if improved:
            self.best_val_loss = val_loss
            self.model.save(str(self.dirs["best_model_file"]))

        state = {
            "epoch": ep_num,
            "accuracy": acc,
            "val_accuracy": val_acc,
            "loss": loss,
            "val_loss": val_loss,
            "learning_rate": lr,
            "best_val_loss": self.best_val_loss,
            "saved_as_best": improved,
        }
        state_path = self.dirs["checkpoints"] / f"epoch_{ep_num:02d}_state.json"
        state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
        self.dirs["history_file"].write_text(json.dumps(self.history, indent=2), encoding="utf-8")
        print(f"  [Checkpoint] Saved epoch {ep_num:02d} -> {ckpt_path.name} (best_val_loss={self.best_val_loss:.4f})")
