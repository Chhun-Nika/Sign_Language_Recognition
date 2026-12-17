"""Train the baseline CNN using only the train and validation manifest splits."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import tensorflow as tf

from .data.dataset import CLASS_NAMES, make_dataset, read_split_manifest
from .model import build_baseline_cnn, compile_classifier


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def class_weights(labels: list[int]) -> dict[int, float]:
    """Return balanced inverse-frequency weights for the integer A-Z labels."""
    counts = Counter(labels)
    expected = set(range(len(CLASS_NAMES)))
    if set(counts) != expected:
        raise ValueError(f"Training split is missing label IDs: {sorted(expected - set(counts))}")
    return {label: len(labels) / (len(CLASS_NAMES) * count) for label, count in counts.items()}


def save_history(history: tf.keras.callbacks.History, destination: Path) -> None:
    """Persist Keras history in a portable CSV file."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    metrics = history.history
    with destination.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=["epoch", *metrics])
        writer.writeheader()
        for index in range(len(metrics["loss"])):
            writer.writerow({"epoch": index + 1, **{name: values[index] for name, values in metrics.items()}})


def train_baseline(
    manifest_path: str | Path,
    checkpoint_path: str | Path,
    history_path: str | Path,
    summary_path: str | Path,
    *,
    batch_size: int = 64,
    epochs: int = 20,
    seed: int = 42,
    image_size: tuple[int, int] = (128, 128),
    learning_rate: float = 1e-3,
    patience: int = 4,
    augmentation_factors: tuple[float, float, float] = (0.05, 0.05, 0.10),
) -> dict[str, object]:
    """Train and select a checkpoint by highest validation accuracy.

    ``internal_test`` is deliberately never loaded in this function.
    """
    if batch_size <= 0 or epochs <= 0 or patience < 0:
        raise ValueError("batch_size and epochs must be positive; patience cannot be negative")

    manifest = Path(manifest_path).expanduser().resolve()
    checkpoint = Path(checkpoint_path).expanduser().resolve()
    history_file = Path(history_path).expanduser().resolve()
    summary_file = Path(summary_path).expanduser().resolve()
    if checkpoint.suffix != ".keras":
        raise ValueError("checkpoint_path must use the .keras format")

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except (AttributeError, tf.errors.UnimplementedError):
        pass

    _, train_labels = read_split_manifest(manifest, split="train")
    train_ds = make_dataset(manifest, split="train", batch_size=batch_size, image_size=image_size, seed=seed)
    validation_ds = make_dataset(manifest, split="validation", batch_size=batch_size, image_size=image_size, seed=seed)

    images, labels = next(iter(train_ds.take(1)))
    expected_shape = (batch_size, image_size[0], image_size[1], 3)
    if tuple(images.shape) != expected_shape or labels.dtype != tf.int32:
        raise ValueError(f"Unexpected training batch contract: images={images.shape}, labels={labels.dtype}")
    pixel_min = float(tf.reduce_min(images))
    pixel_max = float(tf.reduce_max(images))
    # Allow only negligible floating-point rounding around the expected range.
    if pixel_min < -1e-6 or pixel_max > 1.0 + 1e-6:
        raise ValueError("Training images must be normalized to [0, 1]")
    images = tf.clip_by_value(images, 0.0, 1.0)

    model = compile_classifier(
        build_baseline_cnn(
            input_shape=(image_size[0], image_size[1], 3),
            num_classes=len(CLASS_NAMES),
            augmentation_factors=augmentation_factors,
        ),
        learning_rate=learning_rate,
    )
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    history = model.fit(
        train_ds,
        validation_data=validation_ds,
        epochs=epochs,
        class_weight=class_weights(train_labels),
        callbacks=[
            tf.keras.callbacks.ModelCheckpoint(str(checkpoint), monitor="val_accuracy", mode="max", save_best_only=True, verbose=1),
            tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", mode="max", patience=patience, restore_best_weights=True, verbose=1),
        ],
    )
    save_history(history, history_file)

    val_accuracies = history.history["val_accuracy"]
    best_index = max(range(len(val_accuracies)), key=val_accuracies.__getitem__)
    summary: dict[str, object] = {
        "framework": f"TensorFlow {tf.__version__}",
        "architecture": "3-block CNN (32, 64, 128 filters), BatchNorm, max pooling, global average pooling, dropout, and 26-way softmax",
        "preprocessing": "RGB, 128x128, float32 [0, 1] from asl_recognition.data",
        "augmentation": {
            "rotation_factor": augmentation_factors[0],
            "translation_factor": augmentation_factors[1],
            "zoom_factor": augmentation_factors[2],
            "horizontal_flip": False,
        },
        "label_mapping": "A=0 through Z=25",
        "seed": seed,
        "batch_size": batch_size,
        "requested_epochs": epochs,
        "completed_epochs": len(history.history["loss"]),
        "optimizer": f"Adam(learning_rate={learning_rate})",
        "loss": "SparseCategoricalCrossentropy",
        "class_weighting": "inverse-frequency balanced weights from training data",
        "checkpoint_selection": "highest validation accuracy; earliest epoch wins ties",
        "best_epoch": best_index + 1,
        "best_validation_accuracy": float(val_accuracies[best_index]),
        "best_validation_loss": float(history.history["val_loss"][best_index]),
        "checkpoint": str(checkpoint),
        "history": str(history_file),
        "internal_test_used": False,
    }
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    summary_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the ASL A-Z CNN baseline.")
    parser.add_argument("--manifest", type=Path, default=PROJECT_ROOT / "data/processed/splits.csv")
    parser.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT / "models/asl_baseline.keras")
    parser.add_argument("--history", type=Path, default=PROJECT_ROOT / "outputs/metrics/baseline_history.csv")
    parser.add_argument("--summary", type=Path, default=PROJECT_ROOT / "outputs/metrics/baseline_summary.json")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = train_baseline(
        args.manifest, args.checkpoint, args.history, args.summary,
        batch_size=args.batch_size, epochs=args.epochs, seed=args.seed,
        learning_rate=args.learning_rate, patience=args.patience,
    )
    print("Training complete.")
    print(f"Best validation accuracy: {summary['best_validation_accuracy']:.4f} (epoch {summary['best_epoch']})")
    print(f"Selected checkpoint: {summary['checkpoint']}")


if __name__ == "__main__":
    main()
