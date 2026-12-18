"""Evaluate a selected ASL A-Z checkpoint on the held-out internal-test split."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Literal

import matplotlib
import numpy as np
import tensorflow as tf

from .data.dataset import CLASS_NAMES, read_split_manifest
from .data.transforms import load_image


matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ModelKind = Literal["baseline", "resnet50"]


def infer_model_kind(model: tf.keras.Model) -> ModelKind:
    """Infer the preprocessing contract from the checkpoint input shape."""
    shape = model.input_shape
    if not isinstance(shape, tuple) or len(shape) != 4:
        raise ValueError(f"Expected one image input with rank 4; received {shape!r}")
    height, width, channels = shape[1:]
    if channels != 3:
        raise ValueError(f"Expected a three-channel RGB model; received input shape {shape!r}")
    if (height, width) == (128, 128):
        return "baseline"
    if (height, width) == (224, 224):
        return "resnet50"
    raise ValueError(f"Cannot infer preprocessing from checkpoint input shape {shape!r}.")


def make_evaluation_dataset(
    manifest_path: str | Path, model_kind: ModelKind, batch_size: int
) -> tuple[tf.data.Dataset, list[int]]:
    """Create the unshuffled internal-test dataset for the chosen model."""
    paths, labels = read_split_manifest(manifest_path, split="internal_test")
    image_size = (128, 128) if model_kind == "baseline" else (224, 224)
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))

    def prepare(path: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        image = load_image(path, image_size)
        if model_kind == "resnet50":
            # The shared loader yields [0, 1], while ResNet50 expects [0, 255].
            image = tf.keras.applications.resnet50.preprocess_input(image * 255.0)
        return image, tf.cast(label, tf.int32)

    dataset = dataset.map(prepare, num_parallel_calls=tf.data.AUTOTUNE, deterministic=True)
    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE), labels


def classification_metrics(
    true_labels: np.ndarray, predicted_labels: np.ndarray
) -> tuple[np.ndarray, list[dict[str, float | int | str]], dict[str, float | int]]:
    """Calculate a confusion matrix and A-Z precision, recall, and F1 metrics."""
    class_count = len(CLASS_NAMES)
    matrix = np.zeros((class_count, class_count), dtype=np.int64)
    np.add.at(matrix, (true_labels, predicted_labels), 1)

    true_positives = np.diag(matrix).astype(float)
    support = matrix.sum(axis=1).astype(int)
    predictions_per_class = matrix.sum(axis=0).astype(float)
    precision = np.divide(true_positives, predictions_per_class, out=np.zeros(class_count), where=predictions_per_class != 0)
    recall = np.divide(true_positives, support, out=np.zeros(class_count), where=support != 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(class_count), where=(precision + recall) != 0)

    rows = [
        {"label": label, "label_id": index, "precision": float(precision[index]),
         "recall": float(recall[index]), "f1_score": float(f1[index]), "support": int(support[index])}
        for index, label in enumerate(CLASS_NAMES)
    ]
    total = int(matrix.sum())
    weights = support / total if total else np.zeros(class_count)
    summary: dict[str, float | int] = {
        "accuracy": float(true_positives.sum() / total) if total else 0.0,
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1_score": float(f1.mean()),
        "weighted_precision": float(np.sum(precision * weights)),
        "weighted_recall": float(np.sum(recall * weights)),
        "weighted_f1_score": float(np.sum(f1 * weights)),
        "images_evaluated": total,
    }
    return matrix, rows, summary


def save_confusion_matrix(matrix: np.ndarray, destination: Path) -> None:
    """Save a labelled confusion-matrix heatmap."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(14, 12), dpi=180)
    image = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=axis, label="Image count")
    axis.set(title="Internal-Test Confusion Matrix", xlabel="Predicted letter", ylabel="True letter",
             xticks=np.arange(len(CLASS_NAMES)), yticks=np.arange(len(CLASS_NAMES)),
             xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    axis.tick_params(axis="x", rotation=0)
    figure.tight_layout()
    figure.savefig(destination, bbox_inches="tight")
    plt.close(figure)


def save_class_metrics(rows: list[dict[str, float | int | str]], destination: Path) -> None:
    """Save one precision, recall, and F1 row for every A-Z class."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=["label", "label_id", "precision", "recall", "f1_score", "support"])
        writer.writeheader()
        writer.writerows(rows)


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    manifest_path: str | Path,
    metrics_path: str | Path,
    class_metrics_path: str | Path,
    confusion_matrix_path: str | Path,
    *,
    batch_size: int = 32,
    model_kind: Literal["auto", "baseline", "resnet50"] = "auto",
) -> dict[str, object]:
    """Evaluate a selected checkpoint once on the held-out internal-test split."""
    if batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    checkpoint = Path(checkpoint_path).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    model = tf.keras.models.load_model(checkpoint, compile=False)
    resolved_kind = infer_model_kind(model) if model_kind == "auto" else model_kind
    dataset, expected_labels = make_evaluation_dataset(manifest_path, resolved_kind, batch_size)
    probabilities = model.predict(dataset, verbose=1)
    if probabilities.ndim != 2 or probabilities.shape[1] != len(CLASS_NAMES):
        raise ValueError(f"Expected predictions shaped (n, {len(CLASS_NAMES)}); received {probabilities.shape}")
    true_labels = np.asarray(expected_labels, dtype=np.int32)
    if probabilities.shape[0] != len(true_labels):
        raise ValueError("Prediction count does not match the internal-test manifest.")
    predicted_labels = probabilities.argmax(axis=1).astype(np.int32)
    loss = float(tf.keras.losses.sparse_categorical_crossentropy(true_labels, probabilities).numpy().mean())
    matrix, rows, summary = classification_metrics(true_labels, predicted_labels)

    metrics_destination = Path(metrics_path).expanduser().resolve()
    class_destination = Path(class_metrics_path).expanduser().resolve()
    matrix_destination = Path(confusion_matrix_path).expanduser().resolve()
    result: dict[str, object] = {
        "checkpoint": str(checkpoint), "model_kind": resolved_kind, "split": "internal_test",
        "loss": loss, **summary, "class_metrics_path": str(class_destination),
        "confusion_matrix_path": str(matrix_destination),
    }
    metrics_destination.parent.mkdir(parents=True, exist_ok=True)
    metrics_destination.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    save_class_metrics(rows, class_destination)
    save_confusion_matrix(matrix, matrix_destination)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate an ASL checkpoint on the held-out internal-test split.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Selected .keras checkpoint")
    parser.add_argument("--manifest", type=Path, default=PROJECT_ROOT / "data/processed/splits.csv")
    parser.add_argument("--model-kind", choices=("auto", "baseline", "resnet50"), default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--metrics", type=Path, default=PROJECT_ROOT / "outputs/metrics/final_evaluation.json")
    parser.add_argument("--class-metrics", type=Path, default=PROJECT_ROOT / "outputs/metrics/final_class_metrics.csv")
    parser.add_argument("--confusion-matrix", type=Path, default=PROJECT_ROOT / "outputs/figures/final_confusion_matrix.png")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = evaluate_checkpoint(
        checkpoint_path=args.checkpoint, manifest_path=args.manifest, metrics_path=args.metrics,
        class_metrics_path=args.class_metrics, confusion_matrix_path=args.confusion_matrix,
        batch_size=args.batch_size, model_kind=args.model_kind,
    )
    print(f"Internal-test accuracy: {result['accuracy']:.2%}")
    print(f"Macro F1-score: {result['macro_f1_score']:.4f}")
    print(f"Metrics saved to: {Path(args.metrics).resolve()}")


if __name__ == "__main__":
    main()
