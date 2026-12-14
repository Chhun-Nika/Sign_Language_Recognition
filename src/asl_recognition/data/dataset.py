"""Read split manifests and build TensorFlow datasets for ASL images."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Literal

import tensorflow as tf

from .transforms import DEFAULT_IMAGE_SIZE, load_image


CLASS_NAMES = tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
SPLIT_NAMES = ("train", "validation", "internal_test")
ManifestSplit = Literal["train", "validation", "internal_test"]
REQUIRED_COLUMNS = {"path", "label", "label_id", "split"}


def read_split_manifest(
    manifest_path: str | Path,
    split: ManifestSplit,
    project_root: str | Path | None = None,
) -> tuple[list[str], list[int]]:
    """Read one split from ``splits.csv`` and resolve its image paths.

    Manifest paths are stored relative to the project root. When ``project_root``
    is omitted, the root is inferred from the standard
    ``data/processed/splits.csv`` location.

    Args:
        manifest_path: Path to the generated split CSV.
        split: One of ``train``, ``validation``, or ``internal_test``.
        project_root: Optional project directory used to resolve image paths.

    Returns:
        A pair of parallel lists: absolute image paths and integer class labels.
    """
    if split not in SPLIT_NAMES:
        raise ValueError(f"split must be one of {SPLIT_NAMES}; received {split!r}")

    manifest = Path(manifest_path).expanduser().resolve()
    if not manifest.is_file():
        raise FileNotFoundError(
            f"Split manifest not found: {manifest}. Run notebooks/02_preprocessing.ipynb first."
        )

    root = (
        Path(project_root).expanduser().resolve()
        if project_root is not None
        else manifest.parent.parent.parent
    )

    image_paths: list[str] = []
    labels: list[int] = []
    with manifest.open("r", newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        columns = set(reader.fieldnames or ())
        missing_columns = REQUIRED_COLUMNS - columns
        if missing_columns:
            raise ValueError(
                f"Manifest is missing required columns: {sorted(missing_columns)}"
            )

        for row_number, row in enumerate(reader, start=2):
            if row["split"] != split:
                continue

            label = row["label"]
            if label not in CLASS_NAMES:
                raise ValueError(
                    f"Invalid A–Z label {label!r} in {manifest} at row {row_number}"
                )
            try:
                label_id = int(row["label_id"])
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid label_id in {manifest} at row {row_number}"
                ) from error
            expected_label_id = CLASS_NAMES.index(label)
            if label_id != expected_label_id:
                raise ValueError(
                    f"Label mapping mismatch at row {row_number}: "
                    f"{label!r} should map to {expected_label_id}, got {label_id}"
                )

            relative_path = Path(row["path"])
            if relative_path.is_absolute():
                raise ValueError(
                    f"Manifest paths must be project-relative (row {row_number})"
                )
            image_path = (root / relative_path).resolve()
            if not image_path.is_relative_to(root):
                raise ValueError(
                    f"Manifest path escapes the project root at row {row_number}"
                )

            image_paths.append(str(image_path))
            labels.append(label_id)

    if not image_paths:
        raise ValueError(f"No records found for split {split!r} in {manifest}")

    return image_paths, labels


def make_dataset(
    manifest_path: str | Path,
    split: ManifestSplit,
    batch_size: int = 32,
    image_size: tuple[int, int] = DEFAULT_IMAGE_SIZE,
    shuffle: bool | None = None,
    seed: int = 42,
    project_root: str | Path | None = None,
    num_parallel_calls: int | tf.Tensor = tf.data.AUTOTUNE,
) -> tf.data.Dataset:
    """Build a batched ``tf.data.Dataset`` for one manifest split.

    Each dataset element is ``(images, labels)``. Images have shape
    ``(batch, height, width, 3)`` and float32 values in [0, 1]; labels are
    int32 IDs from 0 (A) through 25 (Z). Only the training split is shuffled
    by default. Images are decoded and transformed lazily as batches are read.

    Args:
        manifest_path: Path to the CSV produced by ``02_preprocessing.ipynb``.
        split: One of ``train``, ``validation``, or ``internal_test``.
        batch_size: Number of examples per batch.
        image_size: Image output dimensions as ``(height, width)``.
        shuffle: Override the default, which shuffles training only.
        seed: Seed used for deterministic training-order shuffling.
        project_root: Optional root used to resolve paths in the manifest.
        num_parallel_calls: Parallelism for TensorFlow image loading.

    Returns:
        A prefetched TensorFlow dataset yielding image and label batches.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    if len(image_size) != 2 or any(int(dimension) <= 0 for dimension in image_size):
        raise ValueError("image_size must contain two positive dimensions (height, width)")

    image_paths, labels = read_split_manifest(
        manifest_path=manifest_path,
        split=split,
        project_root=project_root,
    )
    should_shuffle = split == "train" if shuffle is None else shuffle

    dataset = tf.data.Dataset.from_tensor_slices((image_paths, labels))
    if should_shuffle:
        dataset = dataset.shuffle(
            buffer_size=len(image_paths),
            seed=seed,
            reshuffle_each_iteration=True,
        )

    dataset = dataset.map(
        lambda path, label: (load_image(path, image_size), tf.cast(label, tf.int32)),
        num_parallel_calls=num_parallel_calls,
        deterministic=True,
    )
    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    return dataset
