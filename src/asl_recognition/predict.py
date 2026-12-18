"""Prediction helpers for the trained ResNet50 A–Z classifier."""

from __future__ import annotations

import numpy as np
import tensorflow as tf

from .data.dataset import CLASS_NAMES


RESNET_IMAGE_SIZE = (224, 224)


def preprocess_resnet50_image(image_bytes: bytes) -> tf.Tensor:
    """Decode and preprocess image bytes using the ResNet50 training pipeline.

    The result is RGB-decoded, resized to 224 × 224, and passed through
    ``ResNet50.preprocess_input`` from the same 0–255 pixel range used by the
    transfer-learning notebook.
    """
    if not image_bytes:
        raise ValueError("The uploaded image is empty.")

    try:
        image = tf.io.decode_image(
            image_bytes, channels=3, expand_animations=False
        )
    except (tf.errors.InvalidArgumentError, ValueError) as error:
        raise ValueError("The file is not a readable PNG or JPEG image.") from error

    image.set_shape((None, None, 3))
    image = tf.image.resize(
        image,
        RESNET_IMAGE_SIZE,
        method=tf.image.ResizeMethod.BILINEAR,
        antialias=True,
    )
    # Match the notebook: load_image() scales to [0, 1], then this model's
    # preprocessing receives the equivalent [0, 255] RGB values.
    image = tf.keras.applications.resnet50.preprocess_input(image)
    image.set_shape((*RESNET_IMAGE_SIZE, 3))
    return image


def predict_resnet50_image(
    model: tf.keras.Model,
    image_bytes: bytes,
    top_k: int = 5,
) -> list[tuple[str, float]]:
    """Return the top ``k`` A–Z labels and their softmax scores."""
    if top_k <= 0:
        raise ValueError("top_k must be a positive integer")

    image = preprocess_resnet50_image(image_bytes)
    probabilities = model(image[tf.newaxis, ...], training=False)
    probabilities = tf.reshape(probabilities, (-1,)).numpy()
    if len(probabilities) != len(CLASS_NAMES):
        raise ValueError(
            f"Expected {len(CLASS_NAMES)} output scores for A–Z; "
            f"received {len(probabilities)}."
        )

    k = min(top_k, len(CLASS_NAMES))
    top_indices = tf.math.top_k(probabilities, k=k).indices.numpy()
    return [
        (CLASS_NAMES[int(index)], float(probabilities[int(index)]))
        for index in top_indices
    ]


def predict_resnet50_frame(
    model: tf.keras.Model,
    frame_rgb: np.ndarray,
    top_k: int = 5,
) -> list[tuple[str, float]]:
    """Predict an already-decoded RGB webcam frame with the ResNet50 model."""
    if top_k <= 0:
        raise ValueError("top_k must be a positive integer")
    if frame_rgb.ndim != 3 or frame_rgb.shape[-1] != 3:
        raise ValueError("Webcam frames must be RGB images with three channels")

    image = tf.convert_to_tensor(frame_rgb, dtype=tf.uint8)
    image = tf.image.resize(
        image,
        RESNET_IMAGE_SIZE,
        method=tf.image.ResizeMethod.BILINEAR,
        antialias=True,
    )
    image = tf.keras.applications.resnet50.preprocess_input(image)
    image.set_shape((*RESNET_IMAGE_SIZE, 3))

    probabilities = model(image[tf.newaxis, ...], training=False)
    probabilities = tf.reshape(probabilities, (-1,)).numpy()
    if len(probabilities) != len(CLASS_NAMES):
        raise ValueError(
            f"Expected {len(CLASS_NAMES)} output scores for A–Z; "
            f"received {len(probabilities)}."
        )

    k = min(top_k, len(CLASS_NAMES))
    top_indices = tf.math.top_k(probabilities, k=k).indices.numpy()
    return [
        (CLASS_NAMES[int(index)], float(probabilities[int(index)]))
        for index in top_indices
    ]
