"""TensorFlow image loading and preprocessing transforms."""

from __future__ import annotations

from collections.abc import Sequence

import tensorflow as tf


DEFAULT_IMAGE_SIZE = (128, 128)


def load_image(path: tf.Tensor, image_size: Sequence[int] = DEFAULT_IMAGE_SIZE) -> tf.Tensor:
    """Read an image, convert it to RGB, resize it, and scale pixels to [0, 1].

    Args:
        path: Scalar string tensor containing the image file path.
        image_size: Requested output dimensions as ``(height, width)``.

    Returns:
        A float32 tensor with shape ``(height, width, 3)`` and values in [0, 1].
    """
    if len(image_size) != 2 or any(int(dimension) <= 0 for dimension in image_size):
        raise ValueError("image_size must contain two positive dimensions (height, width)")

    image_bytes = tf.io.read_file(path)
    image = tf.io.decode_image(image_bytes, channels=3, expand_animations=False)
    image.set_shape((None, None, 3))

    # Resize while pixels are still uint8 in the [0, 255] range. TensorFlow's
    # resize returns float32, so scale explicitly afterwards.
    image = tf.image.resize(
        image,
        size=(int(image_size[0]), int(image_size[1])),
        method=tf.image.ResizeMethod.BILINEAR,
        antialias=True,
    )
    image = image / 255.0
    # Guard against tiny interpolation rounding outside the documented range.
    image = tf.clip_by_value(image, 0.0, 1.0)
    image.set_shape((int(image_size[0]), int(image_size[1]), 3))
    return image
