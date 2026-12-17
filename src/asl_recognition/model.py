"""Baseline TensorFlow/Keras CNN for A-Z ASL alphabet recognition."""

from __future__ import annotations

import tensorflow as tf


def build_baseline_cnn(
    input_shape: tuple[int, int, int] = (128, 128, 3),
    num_classes: int = 26,
    dropout_rate: float = 0.30,
    augmentation_factors: tuple[float, float, float] = (0.05, 0.05, 0.10),
) -> tf.keras.Model:
    """Create an uncompiled CNN baseline with training-only augmentation.

    Inputs must already be RGB float32 images with values in ``[0, 1]``. The
    augmentation layers are inactive during validation, evaluation, and
    prediction. Horizontal flipping is intentionally omitted because hand
    orientation can be meaningful for ASL signs.
    """
    if len(input_shape) != 3 or any(dimension <= 0 for dimension in input_shape):
        raise ValueError("input_shape must be three positive dimensions")
    if num_classes < 2:
        raise ValueError("num_classes must be at least 2")
    if not 0.0 <= dropout_rate < 1.0:
        raise ValueError("dropout_rate must be in [0, 1)")
    if len(augmentation_factors) != 3 or any(factor < 0.0 for factor in augmentation_factors):
        raise ValueError("augmentation_factors must be non-negative (rotation, translation, zoom)")

    rotation_factor, translation_factor, zoom_factor = augmentation_factors
    augmentation_layers = []
    if rotation_factor:
        augmentation_layers.append(tf.keras.layers.RandomRotation(rotation_factor))
    if translation_factor:
        augmentation_layers.append(tf.keras.layers.RandomTranslation(translation_factor, translation_factor))
    if zoom_factor:
        augmentation_layers.append(tf.keras.layers.RandomZoom(zoom_factor, zoom_factor))
    augmentation = (
        tf.keras.Sequential(augmentation_layers, name="training_augmentation")
        if augmentation_layers
        else tf.keras.layers.Identity(name="training_augmentation")
    )
    inputs = tf.keras.Input(shape=input_shape, name="image")
    x = augmentation(inputs)
    for filters in (32, 64, 128):
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation("relu")(x)
        x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(dropout_rate)(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(dropout_rate)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="letter")(x)
    return tf.keras.Model(inputs=inputs, outputs=outputs, name="asl_baseline_cnn")


def compile_classifier(model: tf.keras.Model, learning_rate: float = 1e-3) -> tf.keras.Model:
    """Compile an A-Z classifier with Adam and sparse categorical cross-entropy."""
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
    )
    return model
