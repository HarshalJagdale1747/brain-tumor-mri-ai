"""Model architectures preserved from the reference notebook.

Implements:
  1. Custom CNN
  2. MobileNetV2
  3. EfficientNetB0
  4. ConvNeXt Tiny
"""
import tensorflow as tf
from tensorflow.keras import layers, models
from shared.config import IMG_SIZE, INPUT_SHAPE, NUM_CLASSES


def build_custom_cnn(
    input_shape=INPUT_SHAPE,
    num_classes: int = NUM_CLASSES,
    learning_rate: float = 1e-3,
) -> tf.keras.Model:
    """3-block Custom CNN from the reference notebook."""
    model = models.Sequential(
        [
            layers.Input(shape=input_shape),
            layers.Conv2D(32, 3, padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling2D(2),
            layers.Conv2D(64, 3, padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling2D(2),
            layers.Conv2D(128, 3, padding="same", activation="relu"),
            layers.BatchNormalization(),
            layers.MaxPooling2D(2),
            layers.Flatten(),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.4),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="Custom_CNN",
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_transfer_model(
    model_name: str,
    num_classes: int = NUM_CLASSES,
    learning_rate: float = 1e-3,
    trainable_backbone: bool = False,
) -> tf.keras.Model:
    """Transfer learning wrapper accepting normalized (128, 128, 1) grayscale input."""
    inputs = layers.Input(shape=(*IMG_SIZE, 1))
    # Convert [0, 1] grayscale back to [0, 255] and tile to 3 channels
    x = layers.Rescaling(255.0)(inputs)
    x = layers.Concatenate()([x, x, x])

    if model_name == "MobileNetV2":
        x = layers.Rescaling(scale=1.0 / 127.5, offset=-1.0)(x)
        backbone = tf.keras.applications.MobileNetV2(
            input_shape=(*IMG_SIZE, 3),
            include_top=False,
            weights="imagenet",
            pooling="avg",
        )
    elif model_name == "EfficientNetB0":
        backbone = tf.keras.applications.EfficientNetB0(
            input_shape=(*IMG_SIZE, 3),
            include_top=False,
            weights="imagenet",
            pooling="avg",
        )
    elif model_name in ("ConvNeXt-Tiny", "ConvNeXt Tiny", "convnext_tiny"):
        backbone = tf.keras.applications.ConvNeXtTiny(
            input_shape=(*IMG_SIZE, 3),
            include_top=False,
            weights="imagenet",
            pooling="avg",
        )
    else:
        raise ValueError(f"Unknown transfer model: {model_name}")

    backbone.trainable = trainable_backbone
    x = backbone(x, training=False)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    safe_name = model_name.replace(" ", "_")
    model = models.Model(inputs, outputs, name=safe_name)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_model_by_key(model_key: str, learning_rate: float = 1e-3) -> tf.keras.Model:
    """Build any of the 4 registered models by canonical key."""
    if model_key == "custom_cnn":
        return build_custom_cnn(learning_rate=learning_rate)
    if model_key == "mobilenetv2":
        return build_transfer_model("MobileNetV2", learning_rate=learning_rate)
    if model_key == "efficientnetb0":
        return build_transfer_model("EfficientNetB0", learning_rate=learning_rate)
    if model_key == "convnext_tiny":
        return build_transfer_model("ConvNeXt-Tiny", learning_rate=learning_rate)
    raise ValueError(f"Unsupported model_key: {model_key}")
