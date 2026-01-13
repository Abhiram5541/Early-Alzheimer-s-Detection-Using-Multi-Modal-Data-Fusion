from __future__ import annotations

from typing import Callable

from tensorflow import keras
from keras import layers
from tensorflow.keras.applications import EfficientNetB0, ResNet50
from tensorflow.keras.applications.efficientnet import preprocess_input as efficientnet_preprocess
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess

BACKBONES = {
    "resnet50": (ResNet50, resnet_preprocess),
    "efficientnetb0": (EfficientNetB0, efficientnet_preprocess),
}


def get_preprocessing_fn(backbone: str) -> Callable:
    backbone = backbone.lower()
    if backbone not in BACKBONES:
        backbone = "resnet50"
    return BACKBONES[backbone][1]


def _build_backbone(backbone: str, input_shape):
    backbone = backbone.lower()
    model_cls, _ = BACKBONES.get(backbone, BACKBONES["resnet50"])
    return model_cls(
        include_top=False,
        weights="imagenet",
        input_shape=input_shape,
        pooling="avg",
    )


def build_multiclass_model(
    *,
    backbone: str,
    input_shape,
    num_classes: int,
    trainable_layers: int,
    dropout: float = 0.5,
):
    base_model = _build_backbone(backbone, input_shape)
    if trainable_layers <= 0:
        base_model.trainable = False
    else:
        for layer in base_model.layers[:-trainable_layers]:
            layer.trainable = False

    inputs = layers.Input(shape=input_shape, name="image")
    x = base_model(inputs, training=False)
    x = layers.Dense(512, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="probs")(x)
    return keras.Model(inputs, outputs, name=f"{backbone}_multiclass")


def build_unified_binary_model(
    *,
    backbone: str,
    input_shape,
    modality_dim: int,
    trainable_layers: int,
    dropout: float = 0.5,
):
    base_model = _build_backbone(backbone, input_shape)
    if trainable_layers <= 0:
        base_model.trainable = False
    else:
        for layer in base_model.layers[:-trainable_layers]:
            layer.trainable = False

    image_input = layers.Input(shape=input_shape, name="image")
    modality_input = layers.Input(shape=(modality_dim,), name="modality")

    features = base_model(image_input, training=False)
    x = layers.Concatenate()([features, modality_input])
    x = layers.Dense(256, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout)(x)
    output = layers.Dense(1, activation="sigmoid", name="prob_ad")(x)

    return keras.Model(
        inputs={"image": image_input, "modality": modality_input},
        outputs=output,
        name=f"{backbone}_unified_binary",
    )


