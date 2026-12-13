"""Keras (TensorFlow backend) models for the LiteRT direct import experiments."""

from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")  # deterministic float math for references

from collections.abc import Callable  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402

import keras  # noqa: E402
import numpy as np  # noqa: E402
from keras import layers  # noqa: E402

from common.seeding import SEED, rng  # noqa: E402


@dataclass
class KerasSpec:
    name: str
    factory: Callable[[], keras.Model]
    input_shape: tuple[int, ...]  # without batch
    task: str
    pretrained: str = ""
    notes: str = ""
    tags: list[str] = field(default_factory=list)
    input_name: str = "input"

    def build(self) -> keras.Model:
        keras.utils.set_random_seed(SEED)
        return self.factory()

    def example_input(self, batch: int = 1, salt: str = "") -> np.ndarray:
        shape = (batch, *self.input_shape)
        return rng(SEED, f"litert/{self.name}/{shape}{salt}").standard_normal(shape).astype(np.float32)


def _linear_relu():
    x = keras.Input((16,), name="input")
    return keras.Model(x, layers.Dense(8, activation="relu")(x), name="linear_relu")


def _mlp():
    x = keras.Input((64,), name="input")
    h = layers.Dense(128, activation="relu")(x)
    h = layers.Dense(128, activation="relu")(h)
    return keras.Model(x, layers.Dense(10)(h), name="mlp")


def _cnn():
    x = keras.Input((32, 32, 3), name="input")
    h = x
    for i, ch in enumerate((16, 32, 64)):
        h = layers.Conv2D(ch, 3, padding="same", use_bias=True)(h)
        h = layers.BatchNormalization()(h)
        h = layers.ReLU()(h)
        if i < 2:
            h = layers.MaxPooling2D(2)(h)
    h = layers.GlobalAveragePooling2D()(h)
    m = keras.Model(x, layers.Dense(10)(h), name="cnn")
    g = np.random.default_rng(SEED)
    for layer in m.layers:  # non-trivial BN statistics (same idea as the PyTorch CNN)
        if isinstance(layer, layers.BatchNormalization):
            gamma, beta, mean, var = layer.get_weights()
            layer.set_weights([gamma, beta, (g.standard_normal(mean.shape) * 0.1).astype(np.float32),
                               (g.random(var.shape) + 0.5).astype(np.float32)])  # fmt: skip
    return m


def _mobilenet_v2():
    return keras.applications.MobileNetV2(input_shape=(224, 224, 3), weights="imagenet")


def _mobilenet_v3_small():
    return keras.applications.MobileNetV3Small(
        input_shape=(224, 224, 3), weights="imagenet", include_preprocessing=False
    )


# EfficientNet-Lite0: EfficientNet-B0 topology with ReLU6, no squeeze-excitation and fixed stem/head
# (https://github.com/tensorflow/tpu/tree/master/models/official/efficientnet/lite). Random init (seed 42).
_LITE0_BLOCKS = [  # expand, kernel, stride, out, repeats
    (1, 3, 1, 16, 1), (6, 3, 2, 24, 2), (6, 5, 2, 40, 2), (6, 3, 2, 80, 3),
    (6, 5, 1, 112, 3), (6, 5, 2, 192, 4), (6, 3, 1, 320, 1),
]  # fmt: skip


def _efficientnet_lite0():
    x = keras.Input((224, 224, 3), name="input")
    h = layers.Conv2D(32, 3, strides=2, padding="same", use_bias=False)(x)
    h = layers.BatchNormalization()(h)
    h = layers.ReLU(6.0)(h)
    cin = 32
    for expand, k, s, cout, reps in _LITE0_BLOCKS:
        for r in range(reps):
            stride = s if r == 0 else 1
            inp = h
            if expand != 1:
                h = layers.Conv2D(cin * expand, 1, use_bias=False)(h)
                h = layers.BatchNormalization()(h)
                h = layers.ReLU(6.0)(h)
            h = layers.DepthwiseConv2D(k, strides=stride, padding="same", use_bias=False)(h)
            h = layers.BatchNormalization()(h)
            h = layers.ReLU(6.0)(h)
            h = layers.Conv2D(cout, 1, use_bias=False)(h)
            h = layers.BatchNormalization()(h)
            if stride == 1 and cin == cout:
                h = layers.Add()([inp, h])
            cin = cout
    h = layers.Conv2D(1280, 1, use_bias=False)(h)
    h = layers.BatchNormalization()(h)
    h = layers.ReLU(6.0)(h)
    h = layers.GlobalAveragePooling2D()(h)
    m = keras.Model(x, layers.Dense(1000)(h), name="efficientnet_lite0")
    calibrate_batchnorm(m, (224, 224, 3))
    return m


def calibrate_batchnorm(model: keras.Model, input_shape, n: int = 8) -> None:
    """Data-dependent init: set each BatchNormalization's moving statistics to the per-channel mean / variance of its
    input on random data, in graph order. Without it a deep random-init net with identity BN statistics collapses."""
    x = rng(SEED, f"bn-calib/{model.name}").standard_normal((n, *input_shape)).astype(np.float32)
    for layer in model.layers:
        if not isinstance(layer, layers.BatchNormalization):
            continue
        a = keras.Model(model.inputs, layer.input)(x, training=False).numpy()
        axes = tuple(range(a.ndim - 1))
        gamma, beta, _, _ = layer.get_weights()
        layer.set_weights([gamma, beta, a.mean(axis=axes), a.var(axis=axes) + 1e-3])


ZOO: dict[str, KerasSpec] = {
    s.name: s
    for s in [
        KerasSpec("linear_relu", _linear_relu, (16,), "regression"),
        KerasSpec("mlp", _mlp, (64,), "classification"),
        KerasSpec("cnn", _cnn, (32, 32, 3), "classification"),
        KerasSpec("mobilenet_v2", _mobilenet_v2, (224, 224, 3), "classification",
                  pretrained="keras.applications.MobileNetV2(weights='imagenet')", tags=["pretrained"]),
        KerasSpec("mobilenet_v3_small", _mobilenet_v3_small, (224, 224, 3), "classification",
                  pretrained="keras.applications.MobileNetV3Small(weights='imagenet', include_preprocessing=False)",
                  tags=["pretrained"]),
        KerasSpec("efficientnet_lite0", _efficientnet_lite0, (224, 224, 3), "classification",
                  notes="EfficientNet-Lite0 topology (ReLU6, no SE), random init seed 42, BN statistics calibrated on random data"),
    ]
}  # fmt: skip
