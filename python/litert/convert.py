"""Keras -> .tflite (FP32 / FP16 / dynamic range / full INT8) with tf.lite.TFLiteConverter, LiteRT execution and ONNX."""

from __future__ import annotations

import json
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import tensorflow as tf
from ai_edge_litert.interpreter import Interpreter

from common.seeding import SEED, rng

TFLITE_VARIANTS = ["fp32", "fp16", "dynamic_range", "int8_float_io", "int8_int8_io"]
PRECISION = {
    "fp32": "fp32",
    "fp16": "fp16",
    "dynamic_range": "dynamic_range",
    "int8_float_io": "int8",
    "int8_int8_io": "int8",
}
_SUPPORTED = frozenset(json.loads(Path(__file__).with_name("sentis_supported_ops.json").read_text())["ops"])
_NP_NAME = {np.float32: "float32", np.int8: "int8", np.uint8: "uint8", np.int32: "int32", np.int64: "int64"}


@dataclass
class TfliteModel:
    variant: str
    content: bytes
    seconds: float
    ops: list[str] = field(default_factory=list)
    tensor_types: list[str] = field(default_factory=list)
    inputs: list[dict] = field(default_factory=list)  # name, shape, dtype, scale, zero_point
    outputs: list[dict] = field(default_factory=list)


def representative_dataset(spec, n: int = 100):
    def gen():
        for i in range(n):
            yield [spec.example_input(salt=f"/calib{i}")]

    return gen


# id(model) -> (model, SavedModel dir). The model is kept referenced so that its id cannot be reused by another
# model after garbage collection (which would silently return a stale SavedModel).
_SAVED: dict[int, tuple[object, str]] = {}


def saved_model_dir(model, spec) -> str:
    """Keras 3 recommended path: model.export() -> TF SavedModel (cached per model instance)."""
    key = id(model)
    if key not in _SAVED or _SAVED[key][0] is not model:
        d = tempfile.mkdtemp(prefix=f"uaib_{spec.name}_")
        model.export(
            d,
            format="tf_saved_model",
            verbose=False,
            input_signature=[tf.TensorSpec((1, *spec.input_shape), tf.float32, name=spec.input_name)],
        )
        _SAVED[key] = (model, d)
    return _SAVED[key][1]


def _converter(model, spec):
    return tf.lite.TFLiteConverter.from_saved_model(saved_model_dir(model, spec))


def convert(model, spec, variant: str) -> TfliteModel:
    t0 = time.perf_counter()
    c = _converter(model, spec)
    if variant == "fp16":
        c.optimizations = [tf.lite.Optimize.DEFAULT]
        c.target_spec.supported_types = [tf.float16]
    elif variant == "dynamic_range":
        c.optimizations = [tf.lite.Optimize.DEFAULT]
    elif variant.startswith("int8"):
        c.optimizations = [tf.lite.Optimize.DEFAULT]
        c.representative_dataset = representative_dataset(spec)
        c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        if variant == "int8_int8_io":
            c.inference_input_type = tf.int8
            c.inference_output_type = tf.int8
    elif variant != "fp32":
        raise ValueError(variant)
    content = c.convert()
    m = TfliteModel(variant, content, time.perf_counter() - t0)
    describe(m)
    return m


def _io(details) -> list[dict]:
    out = []
    for d in details:
        scale, zp = d.get("quantization", (0.0, 0))
        out.append({
            "name": d["name"], "shape": [int(s) for s in d["shape"]],
            "dtype": _NP_NAME.get(d["dtype"], str(np.dtype(d["dtype"]))),
            "scale": float(scale), "zero_point": int(zp),
        })  # fmt: skip
    return out


def describe(m: TfliteModel) -> TfliteModel:
    it = Interpreter(model_content=m.content)
    m.ops = sorted({op["op_name"] for op in it._get_ops_details()})
    m.tensor_types = sorted({_tensor_type_name(t["dtype"]) for t in it.get_tensor_details()})
    m.inputs = _io(it.get_input_details())
    m.outputs = _io(it.get_output_details())
    return m


def _tensor_type_name(dtype) -> str:
    return {
        np.float32: "FLOAT32", np.float16: "FLOAT16", np.int8: "INT8", np.uint8: "UINT8",
        np.int32: "INT32", np.int64: "INT64", np.bool_: "BOOL", np.int16: "INT16",
    }.get(dtype, str(np.dtype(dtype)).upper())  # fmt: skip


def unsupported_by_sentis(ops: list[str]) -> list[str]:
    """Builtin ops not handled by Sentis 2.6.1 ``LiteRTTensorExtensions.IsOperatorSupported`` (static prediction)."""
    return sorted(op for op in ops if op not in _SUPPORTED)


def quantize(x: np.ndarray, scale: float, zero_point: int, dtype=np.int8) -> np.ndarray:
    info = np.iinfo(dtype)
    return np.clip(np.round(x / scale) + zero_point, info.min, info.max).astype(dtype)


def dequantize(q: np.ndarray, scale: float, zero_point: int) -> np.ndarray:
    return (q.astype(np.float32) - zero_point) * np.float32(scale)


def make_interpreter(content: bytes, num_threads: int | None = None) -> Interpreter:
    it = Interpreter(model_content=content, num_threads=num_threads)
    it.allocate_tensors()
    return it


def run_litert(content: bytes, inputs: list[np.ndarray], num_threads: int | None = None, signature: str | None = None):
    it = make_interpreter(content, num_threads)
    if signature:
        runner = it.get_signature_runner(signature)
        names = list(it.get_signature_list()[signature]["inputs"])
        out = runner(**dict(zip(names, inputs, strict=True)))
        return [np.asarray(out[k]) for k in sorted(out)]
    for d, x in zip(it.get_input_details(), inputs, strict=True):
        it.set_tensor(d["index"], x)
    it.invoke()
    return [it.get_tensor(d["index"]).copy() for d in it.get_output_details()]


def signatures(content: bytes) -> dict:
    return Interpreter(model_content=content).get_signature_list()


class _SignatureModule(tf.Module):
    """Two signatures sharing one weight set: 'classify' (softmax over 4) and 'embed' (8-d ReLU features)."""

    def __init__(self):
        super().__init__()
        g = rng(SEED, "litert/signature_model")
        self.w1 = tf.Variable(g.standard_normal((16, 8)).astype(np.float32))
        self.b1 = tf.Variable(g.standard_normal((8,)).astype(np.float32) * 0.1)
        self.w2 = tf.Variable(g.standard_normal((8, 4)).astype(np.float32))

    @tf.function(input_signature=[tf.TensorSpec((1, 16), tf.float32, name="x")])
    def embed(self, x):
        return {"features": tf.nn.relu(x @ self.w1 + self.b1)}

    @tf.function(input_signature=[tf.TensorSpec((1, 16), tf.float32, name="x")])
    def classify(self, x):
        return {"probs": tf.nn.softmax(tf.nn.relu(x @ self.w1 + self.b1) @ self.w2)}


def signature_model_tflite() -> bytes:
    m = _SignatureModule()
    with tempfile.TemporaryDirectory() as d:
        tf.saved_model.save(m, d, signatures={"classify": m.classify, "embed": m.embed})
        return tf.lite.TFLiteConverter.from_saved_model(d, signature_keys=["classify", "embed"]).convert()


def to_onnx(model, spec, path: str | Path, opset: int = 17) -> Path:
    """Same Keras weights -> ONNX via tf2onnx (from a tf.function, which works with Keras 3)."""
    import tf2onnx

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fn = tf.function(lambda x: model(x, training=False))
    sig = (tf.TensorSpec((1, *spec.input_shape), tf.float32, name=spec.input_name),)
    tf2onnx.convert.from_function(fn, input_signature=sig, opset=opset, output_path=str(path))
    return path
