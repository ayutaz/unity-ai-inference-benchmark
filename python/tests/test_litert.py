import numpy as np
import pytest

from common.manifest import Manifest
from litert import convert, models
from litert import generate as gen

SMALL = ["linear_relu", "mlp", "cnn"]


@pytest.mark.parametrize("name", SMALL)
def test_models_are_deterministic(name):
    spec = models.ZOO[name]
    x = spec.example_input()
    y1 = spec.build()(x, training=False).numpy()
    y2 = spec.build()(x, training=False).numpy()
    np.testing.assert_array_equal(y1, y2)


@pytest.fixture(scope="module")
def mlp_variants():
    spec = models.ZOO["mlp"]
    model = spec.build()
    return spec, model, {v: convert.convert(model, spec, v) for v in convert.TFLITE_VARIANTS}


def test_fp32_matches_keras(mlp_variants):
    spec, model, conv = mlp_variants
    x = spec.example_input()
    y = convert.run_litert(conv["fp32"].content, [x])[0]
    np.testing.assert_allclose(y, model(x, training=False).numpy(), rtol=1e-5, atol=1e-5)


def test_variant_ops_and_types(mlp_variants):
    _, _, conv = mlp_variants
    assert "DEQUANTIZE" in conv["fp16"].ops
    assert "FLOAT16" in conv["fp16"].tensor_types
    assert "INT8" in conv["dynamic_range"].tensor_types
    assert "QUANTIZE" in conv["int8_float_io"].ops
    io = conv["int8_int8_io"]
    assert io.inputs[0]["dtype"] == "int8" and io.inputs[0]["scale"] > 0
    assert io.outputs[0]["dtype"] == "int8"
    assert "QUANTIZE" not in io.ops


def test_static_sentis_check_flags_quantize(mlp_variants):
    _, _, conv = mlp_variants
    assert convert.unsupported_by_sentis(conv["fp32"].ops) == []
    assert "QUANTIZE" in convert.unsupported_by_sentis(conv["int8_float_io"].ops)


def test_int8_io_dequantized_output_is_close_to_float(mlp_variants):
    spec, model, conv = mlp_variants
    x = spec.example_input()
    io = conv["int8_int8_io"]
    q = convert.quantize(x, io.inputs[0]["scale"], io.inputs[0]["zero_point"])
    assert q.dtype == np.int8
    yq = convert.run_litert(io.content, [q])[0]
    y = convert.dequantize(yq, io.outputs[0]["scale"], io.outputs[0]["zero_point"])
    ref = model(x, training=False).numpy()
    assert np.max(np.abs(y - ref)) < 0.25 * (np.max(np.abs(ref)) + 1e-6) + 0.1


def test_quantize_roundtrip():
    x = np.array([-1.0, 0.0, 0.5, 10.0], dtype=np.float32)
    q = convert.quantize(x, 0.05, -3)
    # 10.0 / 0.05 - 3 = 197 saturates at the int8 maximum
    np.testing.assert_array_equal(q, np.array([-23, -3, 7, 127], dtype=np.int8))
    np.testing.assert_allclose(convert.dequantize(q, 0.05, -3), [-1.0, 0.0, 0.5, 6.5], atol=1e-6)


def test_signature_model_has_two_signatures():
    content = convert.signature_model_tflite()
    sigs = convert.signatures(content)
    assert set(sigs) == {"classify", "embed"}


def test_onnx_same_weights_matches_keras(tmp_path):
    import onnxruntime as ort

    spec = models.ZOO["cnn"]
    model = spec.build()
    p = convert.to_onnx(model, spec, tmp_path / "cnn.onnx")
    sess = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
    x = spec.example_input()
    y = sess.run(None, {sess.get_inputs()[0].name: x})[0]
    np.testing.assert_allclose(y, model(x, training=False).numpy(), rtol=1e-4, atol=1e-5)


def test_generate_subset(tmp_path):
    entries = gen.generate(
        names=["linear_relu"],
        models_root=tmp_path / "Models",
        data_root=tmp_path / "bench",
        asset_prefix="Assets/Models",
        include_signature=True,
    )
    ids = {e.id for e in Manifest(entries=entries).entries}
    assert {f"litert/linear_relu/{v}" for v in convert.TFLITE_VARIANTS + ["onnx_fp32"]} <= ids
    assert {"litert/signature_model/classify", "litert/signature_model/embed"} <= ids
    assert {"litert/linear_relu/fp32+sentis_fp16", "litert/linear_relu/fp32+sentis_uint8"} <= ids
    for e in entries:
        assert e.export_ok, (e.id, e.export_error)
        assert "litert" in e.references or e.format == "onnx"
    io = next(e for e in entries if e.id == "litert/linear_relu/int8_int8_io")
    assert io.inputs[0].dtype == "int8" and io.inputs[0].quant_scale > 0
    assert io.outputs[0].quant_scale > 0
    sig = next(e for e in entries if e.id == "litert/signature_model/embed")
    assert sig.signature == "embed"


def test_efficientnet_lite0_random_init_is_not_degenerate():
    """Random init + identity BN statistics made the output collapse to ~1e-11; BN is calibrated on random data."""
    spec = models.ZOO["efficientnet_lite0"]
    y = spec.build()(spec.example_input(), training=False).numpy()
    assert y.std() > 1e-2, y.std()


@pytest.mark.parametrize(("units", "expect_int8"), [((31, 33), False), ((32, 32), True)])
def test_dynamic_range_quantizes_weights_from_1024_elements(units, expect_int8):
    # Documented in docs/litert: the SavedModel path keeps weights below 1024 elements in float32
    # (why linear_relu's DRQ model contains no INT8 tensor and still runs in Sentis).
    import keras
    from ai_edge_litert.interpreter import Interpreter

    i, o = units

    class _Spec:
        name, input_shape, input_name = f"dense_{i}x{o}", (i,), "input"

    keras.utils.set_random_seed(0)
    model = keras.Sequential([keras.Input((i,)), keras.layers.Dense(o)])
    it = Interpreter(model_content=convert.convert(model, _Spec(), "dynamic_range").content)
    kernel = [t for t in it.get_tensor_details() if len(t["shape"]) == 2 and int(np.prod(t["shape"])) == i * o]
    assert [np.dtype(t["dtype"]) == np.int8 for t in kernel] == [expect_int8]


def test_saved_model_cache_keeps_the_model_alive():
    # The cache used to be keyed by id(model) alone: once a model was garbage-collected, a new model could reuse its
    # id and silently get the old SavedModel (seen on CI as a 31x33 kernel inside the 32x32 model). Holding a
    # reference to the model makes id reuse impossible while the entry exists.
    import keras

    class _Spec:
        name, input_shape, input_name = "cache_probe", (4,), "input"

    m = keras.Sequential([keras.Input((4,)), keras.layers.Dense(3)])
    d = convert.saved_model_dir(m, _Spec())
    assert any(entry[0] is m for entry in convert._SAVED.values())
    assert convert.saved_model_dir(m, _Spec()) == d
