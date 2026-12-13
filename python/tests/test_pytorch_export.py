import numpy as np
import onnxruntime as ort
import pytest
import torch

from common.manifest import Manifest
from pytorch import export, models, probes
from pytorch import generate as gen

SMALL = ["linear_relu", "mlp", "cnn", "lstm", "transformer"]


@pytest.mark.parametrize("name", SMALL)
def test_zoo_models_run_and_are_deterministic(name):
    spec = models.ZOO[name]
    m1, m2 = spec.build(), spec.build()
    x = spec.example_inputs()
    with torch.no_grad():
        y1, y2 = m1(*x), m2(*x)
    assert y1.shape[0] == x[0].shape[0]
    torch.testing.assert_close(y1, y2)  # seed 42 => identical weights


@pytest.mark.parametrize("name", SMALL)
def test_export_is_core_aten_and_predicted_supported_by_sentis(name):
    spec = models.ZOO[name]
    ep = export.export_program(spec.build(), spec.example_inputs())
    ops = export.exported_ops(ep)
    assert ops, "no ops exported"
    assert all(op.startswith("torch.ops.aten.") for op in ops)
    assert export.unsupported_by_sentis(ops) == []


def test_pt2_roundtrip_matches_eager(tmp_path):
    spec = models.ZOO["cnn"]
    model, x = spec.build(), spec.example_inputs()
    ep = export.export_program(model, x)
    p = export.save_pt2(ep, tmp_path / "cnn.pt2")
    loaded = torch.export.load(p)
    with torch.no_grad():
        torch.testing.assert_close(loaded.module()(*x), model(*x), rtol=1e-5, atol=1e-5)


def test_int_args_are_clamped_to_int32():
    class Big(torch.nn.Module):
        def forward(self, x):
            return x[:, 1 : 2**40]  # slice end is a huge python int (start=1 so it is not folded away)

    ep = export.export_program(Big(), (torch.randn(1, 8),))
    ints = [a for n in ep.graph.nodes for a in n.args if isinstance(a, int)]
    assert max(ints) <= torch.iinfo(torch.int32).max


def test_dynamic_batch_export_accepts_other_batch_sizes():
    spec = models.ZOO["mlp"]
    model = spec.build()
    ep = export.export_program(model, spec.example_inputs(batch=2), dynamic_shapes=export.dynamic_batch(spec))
    x4 = spec.example_inputs(batch=4)
    with torch.no_grad():
        torch.testing.assert_close(ep.module()(*x4), model(*x4))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_low_precision_export_keeps_dtype(tmp_path, dtype):
    spec = models.ZOO["mlp"]
    model = spec.build().to(dtype)
    x = tuple(t.to(dtype) for t in spec.example_inputs())
    ep = export.export_program(model, x)
    dtypes = {p.dtype for p in ep.state_dict.values()}
    assert dtypes == {dtype}


def test_onnx_export_matches_eager(tmp_path):
    spec = models.ZOO["cnn"]
    model, x = spec.build(), spec.example_inputs()
    p = export.export_onnx(model, x, tmp_path / "cnn.onnx", input_names=spec.input_names)
    sess = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
    y = sess.run(None, {spec.input_names[0]: x[0].numpy()})[0]
    with torch.no_grad():
        np.testing.assert_allclose(y, model(*x).numpy(), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("name", sorted(probes.PROBES))
def test_probe_pairs(name):
    probe = probes.PROBES[name]
    raw = export.try_export(probe.build_raw(), probe.example_inputs())
    fix = export.try_export(probe.build_workaround(), probe.example_inputs())
    assert fix.ok, fix.error
    assert export.unsupported_by_sentis(fix.ops) == [], fix.ops
    if probe.expected_unsupported_op:
        assert raw.ok, raw.error
        assert probe.expected_unsupported_op in raw.ops
    # workaround must be numerically equivalent to the raw model in eager mode
    x = probe.example_inputs()
    with torch.no_grad():
        torch.testing.assert_close(
            probe.build_workaround()(*x), probe.build_raw()(*x), rtol=probe.rtol, atol=probe.atol
        )


def test_generate_small_subset_writes_manifest(tmp_path):
    models_dir, data_dir = tmp_path / "Models", tmp_path / "bench"
    entries = gen.generate(
        names=["linear_relu"],
        variants=["fp32_static", "fp32_dynamic", "fp16", "onnx_fp32"],
        models_root=models_dir,
        data_root=data_dir,
        asset_prefix="Assets/Models",
        include_probes=False,
    )
    m = Manifest(entries=entries)
    ids = {e.id for e in m.entries}
    assert ids == {
        "pytorch/linear_relu/fp32_static",
        "pytorch/linear_relu/fp32_dynamic",
        "pytorch/linear_relu/fp16",
        "pytorch/linear_relu/onnx_fp32",
        "pytorch/linear_relu/fp32_static+sentis_fp16",
        "pytorch/linear_relu/fp32_static+sentis_uint8",
    }
    for e in m.entries:
        assert e.export_ok, e.export_error
        assert (models_dir / e.asset_path.removeprefix("Assets/Models/")).exists()
        assert e.file_size_bytes > 0 and e.convert_time_s > 0
        for f in e.inputs:
            assert (data_dir / f.file).exists()
        assert "pytorch" in e.references
    dyn = next(e for e in m.entries if e.variant == "fp32_dynamic")
    assert dyn.dynamic and dyn.extra_input_sets and dyn.extra_input_sets[0]["inputs"][0]["shape"][0] == 4


@pytest.mark.parametrize("name", ["cnn", "mobilenet_v3_small"])
def test_symbolic_free_patch_removes_sym_size_and_keeps_outputs(name):
    spec = models.ZOO[name]
    model = spec.build()
    x = spec.example_inputs(batch=2)
    ref = model(*x)
    assert any(
        "sym_size" in op for op in export.exported_ops(export.export_program(model, x, export.dynamic_batch(spec)))
    )
    n = export.patch_global_pool(model)
    assert n >= 1
    ep = export.export_program(model, x, export.dynamic_batch(spec))
    ops = export.exported_ops(ep)
    assert not any("sym_size" in op for op in ops), ops
    torch.testing.assert_close(ep.module()(*x), ref, rtol=1e-5, atol=1e-5)
    x4 = spec.example_inputs(batch=4)
    assert ep.module()(*x4).shape[0] == 4


def test_generate_nosym_variant_only_for_pool_models(tmp_path):
    entries = gen.generate(names=["linear_relu", "cnn"], variants=["fp32_dynamic_nosym"], models_root=tmp_path / "M",
                           data_root=tmp_path / "d", asset_prefix="Assets/Models", include_probes=False)  # fmt: skip
    ids = {e.id for e in entries}
    assert ids == {"pytorch/cnn/fp32_dynamic_nosym"}
    e = entries[0]
    assert e.export_ok, e.export_error
    assert e.dynamic and e.extra_input_sets[0]["tag"] == "b4"
    assert not any("sym_size" in op for op in e.source_ops)


def test_exported_ops_reports_symbolic_arithmetic_but_not_getitem():
    # Sentis rejects `_operator.mul` (dynamic LSTM / MultiheadAttention); getitem is folded into multi-output nodes.
    spec = models.ZOO["lstm"]
    ep = export.export_program(spec.build(), spec.example_inputs(batch=2), export.dynamic_batch(spec))
    ops = export.exported_ops(ep)
    assert "_operator.mul" in ops
    assert "_operator.getitem" not in ops
    assert "_operator.mul" in export.unsupported_by_sentis(ops)


@pytest.mark.parametrize("dim", ["batch", "seq"])
def test_transformer_patch_removes_symbolic_shapes_and_keeps_outputs(dim):
    spec = models.ZOO["transformer"]
    model = spec.build()
    dyn = export.dynamic_batch(spec) if dim == "batch" else export.dynamic_seq(spec)
    x = spec.example_inputs(batch=2) if dim == "batch" else spec.example_inputs(batch=1, seq=20)
    before = export.exported_ops(export.export_program(model, x, dyn))
    assert any("sym_size" in op or op.startswith("_operator.") for op in before)
    refs = {k: model(*v) for k, v in {"x": x, "b4": spec.example_inputs(batch=4),
                                       "s32": spec.example_inputs(batch=1, seq=32)}.items()}  # fmt: skip
    assert export.patch_transformer_encoder(model) == 2
    ep = export.export_program(model, x, dyn)
    ops = export.exported_ops(ep)
    assert not any("sym_size" in op or op.startswith("_operator.") for op in ops), ops
    assert not export.unsupported_by_sentis(ops)
    torch.testing.assert_close(ep.module()(*x), refs["x"], rtol=1e-5, atol=1e-5)
    other = "b4" if dim == "batch" else "s32"
    xo = spec.example_inputs(batch=4) if dim == "batch" else spec.example_inputs(batch=1, seq=32)
    torch.testing.assert_close(ep.module()(*xo), refs[other], rtol=1e-5, atol=1e-5)


def test_generate_symbolic_free_variants(tmp_path):
    entries = gen.generate(names=["linear_relu", "cnn", "transformer"],
                           variants=["fp32_dynamic_nosym", "fp32_dynamic_seq_nosym"], models_root=tmp_path / "M",
                           data_root=tmp_path / "d", asset_prefix="Assets/Models", include_probes=False)  # fmt: skip
    by_id = {e.id: e for e in entries}
    assert set(by_id) == {"pytorch/cnn/fp32_dynamic_nosym", "pytorch/transformer/fp32_dynamic_nosym",
                          "pytorch/transformer/fp32_dynamic_seq_nosym"}  # fmt: skip
    for e in by_id.values():
        assert e.export_ok, e.export_error
        assert not any("sym_size" in op or op.startswith("_operator.") for op in e.source_ops), e.source_ops
    assert by_id["pytorch/transformer/fp32_dynamic_seq_nosym"].extra_input_sets[0]["tag"] == "s32"
    assert by_id["pytorch/transformer/fp32_dynamic_nosym"].extra_input_sets[0]["tag"] == "b4"


def test_lstm_patch_allows_dynamic_batch():
    spec = models.ZOO["lstm"]
    model = spec.build()
    x2, x4 = spec.example_inputs(batch=2), spec.example_inputs(batch=4)
    ref2, ref4 = model(*x2), model(*x4)
    assert export.patch_lstm(model) == 1
    ep = export.export_program(model, x2, export.dynamic_batch(spec))
    ops = export.exported_ops(ep)
    assert not any("sym_size" in op or op.startswith("_operator.") for op in ops), ops
    torch.testing.assert_close(ep.module()(*x2), ref2, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(ep.module()(*x4), ref4, rtol=1e-5, atol=1e-5)
