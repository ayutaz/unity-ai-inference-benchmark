import pytest

from common import native_bench
from litert import generate as lgen
from pytorch import generate as pgen


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    root = tmp_path_factory.mktemp("nb")
    models_root, data_root = root / "Models", root / "bench"
    entries = lgen.generate(["linear_relu"], models_root, data_root, "Assets/Models", include_signature=False,
                            variants=["fp32", "int8_int8_io"])  # fmt: skip
    entries += pgen.generate(["linear_relu"], ["fp32_static", "onnx_fp32"], models_root, data_root, "Assets/Models",
                             include_probes=False)  # fmt: skip
    return entries, models_root, data_root


def test_runs_every_runtime(tiny):
    entries, models_root, data_root = tiny
    cfg = native_bench.Config(warmup=2, iterations=5, trials=2, threads=[1])
    recs = native_bench.run(entries, models_root, data_root, cfg, asset_prefix="Assets/Models")
    by = {(r["id"], r["runtime"]) for r in recs if r["ok"]}
    assert ("litert/linear_relu/fp32", "litert") in by
    assert ("litert/linear_relu/int8_int8_io", "litert") in by
    assert ("litert/linear_relu/onnx_fp32", "onnxruntime") in by
    assert ("pytorch/linear_relu/onnx_fp32", "onnxruntime") in by
    assert ("pytorch/linear_relu/fp32_static", "torch_export") in by
    r = next(r for r in recs if r["id"] == "litert/linear_relu/fp32")
    assert r["latency_ms"]["n"] == 10 and r["latency_ms"]["n_trials"] == 2
    assert r["load_ms"] > 0 and r["first_ms"] > 0 and r["threads"] == 1
    assert r["max_abs_vs_reference"] < 1e-4  # native run reproduces the stored reference


def test_failures_are_recorded(tiny, tmp_path):
    entries, _, data_root = tiny
    recs = native_bench.run(entries[:1], tmp_path / "missing", data_root, native_bench.Config(1, 1, 1, [1]),
                            asset_prefix="Assets/Models")  # fmt: skip
    assert recs and not recs[0]["ok"] and recs[0]["error"]
