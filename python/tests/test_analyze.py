import json

import pytest

from common import analyze


def _lat(p50, mean=None):
    return {"n": 10, "mean": mean or p50, "std": 0.1, "min": p50, "max": p50, "p50": p50, "p95": p50 * 1.1,
            "p99": p50 * 1.2, "nTrials": 5, "trialMeanStd": 0.01, "trialMeans": [p50] * 5, "available": True}  # fmt: skip


def _mem(vram, priv=100):
    return {"processPrivateBytes": priv, "processWorkingSetBytes": priv, "unityAllocatedBytes": 0, "unityReservedBytes": 0,
            "monoUsedBytes": 0, "vramLocalBytes": vram, "vramNonLocalBytes": 0, "vramNote": ""}  # fmt: skip


REPORT = {
    "environment": {"runner": "editor", "graphicsDeviceName": "NVIDIA", "hardwareGpu": True, "scriptingBackend": "Mono"},
    "config": {"warmup": 20, "iterations": 100, "trials": 5},
    "models": [
        {
            "id": "pytorch/mlp/fp32_static", "track": "pytorch", "model": "mlp", "variant": "fp32_static", "format": "pt2",
            "precision": "fp32", "category": "model", "task": "classification", "exportOk": True, "exportError": "",
            "sourceFileBytes": 1000, "sentisSerializedBytes": 800,
            "import": {"attempted": True, "ok": True, "times": _lat(50.0), "errors": [], "warnings": ["w"]},
            "loadOk": True, "loadError": "", "load": _lat(2.0), "memBeforeLoad": _mem(10), "memAfterLoad": _mem(10),
            "graph": {"layerCount": 5, "constantCount": 6, "constantBytes": 700,
                      "layerHistogram": [{"op": "MatMul", "count": 3}, {"op": "Relu", "count": 2}], "inputs": [], "outputs": []},
            "runs": [
                {"backend": "CPU", "inputTag": "b1", "ok": True, "skipped": False, "error": "", "workerCreateMs": 1.0,
                 "firstInferenceMs": 3.0, "schedule": _lat(0.1), "resident": _lat(0.5), "e2e": _lat(0.6),
                 "download": _lat(0.01), "gpu": {"available": False}, "gpuNote": "CPU backend",
                 "gcAllocBytesPerSchedule": 0.0, "gcAllocBytesPerInferenceWithDownload": 64.0,
                 "memBefore": _mem(1000, 100), "memAfterWorker": _mem(1500, 300), "memAfterRun": _mem(1500, 350),
                 "errors": [{"reference": "pytorch", "outputIndex": 0, "comparable": True, "mae": 1e-7, "rmse": 2e-7,
                             "maxAbs": 5e-7, "top1": 1.0, "hasNan": False, "note": ""},
                            {"reference": "onnxruntime", "outputIndex": 0, "comparable": True, "mae": 2e-7, "rmse": 3e-7,
                             "maxAbs": 6e-7, "top1": 1.0, "hasNan": False, "note": ""}]},
                {"backend": "GPUCompute", "inputTag": "b1", "ok": False, "skipped": True, "error": "GPU unavailable"},
            ],
        },
        {"id": "pytorch/x/raw", "track": "pytorch", "model": "x", "variant": "raw", "format": "pt2", "precision": "fp32",
         "category": "probe", "exportOk": True, "import": {"attempted": True, "ok": False, "errors": ["boom is not supported"]},
         "loadOk": False, "loadError": "no ModelAsset", "runs": []},
    ],
}  # fmt: skip


@pytest.fixture
def report_file(tmp_path):
    p = tmp_path / "unity_editor_x.json"
    p.write_text(json.dumps(REPORT), encoding="utf-8")
    return p


def test_model_rows(report_file):
    rows = analyze.model_rows(analyze.load_report(report_file))
    r = rows[0]
    assert r["id"] == "pytorch/mlp/fp32_static" and r["runner"] == "editor"
    assert r["import_ok"] and r["import_p50_ms"] == 50.0 and r["load_p50_ms"] == 2.0
    assert r["layer_count"] == 5 and r["top_ops"] == "MatMul:3 Relu:2"
    assert rows[1]["import_ok"] is False and "boom" in rows[1]["import_error"]


def test_run_rows(report_file):
    rows = analyze.run_rows(analyze.load_report(report_file))
    cpu = next(r for r in rows if r["backend"] == "CPU")
    assert cpu["resident_p50_ms"] == 0.5 and cpu["e2e_p50_ms"] == 0.6 and cpu["schedule_p50_ms"] == 0.1
    assert cpu["vram_worker_delta_mb"] == pytest.approx(500 / 2**20)
    assert cpu["ram_worker_delta_mb"] == pytest.approx(200 / 2**20)
    assert cpu["maxabs_pytorch"] == 5e-7 and cpu["maxabs_onnxruntime"] == 6e-7 and cpu["top1_pytorch"] == 1.0
    gpu = next(r for r in rows if r["backend"] == "GPUCompute")
    assert gpu["status"] == "skipped" and gpu["resident_p50_ms"] is None


def test_success_matrix(report_file):
    rep = analyze.load_report(report_file)
    m = analyze.success_summary(analyze.model_rows(rep), analyze.run_rows(rep))
    assert m["import"] == {"ok": 1, "total": 2}
    assert m["inference"]["CPU"] == {"ok": 1, "total": 1}
    assert m["inference"]["GPUCompute"] == {"ok": 0, "total": 0, "skipped": 1}


def test_markdown_table():
    md = analyze.markdown_table([{"a": 1, "b": 0.123456}, {"a": 2, "b": None}], ["a", "b"])
    lines = md.splitlines()
    assert lines[0] == "| a | b |" and lines[1] == "|---|---|"
    assert lines[2] == "| 1 | 0.1235 |" and lines[3] == "| 2 | - |"


def test_markdown_report_sections(report_file):
    rep = analyze.load_report(report_file)
    md = analyze.markdown_report(analyze.model_rows(rep), analyze.run_rows(rep), "editor")
    assert "## pytorch" in md
    assert "pytorch/mlp/fp32_static" in md and "boom is not supported" in md
    assert "skipped" in md  # GPU rows are reported as skipped, never with numbers
    assert "### graph structure" in md and "MatMul:3 Relu:2" in md


def test_status_matrix_marks_import_and_cpu_failures():
    models = [
        {"id": "t/a/v1", "track": "t", "model": "a", "variant": "v1", "category": "model", "import_ok": True},
        {"id": "t/a/v2", "track": "t", "model": "a", "variant": "v2", "category": "model", "import_ok": False},
        {"id": "t/b/v1", "track": "t", "model": "b", "variant": "v1", "category": "model", "import_ok": True},
    ]
    runs = [
        {"id": "t/a/v1", "backend": "CPU", "input": "b1", "status": "ok"},
        {"id": "t/b/v1", "backend": "CPU", "input": "b1", "status": "failed"},
    ]
    md = analyze.status_matrix(models, runs, "t")
    lines = md.splitlines()
    assert lines[0] == "| model | v1 | v2 |"
    assert lines[2] == "| a | ✅ | ❌ import |"
    assert lines[3] == "| b | ⚠️ CPU failed | - |"


def test_gc_columns_blanked_when_recorder_reports_nothing():
    # DownloadToArray always allocates the output array, so all-zero GC with download means
    # the recorder was unavailable (e.g. release player), not zero allocations.
    rows = [
        {"status": "ok", "gc_bytes_per_schedule": 0, "gc_bytes_per_inference_with_download": 0},
        {"status": "failed", "gc_bytes_per_schedule": None, "gc_bytes_per_inference_with_download": None},
        {"status": "ok", "gc_bytes_per_schedule": 0, "gc_bytes_per_inference_with_download": 0},
    ]
    assert analyze.blank_unmeasured_gc(rows) is True
    assert all(r["gc_bytes_per_schedule"] is None and r["gc_bytes_per_inference_with_download"] is None for r in rows)


def test_gc_columns_kept_when_any_allocation_seen():
    rows = [
        {"status": "ok", "gc_bytes_per_schedule": 0, "gc_bytes_per_inference_with_download": 4032},
        {"status": "ok", "gc_bytes_per_schedule": 0, "gc_bytes_per_inference_with_download": 0},
    ]
    assert analyze.blank_unmeasured_gc(rows) is False
    assert rows[0]["gc_bytes_per_inference_with_download"] == 4032


def test_status_matrix_player_without_import_step():
    # The player never imports: import_ok is None for every entry, the model is either loaded or not in the build.
    base = {"track": "t", "model": "m", "category": "model", "import_ok": None, "export_ok": True}
    models = [
        dict(base, id="t/m/a", variant="a", load_ok=True),
        dict(base, id="t/m/b", variant="b", load_ok=False),
        dict(base, id="t/m/c", variant="c", load_ok=False, export_ok=False),
        dict(base, id="t/m/d", variant="d", load_ok=True),
    ]
    runs = [
        {"id": "t/m/a", "backend": "CPU", "input": "b1", "status": "ok"},
        {"id": "t/m/d", "backend": "CPU", "input": "b1", "status": "failed"},
    ]
    table = analyze.status_matrix(models, runs, "t")
    row = [line for line in table.splitlines() if line.startswith("| m ")][0]
    assert row == "| m | ✅ | not in build | ❌ export | ⚠️ CPU failed |"


def test_merge_reports_replaces_and_appends_by_id():
    cfg = {"warmup": 20, "iterations": 100, "trials": 5}
    base = {"environment": {"x": 1}, "config": cfg, "models": [{"id": "a", "v": 1}, {"id": "b", "v": 1}]}
    patch = {"environment": {"x": 2}, "config": cfg, "models": [{"id": "b", "v": 2}, {"id": "c", "v": 2}]}
    merged = analyze.merge_reports(base, [("patch.json", patch)])
    assert [(m["id"], m["v"]) for m in merged["models"]] == [("a", 1), ("b", 2), ("c", 2)]
    assert merged["environment"] == {"x": 1}
    assert merged["merged_from"] == ["patch.json"]


def test_merge_reports_rejects_different_protocol():
    base = {"config": {"warmup": 20, "iterations": 100, "trials": 5}, "models": []}
    patch = {"config": {"warmup": 2, "iterations": 10, "trials": 1}, "models": []}
    with pytest.raises(ValueError):
        analyze.merge_reports(base, [("p.json", patch)])
