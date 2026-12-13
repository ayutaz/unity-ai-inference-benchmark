from pytorch import compat


def test_report_lists_ops_and_unsupported():
    r = compat.report(models=["linear_relu"], probes=["fft_rfft"])
    assert r["torch"] and r["sentis_supported_torch"] == "2.9.1"
    lin = r["models"]["linear_relu"]
    assert lin["ok"] and "torch.ops.aten.relu.default" in lin["ops"] and lin["unsupported"] == []
    fft = r["probes"]["fft_rfft"]
    assert fft["ok"] and any("_fft_r2c" in op for op in fft["unsupported"])


def test_diff_between_reports():
    base = {"models": {"a": {"ok": True, "ops": ["x", "y"], "unsupported": []}}}
    new = {"models": {"a": {"ok": True, "ops": ["x", "z"], "unsupported": ["z"]}}}
    d = compat.diff(base, new)
    assert d["models"]["a"] == {
        "added_ops": ["z"],
        "removed_ops": ["y"],
        "newly_unsupported": ["z"],
        "ok_changed": False,
    }
