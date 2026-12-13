import json

import numpy as np
import pytest

from common import manifest, npyio


def _entry(**kw):
    base = dict(
        id="pytorch/mlp/fp32_static",
        track="pytorch",
        model="mlp",
        variant="fp32_static",
        format="pt2",
        precision="fp32",
        asset_path="Assets/Models/pytorch/mlp/fp32_static.pt2",
        inputs=[manifest.TensorSpec(name="x", shape=[1, 16], dtype="float32", file="pytorch/mlp/input_x.npy")],
        outputs=[manifest.TensorSpec(name="out", shape=[1, 10], dtype="float32")],
        references={"pytorch": ["pytorch/mlp/ref_pytorch_0.npy"]},
    )
    base.update(kw)
    return manifest.ModelEntry(**base)


class TestManifest:
    def test_roundtrip(self, tmp_path):
        m = manifest.Manifest(entries=[_entry()], meta={"seed": 42})
        p = tmp_path / "manifest.json"
        m.save(p)
        loaded = manifest.Manifest.load(p)
        assert loaded.entries[0] == m.entries[0]
        assert loaded.meta["seed"] == 42

    def test_json_layout_is_unity_friendly(self, tmp_path):
        p = tmp_path / "manifest.json"
        manifest.Manifest(entries=[_entry()]).save(p)
        raw = json.loads(p.read_text(encoding="utf-8"))
        e = raw["entries"][0]
        # Unity JsonUtility cannot read dictionaries: references must be a list of {runtime, files}
        assert e["references"] == [{"runtime": "pytorch", "files": ["pytorch/mlp/ref_pytorch_0.npy"]}]
        assert e["inputs"][0]["shape"] == [1, 16]

    def test_upsert_replaces_same_id(self):
        m = manifest.Manifest(entries=[_entry()])
        m.upsert(_entry(precision="fp16"))
        assert len(m.entries) == 1
        assert m.entries[0].precision == "fp16"

    def test_merge_keeps_other_tracks(self, tmp_path):
        p = tmp_path / "manifest.json"
        manifest.Manifest(entries=[_entry(id="litert/cnn/fp32", track="litert")]).save(p)
        manifest.merge_into(p, [_entry()], track="pytorch")
        ids = [e.id for e in manifest.Manifest.load(p).entries]
        assert ids == ["litert/cnn/fp32", "pytorch/mlp/fp32_static"]

    def test_merge_replaces_whole_track(self, tmp_path):
        p = tmp_path / "manifest.json"
        manifest.Manifest(entries=[_entry(id="pytorch/old/x")]).save(p)
        manifest.merge_into(p, [_entry()], track="pytorch")
        assert [e.id for e in manifest.Manifest.load(p).entries] == ["pytorch/mlp/fp32_static"]

    def test_failed_entry_keeps_error(self, tmp_path):
        p = tmp_path / "m.json"
        manifest.Manifest(entries=[_entry(export_ok=False, export_error="boom")]).save(p)
        e = manifest.Manifest.load(p).entries[0]
        assert e.export_ok is False and e.export_error == "boom"


class TestNpy:
    @pytest.mark.parametrize("dtype", [np.float32, np.int8, np.uint8, np.int32, np.int64])
    def test_save_load(self, tmp_path, dtype):
        a = (np.arange(24) % 100).astype(dtype).reshape(2, 3, 4)
        p = tmp_path / "a.npy"
        npyio.save(p, a)
        b = np.load(p)
        assert b.dtype == dtype
        np.testing.assert_array_equal(a, b)

    def test_save_forces_little_endian_c_order(self, tmp_path):
        a = np.asfortranarray(np.arange(6, dtype=">f4").reshape(2, 3))
        p = tmp_path / "a.npy"
        npyio.save(p, a)
        raw = p.read_bytes()
        header = raw[10 : 10 + int.from_bytes(raw[8:10], "little")].decode("latin1")
        assert "'<f4'" in header and "'fortran_order': False" in header
        np.testing.assert_array_equal(np.load(p), a)


def test_sentis_quantized_variants_share_asset_and_references():
    from common.manifest import ModelEntry, TensorSpec, sentis_quantized_variants

    base = ModelEntry(id="litert/mlp/fp32", track="litert", model="mlp", variant="fp32", format="tflite",
                      precision="fp32", asset_path="Assets/Models/litert/mlp/fp32.tflite",
                      inputs=[TensorSpec("input", [1, 64], "float32", "x.npy")], references={"keras": ["k.npy"]})  # fmt: skip
    vs = sentis_quantized_variants(base)
    assert [v.id for v in vs] == ["litert/mlp/fp32+sentis_fp16", "litert/mlp/fp32+sentis_uint8"]
    assert [v.sentis_quantize for v in vs] == ["Float16", "Uint8"]
    assert all(v.asset_path == base.asset_path and v.references == base.references for v in vs)
    assert vs[1].precision == "sentis_uint8" and vs[1].category == "model"
    vs[0].references["x"] = ["y"]
    assert "x" not in base.references  # deep copies
