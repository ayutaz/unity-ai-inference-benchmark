import numpy as np
import pytest
from PIL import Image

from common import realimages as ri
from common.manifest import ModelEntry, TensorSpec


def test_imagenette_mapping_matches_torchvision_categories():
    from torchvision.models import ResNet18_Weights

    categories = ResNet18_Weights.IMAGENET1K_V1.meta["categories"]
    assert len(ri.IMAGENETTE) == 10
    for wnid, (index, name) in ri.IMAGENETTE.items():
        assert wnid.startswith("n") and len(wnid) == 9
        assert categories[index] == name


def _fake_tree(root, classes=("n01440764", "n02102040", "n02979186"), per_class=5):
    for c in classes:
        (root / c).mkdir(parents=True)
        for i in range(per_class):
            Image.new("RGB", (40 + i, 30), (i * 10, 0, 0)).save(root / c / f"img_{i}.JPEG")


def test_select_images_is_balanced_and_deterministic(tmp_path):
    _fake_tree(tmp_path)
    a = ri.select_images(tmp_path, per_class=2, seed=42)
    assert len(a) == 6
    assert sorted({w for _, w in a}) == ["n01440764", "n02102040", "n02979186"]
    assert all(sum(w == c for _, w in a) == 2 for c in {w for _, w in a})
    assert a == ri.select_images(tmp_path, per_class=2, seed=42)
    with pytest.raises(ValueError):
        ri.select_images(tmp_path, per_class=6, seed=42)


def test_preprocess_keras_is_nhwc_in_minus_one_to_one():
    img = Image.new("RGB", (300, 200), (255, 0, 128))
    x = ri.preprocess_keras(img)
    assert x.shape == (224, 224, 3) and x.dtype == np.float32
    np.testing.assert_allclose(x[0, 0], [1.0, -1.0, 128 / 127.5 - 1], atol=1e-6)


def test_preprocess_torch_uses_official_transforms():
    img = Image.new("RGB", (160, 213), (124, 116, 104))  # ~ImageNet mean colour
    x = ri.preprocess_torch(img, "resnet18")
    assert x.shape == (3, 224, 224) and x.dtype == np.float32
    assert np.abs(x).max() < 0.05  # normalised by the ImageNet mean/std


def test_eval_metrics_agreement_accuracy_and_error():
    ref = np.eye(4, dtype=np.float32)
    out = ref.copy()
    out[1] = [0.0, 0.2, 0.9, 0.0]  # sample 1 flips to class 2
    m = ri.eval_metrics(out, {"pytorch": ref}, labels=np.array([0, 1, 2, 2]))
    assert m["count"] == 4
    assert m["top1_agree_pytorch"] == pytest.approx(0.75)
    assert m["maxabs_pytorch"] == pytest.approx(0.9)
    assert m["top1_acc"] == pytest.approx(0.5)  # predictions 0,2,2,3 vs labels 0,1,2,2
    assert m["ref_top1_acc_pytorch"] == pytest.approx(0.75)


def _entry(model, track="pytorch", variant="fp32_static", dtype="float32", ok=True):
    return ModelEntry(id=f"{track}/{model}/{variant}", track=track, model=model, variant=variant, format="pt2",
                      precision="fp32", asset_path="x", inputs=[TensorSpec("x", [1, 3, 224, 224], dtype, "f.npy")],
                      export_ok=ok)  # fmt: skip


def test_eval_targets_select_float_input_image_classifiers():
    entries = [
        _entry("resnet18"),
        _entry("resnet18", variant="broken", ok=False),
        _entry("cnn"),
        _entry("mobilenet_v2", track="litert", variant="int8_int8_io", dtype="int8"),
        _entry("mobilenet_v2", track="litert", variant="fp16"),
    ]
    assert [e.id for e in ri.eval_targets(entries)] == ["pytorch/resnet18/fp32_static", "litert/mobilenet_v2/fp16"]


def test_eval_set_survives_manifest_roundtrip():
    e = _entry("resnet18")
    e.eval_set = {"tag": "imagenette", "count": 3, "input": {"name": "x", "shape": [3, 3, 224, 224],
                  "dtype": "float32", "file": "realimages/x.npy"}, "labels_file": "realimages/labels.npy",
                  "references": {"pytorch": "pytorch/resnet18/eval_pytorch.npy"}}  # fmt: skip
    back = ModelEntry.from_json(e.to_json())
    assert back.eval_set == e.eval_set


def test_imagenette_mapping_covers_the_downloaded_classes():
    val = ri.CACHE / "imagenette2-160" / "val"
    if not val.is_dir():
        pytest.skip("Imagenette not downloaded (uv run python -m common.realimages)")
    assert sorted(p.name for p in val.iterdir() if p.is_dir()) == sorted(ri.IMAGENETTE)


def test_score_report_reads_unity_outputs(tmp_path):
    import json

    from common import npyio
    from common.manifest import Manifest

    data, raw = tmp_path / "data", tmp_path / "raw"
    ref = np.eye(4, dtype=np.float32)
    npyio.save(data / "r.npy", ref)
    npyio.save(data / "labels.npy", np.array([0, 1, 2, 0]))
    e = _entry("resnet18")
    e.eval_set = {"tag": "imagenette", "count": 4, "input": {"name": "x", "shape": [4, 4], "dtype": "float32", "file": "x.npy"},
                  "labels_file": "labels.npy", "references": {"pytorch": "r.npy"}}  # fmt: skip
    out = ref.copy()
    out[3] = [0, 0, 0, 1]
    npyio.save(raw / "eval_editor_outputs" / "o.npy", out)
    report = {"environment": {"runner": "editor"}, "runs": [
        {"id": e.id, "backend": "CPU", "ok": True, "outputFile": "o.npy", "count": 4},
        {"id": e.id, "backend": "GPUCompute", "ok": False, "skipped": True, "error": "GPU unavailable"},
    ]}  # fmt: skip
    (raw / "eval_editor.json").write_text(json.dumps(report), encoding="utf-8")

    rows = ri.score_report(raw / "eval_editor.json", Manifest(entries=[e]), data)
    assert [r["backend"] for r in rows] == ["CPU", "GPUCompute"]
    cpu, gpu = rows
    assert cpu["status"] == "ok" and cpu["model"] == "resnet18"
    assert cpu["top1_agree_pytorch"] == pytest.approx(1.0)  # ref sample 3 argmax is 3 as well
    assert cpu["top1_acc"] == pytest.approx(0.75)
    assert gpu["status"] == "skipped" and "top1_acc" not in gpu
