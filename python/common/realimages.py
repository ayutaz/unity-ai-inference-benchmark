"""Real-image evaluation set (Imagenette) for the pretrained image classifiers.

The benchmark inputs are seeded noise, so Top-1 on them says little. This module picks ``per_class`` validation images
of each of the 10 Imagenette classes, preprocesses them per framework, computes reference outputs and attaches an
``eval_set`` to every matching manifest entry. Unity runs each image once (``BenchmarkCli.RunEval``) and
``eval_metrics`` compares the outputs: Top-1 agreement with each reference, accuracy against the labels, max abs error.

Images are downloaded to ``.cache/imagenette`` and never committed (Imagenette is a subset of ImageNet; only
aggregate numbers are published).

    uv run python -m common.realimages            # after pytorch.generate / litert.generate
"""

from __future__ import annotations

import argparse
import json
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

from common import npyio, paths
from common.manifest import Manifest, ModelEntry
from common.seeding import SEED

URL = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz"
CACHE = paths.REPO / ".cache" / "imagenette"
TAG = "imagenette"

# Imagenette WNID -> (ImageNet-1k class index, torchvision category name)
IMAGENETTE: dict[str, tuple[int, str]] = {
    "n01440764": (0, "tench"),
    "n02102040": (217, "English springer"),
    "n02979186": (482, "cassette player"),
    "n03000684": (491, "chain saw"),
    "n03028079": (497, "church"),
    "n03394916": (566, "French horn"),
    "n03417042": (569, "garbage truck"),
    "n03425413": (571, "gas pump"),
    "n03445777": (574, "golf ball"),
    "n03888257": (701, "parachute"),
}

# models evaluated per track; "pretrained" ones are also scored against the labels
EVAL_MODELS = {
    "pytorch": {"resnet18", "mobilenet_v3_small"},
    "litert": {"mobilenet_v2", "mobilenet_v3_small", "efficientnet_lite0"},
}
PRETRAINED = {"resnet18", "mobilenet_v2", "mobilenet_v3_small"}
TORCH_WEIGHTS = {"resnet18": "ResNet18_Weights", "mobilenet_v3_small": "MobileNet_V3_Small_Weights"}


def download(dest: Path = CACHE) -> Path:
    """Fetch and extract Imagenette (160 px) once; returns the ``val`` directory."""
    val = dest / "imagenette2-160" / "val"
    if val.is_dir():
        return val
    dest.mkdir(parents=True, exist_ok=True)
    archive = dest / "imagenette2-160.tgz"
    if not archive.exists():
        urllib.request.urlretrieve(URL, archive)  # noqa: S310 (fixed https URL)
    with tarfile.open(archive) as tf:
        tf.extractall(dest, filter="data")
    return val


def select_images(root: Path, per_class: int, seed: int = SEED) -> list[tuple[Path, str]]:
    """``per_class`` images of every class directory under ``root`` (sorted, then a seeded choice)."""
    rng = np.random.default_rng(seed)
    out = []
    for cls in sorted(p for p in Path(root).iterdir() if p.is_dir()):
        files = sorted(p for p in cls.iterdir() if p.suffix.lower() in (".jpeg", ".jpg", ".png"))
        if len(files) < per_class:
            raise ValueError(f"{cls.name}: {len(files)} images < {per_class}")
        pick = sorted(rng.choice(len(files), size=per_class, replace=False))
        out += [(files[i], cls.name) for i in pick]
    return out


def preprocess_torch(img: Image.Image, model: str) -> np.ndarray:
    """The official torchvision transforms of the model's weights (resize 256, crop 224, ImageNet normalisation)."""
    import torchvision

    weights = getattr(torchvision.models, TORCH_WEIGHTS.get(model, "ResNet18_Weights")).IMAGENET1K_V1
    return weights.transforms()(img.convert("RGB")).numpy().astype(np.float32)


def preprocess_keras(img: Image.Image, size: int = 224) -> np.ndarray:
    """Centre square crop, bilinear resize, scale to [-1, 1] (MobileNet preprocessing; NHWC)."""
    img = img.convert("RGB")
    w, h = img.size
    s = min(w, h)
    img = img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize(
        (size, size), Image.BILINEAR
    )
    return (np.asarray(img, dtype=np.float32) / 127.5 - 1.0).astype(np.float32)


def eval_metrics(outputs: np.ndarray, refs: dict[str, np.ndarray], labels: np.ndarray | None = None) -> dict:
    """Top-1 agreement and max abs error against each reference; accuracy of outputs and references vs labels."""
    outputs = np.asarray(outputs, dtype=np.float64).reshape(len(outputs), -1)
    pred = outputs.argmax(1)
    m: dict = {"count": len(outputs)}
    for name, ref in refs.items():
        ref = np.asarray(ref, dtype=np.float64).reshape(len(outputs), -1)
        m[f"top1_agree_{name}"] = float((pred == ref.argmax(1)).mean())
        m[f"maxabs_{name}"] = float(np.abs(outputs - ref).max())
        if labels is not None:
            m[f"ref_top1_acc_{name}"] = float((ref.argmax(1) == labels).mean())
    if labels is not None:
        m["top1_acc"] = float((pred == labels).mean())
    return m


def eval_targets(entries: list[ModelEntry]) -> list[ModelEntry]:
    """Exported image classifiers of ``EVAL_MODELS`` with a single float32 input."""
    return [
        e for e in entries
        if e.export_ok and e.model in EVAL_MODELS.get(e.track, ()) and len(e.inputs) == 1 and e.inputs[0].dtype == "float32"
    ]  # fmt: skip


def _check_rebuilt(out: np.ndarray, ref_file: Path, what: str) -> None:
    ref = np.load(ref_file)
    err = float(np.abs(out.reshape(ref.shape) - ref).max())
    if err > 1e-4:
        raise RuntimeError(f"{what}: rebuilt model differs from the stored reference (max abs {err:.3g})")


def _torch_outputs(model_name: str, x: np.ndarray, check: ModelEntry, data_root: Path) -> np.ndarray:
    import torch

    from pytorch import models

    m = models.ZOO[model_name].build().eval()
    with torch.no_grad():
        _check_rebuilt(m(torch.from_numpy(np.load(data_root / check.inputs[0].file))).numpy(),
                       data_root / check.references["pytorch"][0], check.id)  # fmt: skip
        return np.concatenate([m(torch.from_numpy(x[i : i + 25])).numpy() for i in range(0, len(x), 25)])


def _keras_outputs(model_name: str, x: np.ndarray, check: ModelEntry, data_root: Path) -> np.ndarray:
    from litert import models

    m = models.ZOO[model_name].build()
    _check_rebuilt(np.asarray(m(np.load(data_root / check.inputs[0].file), training=False)),
                   data_root / check.references["keras"][0], check.id)  # fmt: skip
    return np.concatenate([np.asarray(m(x[i : i + 25], training=False)) for i in range(0, len(x), 25)])


def _litert_outputs(tflite: Path, x: np.ndarray) -> np.ndarray:
    from ai_edge_litert.interpreter import Interpreter

    it = Interpreter(model_path=str(tflite))
    it.allocate_tensors()
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    res = []
    for i in range(len(x)):
        it.set_tensor(inp["index"], x[i : i + 1])
        it.invoke()
        res.append(it.get_tensor(out["index"]).copy())
    return np.concatenate(res)


def _stack_inputs(track: str, model: str, images: list[Image.Image]) -> np.ndarray:
    if track == "pytorch":
        return np.stack([preprocess_torch(im, model) for im in images])
    return np.stack([preprocess_keras(im) for im in images])


def attach(manifest: Manifest, images: list[tuple[Path, str]], data_root: Path, models_root: Path) -> list[str]:
    """Write inputs / labels / references for the evaluation set and set ``eval_set`` on every target entry."""
    targets = eval_targets(manifest.entries)
    labels = np.array([IMAGENETTE[w][0] for _, w in images], dtype=np.int64)
    rel = Path("realimages")
    npyio.save(data_root / rel / "labels.npy", labels)
    pil = [Image.open(p) for p, _ in images]
    stacked: dict[str, str] = {}
    refs: dict[tuple, str] = {}
    done = []
    for e in targets:
        if e.track == "pytorch":
            key = f"nchw_{e.model}"  # torchvision transforms differ per weights
            ref_name, base = "pytorch", f"pytorch/{e.model}/fp32_static"
        else:
            key = "nhwc"
            ref_name, base = "keras", f"litert/{e.model}/fp32"
        if key not in stacked:
            stacked[key] = (rel / f"{TAG}_{key}.npy").as_posix()
            npyio.save(data_root / stacked[key], _stack_inputs(e.track, e.model, pil))
        x = np.load(data_root / stacked[key])
        check = next(c for c in manifest.entries if c.id == base)
        entry_refs = {}
        if (ref_name, e.model) not in refs:
            out = (
                _torch_outputs(e.model, x, check, data_root)
                if ref_name == "pytorch"
                else _keras_outputs(e.model, x, check, data_root)
            )
            refs[(ref_name, e.model)] = f"{e.track}/{e.model}/eval_{ref_name}.npy"
            npyio.save(data_root / refs[(ref_name, e.model)], out)
        entry_refs[ref_name] = refs[(ref_name, e.model)]
        if e.format == "tflite":
            asset = Path(e.asset_path).relative_to(paths.ASSET_PREFIX)
            if ("litert", str(asset)) not in refs:
                refs[("litert", str(asset))] = f"{e.track}/{e.model}/eval_litert_{asset.stem}.npy"
                npyio.save(data_root / refs[("litert", str(asset))], _litert_outputs(models_root / asset, x))
            entry_refs["litert"] = refs[("litert", str(asset))]
        e.eval_set = {
            "tag": TAG, "count": len(images),
            "input": {"name": e.inputs[0].name, "shape": list(x.shape), "dtype": "float32", "file": stacked[key]},
            "labels_file": (rel / "labels.npy").as_posix() if e.model in PRETRAINED else "",
            "references": entry_refs,
        }  # fmt: skip
        done.append(e.id)
    return done


def score_report(report_path: Path, manifest: Manifest, data_root: Path) -> list[dict]:
    """One row per Unity eval run (``BenchmarkCli.RunEval`` / Player ``-uaibEval``) with ``eval_metrics`` columns."""
    report_path = Path(report_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    outputs_dir = report_path.parent / f"{report_path.stem}_outputs"
    by_id = {e.id: e for e in manifest.entries}
    rows = []
    for run in report.get("runs", []):
        e = by_id.get(run["id"])
        row = {
            "id": run["id"],
            "backend": run.get("backend", ""),
            "runner": report.get("environment", {}).get("runner", ""),
        }
        if e is not None:
            row |= {
                "track": e.track,
                "model": e.model,
                "variant": e.variant,
                "format": e.format,
                "precision": e.precision,
            }
        if run.get("ok") and e is not None and e.eval_set:
            ev = e.eval_set
            refs = {k: np.load(data_root / f) for k, f in ev["references"].items()}
            labels = np.load(data_root / ev["labels_file"]) if ev.get("labels_file") else None
            row |= {"status": "ok", **eval_metrics(np.load(outputs_dir / run["outputFile"]), refs, labels)}
        else:
            row |= {"status": "skipped" if run.get("skipped") else "failed", "error": run.get("error", "")}
        rows.append(row)
    return rows


def reference_rows(manifest: Manifest, data_root: Path) -> list[dict]:
    """Accuracy of each stored reference (PyTorch / Keras / LiteRT interpreter) on the labelled models."""
    rows, seen = [], set()
    for e in eval_targets(manifest.entries):
        ev = e.eval_set
        if not ev or not ev.get("labels_file"):
            continue
        labels = np.load(data_root / ev["labels_file"])
        for runtime, f in ev["references"].items():
            if f in seen:
                continue
            seen.add(f)
            pred = np.load(data_root / f).reshape(len(labels), -1).argmax(1)
            variant = Path(f).stem.removeprefix("eval_").removeprefix(f"{runtime}_") if runtime == "litert" else ""
            rows.append({"track": e.track, "model": e.model, "runtime": runtime, "variant": variant,
                         "count": len(labels), "top1_acc": float((pred == labels).mean())})  # fmt: skip
    return rows


def write_summary(rows: list[dict], refs: list[dict], label: str, out_dir: Path = paths.RESULTS / "summary") -> Path:
    from common.analyze import markdown_table, write_csv

    write_csv(rows, out_dir / f"eval_realimages_{label}.csv")
    keys = set().union(*rows) if rows else set()
    cols = [c for c in ("id", "backend", "status", "count", "top1_acc", "top1_agree_pytorch", "top1_agree_keras",
                        "top1_agree_litert", "maxabs_pytorch", "maxabs_keras", "maxabs_litert", "error") if c in keys]  # fmt: skip
    md = [f"# Real-image evaluation ({label})", "", "Imagenette val: Top-1 vs labels, Top-1 agreement and max abs error vs references.", "",
          markdown_table(rows, cols), "", "## References (Top-1 vs labels)", "",
          markdown_table(refs, ["track", "model", "runtime", "variant", "count", "top1_acc"]), ""]  # fmt: skip
    path = out_dir / f"eval_realimages_{label}.md"
    path.write_text("\n".join(md), encoding="utf-8")
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=10)
    ap.add_argument("--manifest", type=Path, default=paths.MANIFEST)
    ap.add_argument("--score", type=Path, nargs="*", help="Unity eval reports to score (skips preparation)")
    a = ap.parse_args(argv)
    if a.score:
        m = Manifest.load(a.manifest)
        for report in a.score:
            label = report.stem.removeprefix("eval_")
            out = write_summary(score_report(report, m, paths.DATA_ROOT), reference_rows(m, paths.DATA_ROOT), label)
            print(f"[realimages] {report} -> {out}")
        return 0
    images = select_images(download(), a.per_class)
    m = Manifest.load(a.manifest)
    done = attach(m, images, paths.DATA_ROOT, paths.MODELS_ROOT)
    m.meta["eval_set"] = {"tag": TAG, "source": URL, "per_class": a.per_class, "count": len(images), "seed": SEED}
    m.save(a.manifest)
    print(f"[realimages] {len(images)} images -> eval_set on {len(done)} entries")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
