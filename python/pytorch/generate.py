"""Generate .pt2 / .onnx models, inputs and reference outputs for the PyTorch track.

Usage: uv run python -m pytorch.generate [--models resnet18 ...] [--variants fp32_static ...] [--no-probes]
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from common import manifest, npyio, paths
from common.manifest import ModelEntry, TensorSpec, sentis_quantized_variants
from pytorch import export, models, probes

VARIANTS = [
    "fp32_static",
    "fp32_dynamic",
    "fp32_dynamic_seq",
    "fp32_dynamic_nosym",
    "fp32_dynamic_seq_nosym",
    "fp16",
    "bf16",
    "onnx_fp32",
    "onnx_fp32_dynamic",
    "onnx_fp32_dynamic_seq",
]
LOWP = {"fp16": torch.float16, "bf16": torch.bfloat16}
TORCH_DTYPE_NAME = {torch.float32: "float32", torch.int64: "int64", torch.int32: "int32"}


def _np_dtype_name(t: torch.Tensor) -> str:
    return TORCH_DTYPE_NAME.get(t.dtype, str(t.dtype).removeprefix("torch."))


def _to_list(y) -> list[torch.Tensor]:
    if isinstance(y, torch.Tensor):
        return [y]
    return [t for t in y]


def _save_inputs(data_root: Path, rel_dir: str, names, tensors, tag: str) -> list[TensorSpec]:
    specs = []
    for name, t in zip(names, tensors, strict=True):
        rel = f"{rel_dir}/inputs/{name}_{tag}.npy"
        npyio.save(data_root / rel, t.numpy())
        specs.append(TensorSpec(name=name, shape=list(t.shape), dtype=_np_dtype_name(t), file=rel))
    return specs


def _save_refs(data_root: Path, rel_dir: str, runtime: str, outputs, tag: str) -> list[str]:
    files = []
    for i, y in enumerate(outputs):
        rel = f"{rel_dir}/refs/{runtime}_{tag}_{i}.npy"
        npyio.save(data_root / rel, np.asarray(y, dtype=np.float32))
        files.append(rel)
    return files


def _eager(model, inputs) -> list[np.ndarray]:
    with torch.no_grad():
        return [t.float().numpy() for t in _to_list(model(*inputs))]


def _ort(path: Path, names, inputs) -> list[np.ndarray]:
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return sess.run(None, {n: t.numpy() for n, t in zip(names, inputs, strict=True)})


def _onnx_ops(path: Path) -> list[str]:
    return sorted({n.op_type for n in onnx.load(str(path), load_external_data=False).graph.node})


def _has_symbolic_workaround(spec) -> bool:
    """Models with a layer that `export.patch_for_dynamic_shapes` rewrites (global pool head, LSTM, Transformer encoder)."""
    return any(
        isinstance(m, (torch.nn.AdaptiveAvgPool2d, torch.nn.TransformerEncoderLayer, torch.nn.LSTM))
        for m in spec.build().modules()
    )


def _variant_supported(spec, variant: str) -> bool:
    if "dynamic_seq" in variant and spec.dynamic_seq_axis is None:
        return False
    if variant.endswith("_nosym"):
        return _has_symbolic_workaround(spec)
    return True


def _model_entries(spec, variants, models_root: Path, data_root: Path, asset_prefix: str) -> list[ModelEntry]:
    rel_dir = f"pytorch/{spec.name}"
    model = spec.build()
    x1 = spec.example_inputs(batch=1)
    inputs = _save_inputs(data_root, rel_dir, spec.input_names, x1, "b1")
    ref_torch = _eager(model, x1)
    refs = {"pytorch": _save_refs(data_root, rel_dir, "pytorch", ref_torch, "b1")}
    outputs = [
        TensorSpec(name=n, shape=list(y.shape), dtype="float32")
        for n, y in zip(spec.output_names, ref_torch, strict=True)
    ]

    def extra_set(tag: str, xs) -> dict:
        return {
            "tag": tag,
            "inputs": [vars(s) for s in _save_inputs(data_root, rel_dir, spec.input_names, xs, tag)],
            "references": {"pytorch": _save_refs(data_root, rel_dir, "pytorch", _eager(model, xs), tag)},
        }

    entries: list[ModelEntry] = []
    onnx_ref_files: list[str] | None = None
    for variant in variants:
        if not _variant_supported(spec, variant):
            continue
        is_onnx = variant.startswith("onnx")
        ext = "onnx" if is_onnx else "pt2"
        asset_rel = f"pytorch/{spec.name}/{variant}.{ext}"
        out_path = models_root / asset_rel
        entry = ModelEntry(
            id=f"pytorch/{spec.name}/{variant}", track="pytorch", model=spec.name, variant=variant, format=ext,
            precision=next((k for k in LOWP if variant == k), "fp32"), asset_path=f"{asset_prefix}/{asset_rel}",
            inputs=inputs, outputs=outputs, references=dict(refs), task=spec.task, notes=spec.notes,
            tags=list(spec.tags) + ([spec.pretrained] if spec.pretrained else []),
        )  # fmt: skip
        t0 = time.perf_counter()
        try:
            if is_onnx:
                dyn, x_export = None, x1
                if variant.endswith("dynamic"):
                    dyn, x_export = export.dynamic_batch(spec), spec.example_inputs(batch=2)
                elif variant.endswith("dynamic_seq"):
                    seq0 = spec.input_shapes[0][spec.dynamic_seq_axis]
                    dyn, x_export = export.dynamic_seq(spec), spec.example_inputs(batch=1, seq=seq0 + 4)
                try:
                    export.export_onnx(model, x_export, out_path, spec.input_names, spec.output_names, dyn)
                except Exception as first:  # noqa: BLE001
                    if not variant.endswith("dynamic"):
                        raise
                    # the ONNX exporter adds a `batch != 1` guard for some modules (LSTM / MultiheadAttention)
                    dyn = export.dynamic_batch(spec, min_batch=2)
                    export.export_onnx(model, x_export, out_path, spec.input_names, spec.output_names, dyn)
                    entry.notes = (entry.notes + " " if entry.notes else "") + (
                        "ONNX exporter required Dim(batch, min=2) (guard batch != 1): "
                        + str(first).splitlines()[0][:200]
                    )
                entry.convert_time_s = time.perf_counter() - t0
                entry.source_ops = _onnx_ops(out_path)
                onnx_ref = _ort(out_path, spec.input_names, x1)
                onnx_ref_files = _save_refs(data_root, rel_dir, "onnxruntime", onnx_ref, "b1")
                entry.dynamic = dyn is not None
                if variant.endswith("dynamic"):
                    entry.extra_input_sets = [extra_set("b4", spec.example_inputs(batch=4))]
                elif variant.endswith("dynamic_seq"):
                    seq = spec.input_shapes[0][spec.dynamic_seq_axis] * 2
                    entry.extra_input_sets = [extra_set(f"s{seq}", spec.example_inputs(batch=1, seq=seq))]
            else:
                m, xs, dyn = model, x1, None
                if variant in LOWP:
                    m = spec.build().to(LOWP[variant])
                    xs = tuple(t.to(LOWP[variant]) for t in x1)
                elif variant == "fp32_dynamic":
                    dyn, xs = export.dynamic_batch(spec), spec.example_inputs(batch=2)
                elif variant.endswith("_nosym"):
                    m = spec.build()
                    patches = export.patch_for_dynamic_shapes(m)
                    if variant == "fp32_dynamic_nosym":
                        dyn, xs = export.dynamic_batch(spec), spec.example_inputs(batch=2)
                    else:
                        dyn = export.dynamic_seq(spec)
                        xs = spec.example_inputs(batch=1, seq=spec.input_shapes[0][spec.dynamic_seq_axis] + 4)
                    entry.notes = (entry.notes + " " if entry.notes else "") + (
                        "workaround (no sym_size / _operator nodes under dynamic shapes): " + "; ".join(patches)
                    )
                elif variant == "fp32_dynamic_seq":
                    dyn = export.dynamic_seq(spec)
                    xs = spec.example_inputs(batch=1, seq=spec.input_shapes[0][spec.dynamic_seq_axis] + 4)
                res = export.try_export(m, xs, dyn)
                if not res.ok:
                    raise RuntimeError(res.error)
                export.save_pt2(res.ep, out_path)
                entry.convert_time_s = time.perf_counter() - t0
                entry.source_ops = res.ops
                entry.dynamic = dyn is not None
                if variant in LOWP:
                    lowp = _eager(m, tuple(t.to(LOWP[variant]) for t in x1))
                    entry.references[f"pytorch_{variant}"] = _save_refs(
                        data_root, rel_dir, f"pytorch_{variant}", lowp, "b1"
                    )
                if variant in ("fp32_dynamic", "fp32_dynamic_nosym"):
                    entry.extra_input_sets = [extra_set("b4", spec.example_inputs(batch=4))]
                if variant in ("fp32_dynamic_seq", "fp32_dynamic_seq_nosym"):
                    seq = spec.input_shapes[0][spec.dynamic_seq_axis] * 2
                    entry.extra_input_sets = [extra_set(f"s{seq}", spec.example_inputs(batch=1, seq=seq))]
                unsupported = export.unsupported_by_sentis(res.ops)
                if unsupported:
                    entry.notes = (
                        entry.notes + " " if entry.notes else ""
                    ) + f"static check: unsupported {unsupported}"
            entry.file_size_bytes = out_path.stat().st_size
        except Exception as e:  # noqa: BLE001
            entry.export_ok = False
            entry.export_error = str(e)[:4000]
            entry.convert_time_s = time.perf_counter() - t0
        entries.append(entry)

    if onnx_ref_files:
        for e in entries:
            e.references.setdefault("onnxruntime", onnx_ref_files)
    return entries


def _probe_entries(probe, models_root: Path, data_root: Path, asset_prefix: str) -> list[ModelEntry]:
    rel_dir = f"pytorch/probe_{probe.name}"
    x = probe.example_inputs()
    inputs = _save_inputs(data_root, rel_dir, probe.input_names, x, "b1")
    ref = _eager(probe.build_raw(), x)
    refs = {"pytorch": _save_refs(data_root, rel_dir, "pytorch", ref, "b1")}
    outputs = [TensorSpec(name=f"out{i}", shape=list(y.shape), dtype="float32") for i, y in enumerate(ref)]
    entries = []
    for variant, build in (("raw", probe.build_raw), ("workaround", probe.build_workaround)):
        asset_rel = f"pytorch/probe_{probe.name}/{variant}.pt2"
        out = models_root / asset_rel
        res = export.try_export(build(), x)
        e = ModelEntry(
            id=f"pytorch/probe_{probe.name}/{variant}", track="pytorch", model=f"probe_{probe.name}", variant=variant,
            format="pt2", precision="fp32", asset_path=f"{asset_prefix}/{asset_rel}", inputs=inputs, outputs=outputs,
            references=dict(refs), category="probe", task="probe",
            notes=f"{probe.description} | Sentis doc: {probe.sentis_doc_note}", convert_time_s=res.seconds,
            source_ops=res.ops,
        )  # fmt: skip
        if res.ok:
            export.save_pt2(res.ep, out)
            e.file_size_bytes = out.stat().st_size
            unsupported = export.unsupported_by_sentis(res.ops)
            if unsupported:
                e.notes += f" | static check: unsupported {unsupported}"
        else:
            e.export_ok, e.export_error = False, res.error
        entries.append(e)
    return entries


def generate(
    names=None,
    variants=None,
    models_root: Path = paths.MODELS_ROOT,
    data_root: Path = paths.DATA_ROOT,
    asset_prefix: str = paths.ASSET_PREFIX,
    include_probes: bool = True,
    probe_names=None,
) -> list[ModelEntry]:
    torch.set_num_threads(max(1, torch.get_num_threads()))
    names = names or list(models.ZOO)
    variants = variants or VARIANTS
    entries: list[ModelEntry] = []
    for n in names:
        print(f"[pytorch] {n}", flush=True)
        new = _model_entries(models.ZOO[n], variants, Path(models_root), Path(data_root), asset_prefix)
        entries += new + [
            q for e in new if e.variant == "fp32_static" and e.export_ok for q in sentis_quantized_variants(e)
        ]
    if include_probes:
        for pn in probe_names or list(probes.PROBES):
            print(f"[pytorch] probe {pn}", flush=True)
            entries += _probe_entries(probes.PROBES[pn], Path(models_root), Path(data_root), asset_prefix)
    return entries


def environment() -> dict:
    import onnxscript
    import torchvision

    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "onnx": onnx.__version__,
        "onnxruntime": ort.__version__,
        "onnxscript": onnxscript.__version__,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "seed": 42,
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--variants", nargs="*")
    ap.add_argument("--no-probes", action="store_true")
    ap.add_argument("--manifest", type=Path, default=paths.MANIFEST)
    ap.add_argument("--report", type=Path, default=paths.RESULTS / "python" / "pytorch_export.json")
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    entries = generate(args.models, args.variants, include_probes=not args.no_probes)
    env = environment()
    manifest.merge_into(args.manifest, entries, track="pytorch", meta=env)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "environment": env,
        "total_seconds": time.perf_counter() - t0,
        "entries": [
            {
                "id": e.id, "export_ok": e.export_ok, "export_error": e.export_error.splitlines()[0] if e.export_error else "",
                "convert_time_s": e.convert_time_s, "file_size_bytes": e.file_size_bytes, "ops": e.source_ops,
                "static_unsupported": export.unsupported_by_sentis(e.source_ops) if e.format == "pt2" else [],
            }
            for e in entries
        ],
    }  # fmt: skip
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    ok = sum(e.export_ok for e in entries)
    print(f"[pytorch] {ok}/{len(entries)} exported in {report['total_seconds']:.1f}s -> {args.manifest}")


if __name__ == "__main__":
    main()
