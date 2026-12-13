"""Generate .tflite (5 precisions) / .onnx models, inputs and reference outputs for the LiteRT track.

Usage: uv run python -m litert.generate [--models mobilenet_v2 ...] [--no-signature]
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np

from common import manifest, npyio, paths
from common.manifest import ModelEntry, TensorSpec, sentis_quantized_variants
from litert import convert, models


def _save(data_root: Path, rel: str, a) -> str:
    npyio.save(data_root / rel, a)
    return rel


def _model_entries(spec, models_root: Path, data_root: Path, asset_prefix: str, variants) -> list[ModelEntry]:
    rel_dir = f"litert/{spec.name}"
    model = spec.build()
    x = spec.example_input()
    in_file = _save(data_root, f"{rel_dir}/inputs/{spec.input_name}_b1.npy", x)
    ref_keras = model(x, training=False).numpy().astype(np.float32)
    keras_files = [_save(data_root, f"{rel_dir}/refs/keras_b1_0.npy", ref_keras)]
    float_out = [TensorSpec(name="output_0", shape=list(ref_keras.shape), dtype="float32")]
    entries: list[ModelEntry] = []

    onnx_files = None
    t0 = time.perf_counter()
    onnx_entry = ModelEntry(
        id=f"litert/{spec.name}/onnx_fp32", track="litert", model=spec.name, variant="onnx_fp32", format="onnx",
        precision="fp32", asset_path=f"{asset_prefix}/{rel_dir}/onnx_fp32.onnx",
        inputs=[TensorSpec(spec.input_name, list(x.shape), "float32", in_file)], outputs=float_out,
        references={"keras": keras_files}, task=spec.task, notes=spec.notes, tags=list(spec.tags),
    )  # fmt: skip
    try:
        import onnx
        import onnxruntime as ort

        p = convert.to_onnx(model, spec, models_root / rel_dir / "onnx_fp32.onnx")
        onnx_entry.convert_time_s = time.perf_counter() - t0
        onnx_entry.file_size_bytes = p.stat().st_size
        onnx_entry.source_ops = sorted({n.op_type for n in onnx.load(str(p)).graph.node})
        sess = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
        y = sess.run(None, {sess.get_inputs()[0].name: x})[0]
        onnx_files = [_save(data_root, f"{rel_dir}/refs/onnxruntime_b1_0.npy", y.astype(np.float32))]
        onnx_entry.references["onnxruntime"] = onnx_files
    except Exception as e:  # noqa: BLE001
        onnx_entry.export_ok, onnx_entry.export_error = False, f"{type(e).__name__}: {e}"[:4000]
        onnx_entry.convert_time_s = time.perf_counter() - t0

    for variant in variants:
        asset_rel = f"{rel_dir}/{variant}.tflite"
        e = ModelEntry(
            id=f"litert/{spec.name}/{variant}", track="litert", model=spec.name, variant=variant, format="tflite",
            precision=convert.PRECISION[variant], asset_path=f"{asset_prefix}/{asset_rel}",
            inputs=[TensorSpec(spec.input_name, list(x.shape), "float32", in_file)], outputs=list(float_out),
            references={"keras": keras_files}, task=spec.task, notes=spec.notes, tags=list(spec.tags),
        )  # fmt: skip
        try:
            m = convert.convert(model, spec, variant)
            out = models_root / asset_rel
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(m.content)
            e.convert_time_s, e.file_size_bytes, e.source_ops = m.seconds, len(m.content), m.ops
            e.tags = e.tags + [f"type:{t}" for t in m.tensor_types]
            xin = x
            qin = m.inputs[0]
            if qin["dtype"] == "int8":
                xin = convert.quantize(x, qin["scale"], qin["zero_point"])
                qfile = _save(data_root, f"{rel_dir}/inputs/{spec.input_name}_b1_{variant}.npy", xin)
                e.inputs = [TensorSpec(spec.input_name, list(x.shape), "int8", qfile, qin["scale"], qin["zero_point"])]
            y = convert.run_litert(m.content, [xin])[0]
            qout = m.outputs[0]
            if qout["dtype"] == "int8":
                y = convert.dequantize(y, qout["scale"], qout["zero_point"])
                e.outputs = [TensorSpec("output_0", qout["shape"], "int8", "", qout["scale"], qout["zero_point"])]
            e.references["litert"] = [
                _save(data_root, f"{rel_dir}/refs/litert_{variant}_b1_0.npy", y.astype(np.float32))
            ]
            if onnx_files:
                e.references["onnxruntime"] = onnx_files
            bad = convert.unsupported_by_sentis(m.ops)
            if bad:
                e.notes = (e.notes + " | " if e.notes else "") + f"static check: unsupported {bad}"
        except Exception as ex:  # noqa: BLE001
            e.export_ok, e.export_error = False, f"{type(ex).__name__}: {ex}"[:4000]
        entries.append(e)
    entries.append(onnx_entry)
    return entries


def _signature_entries(models_root: Path, data_root: Path, asset_prefix: str) -> list[ModelEntry]:
    rel_dir = "litert/signature_model"
    t0 = time.perf_counter()
    content = convert.signature_model_tflite()
    seconds = time.perf_counter() - t0
    x = models.rng(models.SEED, "litert/signature_model/x").standard_normal((1, 16)).astype(np.float32)
    in_file = _save(data_root, f"{rel_dir}/inputs/x_b1.npy", x)
    entries = []
    # Sentis stores the selected signature per asset, so each signature gets its own copy of the same file.
    for sig in ("default", "classify", "embed"):
        out = models_root / rel_dir / f"{sig}.tflite"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(content)
        run_sig = "classify" if sig == "default" else sig
        y = convert.run_litert(content, [x], signature=run_sig)[0]
        m = convert.describe(convert.TfliteModel(sig, content, seconds))
        entries.append(
            ModelEntry(
                id=f"{rel_dir}/{sig}",
                track="litert",
                model="signature_model",
                variant=sig,
                format="tflite",
                precision="fp32",
                asset_path=f"{asset_prefix}/{rel_dir}/{sig}.tflite",
                inputs=[TensorSpec("x", [1, 16], "float32", in_file)],
                outputs=[TensorSpec("probs" if run_sig == "classify" else "features", list(y.shape), "float32")],
                references={"litert": [_save(data_root, f"{rel_dir}/refs/litert_{run_sig}_0.npy", y)]},
                signature="" if sig == "default" else sig,
                category="signature",
                task="signature",
                notes=f"signatures: {sorted(convert.signatures(content))}; default = first signature in the file "
                f"(expected by Sentis source: signatureKeys[0])",
                convert_time_s=seconds,
                file_size_bytes=len(content),
                source_ops=m.ops,
            )  # fmt: skip
        )
    return entries


def generate(names=None, models_root: Path = paths.MODELS_ROOT, data_root: Path = paths.DATA_ROOT,
             asset_prefix: str = paths.ASSET_PREFIX, include_signature: bool = True, variants=None) -> list[ModelEntry]:  # fmt: skip
    entries = []
    for n in names or list(models.ZOO):
        print(f"[litert] {n}", flush=True)
        new = _model_entries(models.ZOO[n], Path(models_root), Path(data_root), asset_prefix,
                             variants or convert.TFLITE_VARIANTS)  # fmt: skip
        entries += new + [q for e in new if e.variant == "fp32" and e.export_ok for q in sentis_quantized_variants(e)]
    if include_signature:
        print("[litert] signature_model", flush=True)
        entries += _signature_entries(Path(models_root), Path(data_root), asset_prefix)
    return entries


def environment() -> dict:
    import ai_edge_litert
    import keras
    import onnx
    import onnxruntime
    import tensorflow as tf
    import tf2onnx

    return {
        "python": platform.python_version(), "tensorflow": tf.__version__, "keras": keras.__version__,
        "ai_edge_litert": getattr(ai_edge_litert, "__version__", "2.4.1"), "tf2onnx": tf2onnx.__version__,
        "onnx": onnx.__version__, "onnxruntime": onnxruntime.__version__, "platform": platform.platform(), "seed": 42,
    }  # fmt: skip


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--no-signature", action="store_true")
    ap.add_argument("--manifest", type=Path, default=paths.MANIFEST)
    ap.add_argument("--report", type=Path, default=paths.RESULTS / "python" / "litert_convert.json")
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    entries = generate(args.models, include_signature=not args.no_signature)
    env = environment()
    manifest.merge_into(args.manifest, entries, track="litert", meta=env)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "environment": env,
        "total_seconds": time.perf_counter() - t0,
        "entries": [
            {"id": e.id, "export_ok": e.export_ok, "export_error": e.export_error.splitlines()[0] if e.export_error else "",
             "convert_time_s": e.convert_time_s, "file_size_bytes": e.file_size_bytes, "ops": e.source_ops,
             "tensor_types": [t.removeprefix("type:") for t in e.tags if t.startswith("type:")],
             "static_unsupported": convert.unsupported_by_sentis(e.source_ops) if e.format == "tflite" else []}
            for e in entries
        ],
    }  # fmt: skip
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    ok = sum(e.export_ok for e in entries)
    print(f"[litert] {ok}/{len(entries)} converted in {report['total_seconds']:.1f}s -> {args.manifest}")


if __name__ == "__main__":
    main()
