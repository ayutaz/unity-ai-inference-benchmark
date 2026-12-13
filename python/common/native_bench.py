"""Native runtime baselines on the same models / inputs: LiteRT Interpreter, ONNX Runtime (CPU EP), torch.export eager.

Usage: uv run python -m common.native_bench [--filter litert/] [--threads 1 0] [--label local]
       (threads 0 = runtime default)
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from common import paths
from common.manifest import Manifest, ModelEntry
from common.stats import aggregate_trials


@dataclass
class Config:
    warmup: int = 20
    iterations: int = 100
    trials: int = 5
    threads: list[int] = field(default_factory=lambda: [1, 0])


def _inputs(e: ModelEntry, data_root: Path) -> list[np.ndarray]:
    return [np.load(data_root / t.file) for t in e.inputs]


def _make_runner(e: ModelEntry, path: Path, inputs, threads: int):
    """Returns (runtime_name, callable) after creating the session (creation is the 'load' time)."""
    if e.format == "tflite":
        from litert.convert import make_interpreter

        it = make_interpreter(path.read_bytes(), num_threads=threads or None)
        if e.signature:
            runner = it.get_signature_runner(e.signature)
            names = list(it.get_signature_list()[e.signature]["inputs"])
            feed = dict(zip(names, inputs, strict=True))
            return "litert", lambda: [np.asarray(v) for _, v in sorted(runner(**feed).items())]
        ins, outs = it.get_input_details(), it.get_output_details()

        def run():
            for d, x in zip(ins, inputs, strict=True):
                it.set_tensor(d["index"], x)
            it.invoke()
            return [it.get_tensor(d["index"]) for d in outs]

        return "litert", run
    if e.format == "onnx":
        import onnxruntime as ort

        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
            so.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        feed = {i.name: x for i, x in zip(sess.get_inputs(), inputs, strict=True)}
        return "onnxruntime", lambda: sess.run(None, feed)
    if e.format == "pt2":
        import torch

        if threads:
            torch.set_num_threads(threads)
        mod = torch.export.load(str(path)).module()
        dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(e.precision)
        xs = [torch.from_numpy(x).to(dtype) if dtype and x.dtype == np.float32 else torch.from_numpy(x) for x in inputs]

        def run():
            with torch.no_grad():
                y = mod(*xs)
            return [t.float().numpy() for t in (y if isinstance(y, (tuple, list)) else [y])]

        return "torch_export", run
    raise ValueError(e.format)


def _ref_error(e: ModelEntry, y, data_root: Path) -> float:
    runtime = {"tflite": "litert", "onnx": "onnxruntime", "pt2": "pytorch"}[e.format]
    if e.format == "pt2" and f"pytorch_{e.precision}" in e.references:
        runtime = f"pytorch_{e.precision}"
    files = e.references.get(runtime)
    if not files:
        return float("nan")
    out = np.asarray(y[0], dtype=np.float32)
    o = e.outputs[0] if e.outputs else None
    if o is not None and o.quant_scale > 0:
        out = (out - o.quant_zero_point) * np.float32(o.quant_scale)
    ref = np.load(data_root / files[0])
    return float(np.max(np.abs(out.reshape(-1) - ref.reshape(-1)))) if out.size == ref.size else float("nan")


def bench_entry(
    e: ModelEntry, models_root: Path, data_root: Path, cfg: Config, threads: int, asset_prefix: str
) -> dict:
    path = models_root / e.asset_path.removeprefix(asset_prefix + "/")
    rec = {"id": e.id, "track": e.track, "model": e.model, "variant": e.variant, "format": e.format,
           "precision": e.precision, "threads": threads, "ok": False, "error": "", "runtime": ""}  # fmt: skip
    try:
        inputs = _inputs(e, data_root)
        t0 = time.perf_counter()
        runtime, run = _make_runner(e, path, inputs, threads)
        rec["runtime"] = runtime
        rec["load_ms"] = (time.perf_counter() - t0) * 1e3
        t0 = time.perf_counter()
        y = run()
        rec["first_ms"] = (time.perf_counter() - t0) * 1e3
        rec["max_abs_vs_reference"] = _ref_error(e, y, data_root)
        trials = []
        for _ in range(cfg.trials):
            for _ in range(cfg.warmup):
                run()
            xs = []
            for _ in range(cfg.iterations):
                t0 = time.perf_counter()
                run()
                xs.append((time.perf_counter() - t0) * 1e3)
            trials.append(xs)
        rec["latency_ms"] = aggregate_trials(trials)
        rec["file_size_bytes"] = path.stat().st_size
        rec["ok"] = True
    except Exception as ex:  # noqa: BLE001
        rec["error"] = f"{type(ex).__name__}: {ex}"[:2000]
    return rec


def run(entries, models_root: Path, data_root: Path, cfg: Config, asset_prefix: str = paths.ASSET_PREFIX) -> list[dict]:
    recs = []
    for e in entries:
        if not e.export_ok or e.sentis_quantize:  # Sentis-side quantization has no native counterpart
            continue
        for th in cfg.threads:
            r = bench_entry(e, Path(models_root), Path(data_root), cfg, th, asset_prefix)
            lat = r.get("latency_ms", {})
            print(
                f"[native] {e.id:55s} {r['runtime']:12s} th={th} "
                + (f"p50={lat['p50']:.3f}ms" if r["ok"] else f"FAILED {r['error'][:120]}"),
                flush=True,
            )
            recs.append(r)
    return recs


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--filter", default="")
    ap.add_argument("--threads", nargs="*", type=int, default=[1, 0])
    ap.add_argument("--label", default="local")
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=20)
    a = ap.parse_args(argv)
    m = Manifest.load(paths.MANIFEST)
    parts = [p for p in a.filter.split(",") if p]
    entries = [e for e in m.entries if not parts or any(p in e.id for p in parts)]
    cfg = Config(a.warmup, a.iters, a.trials, a.threads)
    t0 = time.perf_counter()
    recs = run(entries, paths.MODELS_ROOT, paths.DATA_ROOT, cfg)
    import onnxruntime
    import torch

    out = {
        "label": a.label,
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "processor": platform.processor(), "cpu_count": os.cpu_count(),
                        "onnxruntime": onnxruntime.__version__, "torch": torch.__version__, "ai_edge_litert": "2.4.1"},
        "config": vars(cfg),
        "total_seconds": time.perf_counter() - t0,
        "records": recs,
    }  # fmt: skip
    p = paths.RESULTS / "python" / f"native_{a.label}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[native] {sum(r['ok'] for r in recs)}/{len(recs)} ok -> {p}")


if __name__ == "__main__":
    main()
