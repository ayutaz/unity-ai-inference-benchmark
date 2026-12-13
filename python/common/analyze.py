"""Flatten Unity / native benchmark JSON into CSV + Markdown tables and draw figures.

Usage: uv run python -m common.analyze [--editor results/raw/unity_editor_X.json] [--player results/raw/unity_player_X.json]
       (defaults: the newest files in results/raw)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from common import paths

MB = 2**20
REFERENCES = ["pytorch", "onnxruntime", "keras", "litert", "pytorch_fp16", "pytorch_bf16"]
# reference palette (dataviz skill), categorical slots in fixed order; validated light-mode, relief = value labels + tables
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
# colour follows the entity across every figure (never its rank in one chart)
SERIES_ORDER = ["fp32", "onnx", "fp16", "sentis_fp16", "sentis_uint8", "native", "bf16", "dynamic"]


def series_color(name: str, fallback: int = 0) -> str:
    n = name.lower()
    for key in ("native", "sentis_uint8", "sentis_fp16", "onnx", "bf16", "fp16", "dynamic", "fp32"):
        if key in n:
            return SERIES_COLORS[SERIES_ORDER.index(key)]
    return SERIES_COLORS[fallback % len(SERIES_COLORS)]


def _series_rank(name: str) -> int:
    n = name.lower()
    for key in ("native", "sentis_uint8", "sentis_fp16", "onnx", "bf16", "fp16", "dynamic", "fp32"):
        if key in n:
            return SERIES_ORDER.index(key)
    return len(SERIES_ORDER)


def load_report(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _p(lat, key="p50"):
    if not lat or not lat.get("available", True) or not lat.get("n"):
        return None
    return lat.get(key)


def model_rows(report: dict) -> list[dict]:
    env = report.get("environment", {})
    rows = []
    for m in report.get("models", []):
        imp = m.get("import") or {}
        g = m.get("graph") or {}
        hist = g.get("layerHistogram") or []
        rows.append({
            "id": m["id"], "track": m.get("track"), "model": m.get("model"), "variant": m.get("variant"),
            "format": m.get("format"), "precision": m.get("precision"), "category": m.get("category"),
            "runner": env.get("runner", ""), "export_ok": m.get("exportOk", True),
            "import_ok": bool(imp.get("ok")) if imp.get("attempted") else None,
            "import_p50_ms": _p(imp.get("times")), "import_error": " | ".join(imp.get("errors") or [])[:500],
            "import_warnings": len(imp.get("warnings") or []),
            "load_ok": m.get("loadOk", False), "load_p50_ms": _p(m.get("load")), "load_error": m.get("loadError", ""),
            "source_bytes": m.get("sourceFileBytes"), "sentis_bytes": m.get("sentisSerializedBytes"),
            "layer_count": g.get("layerCount"), "constant_bytes": g.get("constantBytes"),
            "top_ops": " ".join(f"{h['op']}:{h['count']}" for h in hist[:8]),
        })  # fmt: skip
    return rows


def _delta(a, b, key):
    if not a or not b or a.get(key, -1) < 0 or b.get(key, -1) < 0:
        return None
    return (b[key] - a[key]) / MB


def run_rows(report: dict) -> list[dict]:
    env = report.get("environment", {})
    rows = []
    for m in report.get("models", []):
        for r in m.get("runs", []):
            status = "ok" if r.get("ok") else ("skipped" if r.get("skipped") else "failed")
            row = {
                "id": m["id"], "track": m.get("track"), "model": m.get("model"), "variant": m.get("variant"),
                "format": m.get("format"), "precision": m.get("precision"), "category": m.get("category"),
                "runner": env.get("runner", ""), "backend": r.get("backend"), "input": r.get("inputTag"),
                "status": status, "error": (r.get("error") or "")[:300],
                "first_ms": r.get("firstInferenceMs") if status == "ok" else None,
                "worker_create_ms": r.get("workerCreateMs") if status == "ok" else None,
            }  # fmt: skip
            for k in ("schedule", "resident", "e2e", "download", "gpu"):
                lat = r.get(k) if status == "ok" else None
                for q in ("p50", "mean", "p95", "p99"):
                    row[f"{k}_{q}_ms"] = _p(lat, q)
            row["gc_bytes_per_schedule"] = r.get("gcAllocBytesPerSchedule") if status == "ok" else None
            row["gc_bytes_per_inference_with_download"] = (
                r.get("gcAllocBytesPerInferenceWithDownload") if status == "ok" else None
            )
            row["vram_worker_delta_mb"] = _delta(r.get("memBefore"), r.get("memAfterWorker"), "vramLocalBytes")
            row["vram_run_delta_mb"] = _delta(r.get("memBefore"), r.get("memAfterRun"), "vramLocalBytes")
            row["ram_worker_delta_mb"] = _delta(r.get("memBefore"), r.get("memAfterWorker"), "processPrivateBytes")
            row["ram_run_delta_mb"] = _delta(r.get("memBefore"), r.get("memAfterRun"), "processPrivateBytes")
            for ref in REFERENCES:
                errs = [e for e in r.get("errors") or [] if e.get("reference") == ref and e.get("comparable", True)]
                row[f"mae_{ref}"] = max((e["mae"] for e in errs), default=None)
                row[f"rmse_{ref}"] = max((e["rmse"] for e in errs), default=None)
                row[f"maxabs_{ref}"] = max((e["maxAbs"] for e in errs), default=None)
                tops = [e["top1"] for e in errs if e.get("top1", -1) >= 0]
                row[f"top1_{ref}"] = min(tops) if tops else None
            rows.append(row)
    return rows


def success_summary(models: list[dict], runs: list[dict]) -> dict:
    attempted = [m for m in models if m["import_ok"] is not None]
    out = {"import": {"ok": sum(1 for m in attempted if m["import_ok"]), "total": len(attempted)}, "inference": {}}
    for b in sorted({r["backend"] for r in runs if r["backend"]}):
        rs = [r for r in runs if r["backend"] == b and r["input"] == "b1"]
        done = [r for r in rs if r["status"] != "skipped"]
        d = {"ok": sum(r["status"] == "ok" for r in done), "total": len(done)}
        skipped = len(rs) - len(done)
        if skipped:
            d["skipped"] = skipped
        out["inference"][b] = d
    return out


def _fmt(v) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "-"
    if isinstance(v, bool):
        return "✅" if v else "❌"
    if isinstance(v, float):
        if v != 0 and (abs(v) < 1e-3 or abs(v) >= 1e6):
            return f"{v:.2e}"
        return f"{v:.4g}" if abs(v) >= 100 else f"{v:.4f}".rstrip("0").rstrip(".") if abs(v) < 1 else f"{v:.4g}"
    return str(v).replace("|", "\\|").replace("\n", " ")


def markdown_table(rows: list[dict], cols: list[str], headers: list[str] | None = None) -> str:
    headers = headers or cols
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(_fmt(r.get(c)) for c in cols) + " |" for r in rows]
    return "\n".join(lines)


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def status_matrix(models: list[dict], runs: list[dict], track: str, category: str = "model") -> str:
    """model x variant: ✅ CPU inference ok / ⚠️ loaded but CPU failed / ❌ import or export failed / not in build (player) / - not generated."""
    ms = [m for m in models if m["track"] == track and m.get("category", "model") == category]
    variants = list(dict.fromkeys(m["variant"] for m in ms))
    cpu = {r["id"]: r["status"] for r in runs if r["backend"] == "CPU" and r["input"] == "b1"}
    rows = []
    for name in dict.fromkeys(m["model"] for m in ms):
        row = {"model": name}
        for v in variants:
            m = next((m for m in ms if m["model"] == name and m["variant"] == v), None)
            if m is None:
                row[v] = "-"
            elif m["import_ok"] is False:
                row[v] = "❌ import"
            elif m.get("export_ok") is False:
                row[v] = "❌ export"
            elif m["import_ok"] is None and not m.get("load_ok"):
                row[v] = "not in build"  # player: only models imported by the Editor are built in
            elif cpu.get(m["id"]) == "ok":
                row[v] = "✅"
            else:
                row[v] = f"⚠️ CPU {cpu.get(m['id'], 'not run')}"
        rows.append(row)
    return markdown_table(rows, ["model", *variants])


def markdown_report(models: list[dict], runs: list[dict], label: str) -> str:
    """Per-track tables: import / load, CPU + GPU latency and numerical error, failures with their messages."""
    out = [f"# Unity {label} results", ""]
    su = success_summary(models, runs)
    out += [f"- import ok: {su['import']['ok']}/{su['import']['total']}"]
    for b, d in su["inference"].items():
        out += [
            f"- {b} inference ok: {d['ok']}/{d['total']}" + (f" (skipped {d['skipped']})" if d.get("skipped") else "")
        ]
    run_by = {}
    for r in runs:
        if r["input"] == "b1":
            run_by.setdefault(r["id"], {})[r["backend"]] = r
    for track in sorted({m["track"] for m in models}):
        ref = "keras" if track == "litert" else "pytorch"
        rows = []
        for m in (m for m in models if m["track"] == track):
            cpu = run_by.get(m["id"], {}).get("CPU", {})
            gpu = run_by.get(m["id"], {}).get("GPUCompute", {})
            rows.append({
                "id": m["id"], "import": m["import_ok"], "import_ms": m["import_p50_ms"], "load_ms": m["load_p50_ms"],
                "layers": m["layer_count"], "sentis_MB": (m["sentis_bytes"] or 0) / MB if m["sentis_bytes"] else None,
                "cpu": cpu.get("status", "-"), "cpu_p50_ms": cpu.get("resident_p50_ms"), "cpu_e2e_p50_ms": cpu.get("e2e_p50_ms"),
                "gpu": gpu.get("status", "-"), "gpu_p50_ms": gpu.get("resident_p50_ms"),
                f"maxabs_vs_{ref}": cpu.get(f"maxabs_{ref}"), "top1": cpu.get(f"top1_{ref}"),
            })  # fmt: skip
            if track == "litert":
                rows[-1]["maxabs_vs_litert"] = cpu.get("maxabs_litert")  # "-" = no comparable reference
        out += ["", f"## {track}", "", "### status (CPU, batch 1)", "", status_matrix(models, runs, track), ""]
        out += ["### details", "", markdown_table(rows, list(rows[0]) if rows else [])]
        graph_rows = [m for m in models if m["track"] == track and m["load_ok"] and m.get("category") == "model"
                      and "+sentis" not in m["variant"]]  # fmt: skip
        if graph_rows:
            out += ["", "### graph structure (Sentis layers after import)", "",
                    markdown_table(graph_rows, ["id", "layer_count", "constant_bytes", "top_ops"])]  # fmt: skip
        fails = [
            (m["id"], "import", m["import_error"]) for m in models if m["track"] == track and m["import_ok"] is False
        ]
        fails += [(r["id"], f"{r['backend']} {r['input']}", r["error"]) for r in runs
                  if r["track"] == track and r["status"] == "failed"]  # fmt: skip
        if fails:
            out += ["", f"### {track}: failures", "", markdown_table(
                [{"id": i, "stage": st, "error": e[:300]} for i, st, e in fails], ["id", "stage", "error"])]  # fmt: skip
    return "\n".join(out) + "\n"


# ----------------------------------------------------------------------------------------------- figures
def grouped_barh(categories: list[str], series: dict[str, list[float | None]], title: str, xlabel: str, path: Path,
                 log: bool = False, value_fmt: str = "{:.3g}", caveat: str = "") -> Path:  # fmt: skip
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_s = max(1, len(series))
    band = 0.8
    h = min(band / n_s, 0.32)
    fig_h = 1.2 + 0.28 * len(categories) * n_s + 0.4
    fig, ax = plt.subplots(figsize=(8, max(2.6, fig_h)), dpi=150)
    fig.patch.set_facecolor("white")
    vals = [v for vs in series.values() for v in vs if v is not None and v > 0]
    vmax = max(vals) if vals else 1
    vmin = min(vals) if vals else 1
    for si, (name, vs) in enumerate(series.items()):
        color = series_color(name, si)
        left = vmin / 5 if log else 0
        for ci, v in enumerate(vs):
            y = ci + (si - (n_s - 1) / 2) * (h + 0.04)  # 0.04 band units of surface between adjacent bars
            if v is None or v < 0:
                ax.text(left, y, "  n/a", va="center", ha="left", fontsize=7, color=TEXT2)
                continue
            if v == 0:
                ax.plot([left], [y], marker="o", markersize=4, color=color, markeredgecolor="white", markeredgewidth=1)
                ax.text(left, y, "   0 (exact match)", va="center", ha="left", fontsize=7, color=TEXT)
                continue
            ax.barh(y, v - left, left=left, height=h, color=color, linewidth=0)
            ax.text(v * (1.06 if log else 1) + (0 if log else vmax * 0.01), y, value_fmt.format(v), va="center",
                    ha="left", fontsize=7, color=TEXT)  # fmt: skip
    ax.set_yticks(range(len(categories)))
    ax.set_yticklabels(categories, fontsize=8, color=TEXT)
    ax.invert_yaxis()
    if log:
        ax.set_xscale("log")
        ax.set_xlim(vmin / 5, vmax * 4)
    else:
        ax.set_xlim(0, vmax * 1.2)
    ax.set_ylim(len(categories) - 0.5, -0.5)
    ax.set_xlabel(xlabel, fontsize=8, color=TEXT2)
    ax.tick_params(axis="x", labelsize=7, colors=TEXT2)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.set_title(title, fontsize=10, color=TEXT, loc="left", pad=22 if n_s > 1 else 6)
    if n_s > 1:
        from matplotlib.patches import Patch

        handles = [Patch(color=series_color(nm, i), label=nm) for i, nm in enumerate(series)]
        ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=min(n_s, 4), fontsize=7, frameon=False,
                  handlelength=1.2, borderaxespad=0.2)  # fmt: skip
    if caveat:
        fig.text(0.01, 0.01, caveat, fontsize=6.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.03 if caveat else 0, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def _pivot(rows, cat_key, series_key, value_key, cat_filter=None, series_order=None):
    rows = [r for r in rows if r.get(value_key) is not None and (cat_filter is None or cat_filter(r))]
    cats = list(dict.fromkeys(r[cat_key] for r in rows))
    ser = series_order or sorted(dict.fromkeys(r[series_key] for r in rows), key=_series_rank)
    data = {
        s: [next((r[value_key] for r in rows if r[cat_key] == c and r[series_key] == s), None) for c in cats]
        for s in ser
    }
    return cats, {s: v for s, v in data.items() if any(x is not None for x in v)}


def figures(runs: list[dict], models: list[dict], native: list[dict], out: Path, label: str) -> list[Path]:
    made = []
    for track, main_variant, onnx_variant in (("pytorch", "fp32_static", "onnx_fp32"), ("litert", "fp32", "onnx_fp32")):
        tr = [
            r
            for r in runs
            if r["track"] == track and r["status"] == "ok" and r["input"] == "b1" and r["category"] == "model"
        ]
        for backend in ("CPU", "GPUCompute"):
            rs = [dict(r, series=f"{r['variant']} ({r['format']})") for r in tr if r["backend"] == backend]
            if track == "litert":
                rs = [r for r in rs if r["variant"] in ("fp32", "fp16", "onnx_fp32")]
            else:
                rs = [r for r in rs if r["variant"] in (main_variant, onnx_variant, "fp16")]
            if not rs:
                continue
            nat = []
            if backend == "CPU":
                rt = "litert" if track == "litert" else "onnxruntime"
                for n in native:
                    if (
                        n["ok"]
                        and n["track"] == track
                        and n["runtime"] == rt
                        and n["threads"] == 0
                        and n["variant"] in (main_variant, onnx_variant)
                    ):
                        if (track == "litert" and n["variant"] == "fp32") or (
                            track == "pytorch" and n["variant"] == "onnx_fp32"
                        ):
                            nat.append(
                                {
                                    "model": n["model"],
                                    "series": f"native {rt} (CPU)",
                                    "resident_p50_ms": n["latency_ms"]["p50"],
                                }
                            )
            cats, series = _pivot(rs + nat, "model", "series", "resident_p50_ms")
            made.append(grouped_barh(cats, series, f"{track}: Sentis {backend} inference latency (p50, {label})",
                                     "ms per inference (log scale), lower is better", out / f"latency_{track}_{backend}_{label}.png",
                                     log=True, caveat="Sentis: Schedule + blocking download of outputs. 20 warmup, 100 iterations x 5 trials."))  # fmt: skip
        size_variants = {"pytorch": ["fp32_static", "fp16", "fp32_static+sentis_fp16", "fp32_static+sentis_uint8"],
                         "litert": ["fp32", "fp16", "fp32+sentis_fp16", "fp32+sentis_uint8"]}[track]  # fmt: skip
        sr = [dict(m, sentis_mb=m["sentis_bytes"] / MB) for m in models
              if m["track"] == track and m["variant"] in size_variants and m.get("sentis_bytes") and m["load_ok"]]  # fmt: skip
        cats, series = _pivot(sr, "model", "variant", "sentis_mb", series_order=size_variants)
        if cats:
            made.append(grouped_barh(cats, series, f"{track}: Sentis model size after import (MB)", "MB (log scale)",
                                     out / f"size_{track}_{label}.png", log=True, value_fmt="{:.3g}",
                                     caveat="ModelWriter.Save byte count. fp16 = converter-side, +sentis_* = ModelQuantizer.QuantizeWeights after load."))  # fmt: skip
        mr = [m for m in models if m["track"] == track and m["category"] == "model" and m["import_p50_ms"] is not None]
        cats, series = _pivot(mr, "model", "variant", "import_p50_ms")
        if cats:
            made.append(grouped_barh(cats, series, f"{track}: Unity import time (p50 of 5 forced re-imports)", "ms (log scale)",
                                     out / f"import_{track}_{label}.png", log=True))  # fmt: skip
        if track == "litert":
            er = [
                dict(r, series=r["variant"]) for r in tr if r["backend"] == "CPU" and r.get("maxabs_keras") is not None
            ]
            cats, series = _pivot(er, "model", "series", "maxabs_keras")
            if cats:
                made.append(grouped_barh(cats, series, "litert: max |Sentis CPU - Keras FP32| per variant",
                                         "max absolute error (log scale)", out / f"error_litert_{label}.png", log=True,
                                         value_fmt="{:.1e}"))  # fmt: skip
        else:
            er = [
                dict(r, series=r["variant"])
                for r in tr
                if r["backend"] == "CPU" and r.get("maxabs_pytorch") is not None
            ]
            cats, series = _pivot(er, "model", "series", "maxabs_pytorch")
            if cats:
                made.append(grouped_barh(cats, series, "pytorch: max |Sentis CPU - PyTorch FP32 eager|",
                                         "max absolute error (log scale)", out / f"error_pytorch_{label}.png", log=True,
                                         value_fmt="{:.1e}"))  # fmt: skip
    return made


PROTOCOL_KEYS = ("warmup", "iterations", "trials")


def merge_reports(base: dict, patches: list[tuple[str, dict]]) -> dict:
    """Overlay follow-up runs (``patch_*_<label>.json``) onto a full run: models are replaced or appended by id.
    The measurement protocol must be identical, otherwise the numbers would not be comparable."""
    merged = dict(base, models=list(base.get("models", [])), merged_from=[])
    index = {m["id"]: i for i, m in enumerate(merged["models"])}
    for name, patch in patches:
        diff = {k: (base["config"].get(k), patch["config"].get(k)) for k in PROTOCOL_KEYS
                if base["config"].get(k) != patch["config"].get(k)}  # fmt: skip
        if diff:
            raise ValueError(f"{name}: protocol differs from the base run {diff}")
        for m in patch.get("models", []):
            if m["id"] in index:
                merged["models"][index[m["id"]]] = m
            else:
                index[m["id"]] = len(merged["models"])
                merged["models"].append(m)
        merged["merged_from"].append(name)
    return merged


def newest(pattern: str) -> Path | None:
    files = sorted(paths.RAW_RESULTS.glob(pattern), key=lambda p: p.stat().st_mtime)
    return files[-1] if files else None


GC_COLUMNS = ("gc_bytes_per_schedule", "gc_bytes_per_inference_with_download")


def blank_unmeasured_gc(rows: list[dict]) -> bool:
    """Blank GC columns when the recorder evidently reported nothing.

    DownloadToArray always allocates the output array, so if every successful run reports 0 bytes
    *including* the download, the "GC Allocated In Frame" recorder was unavailable (release player).
    Returns True when the columns were blanked."""
    ok = [r for r in rows if r.get("status") == "ok"]
    if not ok or any((r.get("gc_bytes_per_inference_with_download") or 0) > 0 for r in ok):
        return False
    for r in rows:
        for c in GC_COLUMNS:
            r[c] = None
    return True


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--editor", type=Path)
    ap.add_argument("--player", type=Path)
    ap.add_argument("--native", type=Path, default=paths.RESULTS / "python" / "native_local.json")
    ap.add_argument("--out", type=Path, default=paths.RESULTS)
    a = ap.parse_args(argv)
    native = json.loads(a.native.read_text(encoding="utf-8"))["records"] if a.native.exists() else []
    if native:
        write_csv([dict({k: v for k, v in n.items() if k != "latency_ms"}, **{f"lat_{k}": v for k, v in (n.get("latency_ms") or {}).items() if not isinstance(v, list)}) for n in native],
                  a.out / "summary" / "native.csv")  # fmt: skip
    summary = {}
    for label, p in (
        ("editor", a.editor or newest("unity_editor_*.json")),
        ("player", a.player or newest("unity_player_*.json")),
    ):
        if not p or not p.exists():
            continue
        rep = load_report(p)
        # follow-up runs recorded after the full run (same protocol) are overlaid by model id
        patch_files = sorted(
            f for f in paths.RAW_RESULTS.glob(f"patch_*_{label}.json") if f.stat().st_mtime > p.stat().st_mtime
        )
        if patch_files:
            rep = merge_reports(rep, [(f.name, load_report(f)) for f in patch_files])
            print(f"[analyze] {label}: merged {[f.name for f in patch_files]}")
        mrows, rrows = model_rows(rep), run_rows(rep)
        if blank_unmeasured_gc(rrows):
            print(f"[analyze] {label}: GC recorder reported 0 bytes even with DownloadToArray -> GC not measured")
        write_csv(mrows, a.out / "summary" / f"models_{label}.csv")
        write_csv(rrows, a.out / "summary" / f"runs_{label}.csv")
        figs = figures(rrows, mrows, native, a.out / "figures", label)
        (a.out / "summary" / f"report_{label}.md").write_text(markdown_report(mrows, rrows, label), encoding="utf-8")
        summary[label] = {"source": str(p.relative_to(paths.REPO)) if p.is_relative_to(paths.REPO) else str(p),
                          "merged_from": rep.get("merged_from", []),
                          "environment": rep.get("environment"), "success": success_summary(mrows, rrows),
                          "figures": [str(f.relative_to(a.out)) for f in figs]}  # fmt: skip
        print(f"[analyze] {label}: {len(mrows)} models, {len(rrows)} runs, {len(figs)} figures from {p.name}")
    (a.out / "summary").mkdir(parents=True, exist_ok=True)
    (a.out / "summary" / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
