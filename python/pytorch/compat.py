"""torch version compatibility check for the .pt2 path: export the zoo with the *installed* torch and list ops that
Sentis 2.6.1 does not convert (static check). CI runs this with the newest torch and diffs against the pinned 2.9.1.

Usage: uv run python -m pytorch.compat [--out results/python/torch_compat_<ver>.json] [--baseline file.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from common import paths
from pytorch import export
from pytorch import models as _models
from pytorch import probes as _probes

SENTIS_SUPPORTED_TORCH = "2.9.1"  # TorchModelConverter.m_SupportedTorchVersion in Sentis 2.6.1


def _one(module, args) -> dict:
    r = export.try_export(module, args)
    return {"ok": r.ok, "ops": r.ops, "unsupported": export.unsupported_by_sentis(r.ops) if r.ok else [],
            "error": r.error.splitlines()[0][:300] if r.error else "", "seconds": round(r.seconds, 3)}  # fmt: skip


def report(models: list[str] | None = None, probes: list[str] | None = None) -> dict:
    out = {"torch": torch.__version__, "sentis_supported_torch": SENTIS_SUPPORTED_TORCH, "models": {}, "probes": {}}
    for name in models if models is not None else list(_models.ZOO):
        spec = _models.ZOO[name]
        try:
            out["models"][name] = _one(spec.build(), spec.example_inputs())
        except Exception as e:  # noqa: BLE001 - e.g. torchvision missing / incompatible with this torch
            out["models"][name] = {"ok": False, "ops": [], "unsupported": [], "error": f"{type(e).__name__}: {e}"[:300]}
    for name in probes if probes is not None else list(_probes.PROBES):
        p = _probes.PROBES[name]
        out["probes"][name] = _one(p.build_raw(), p.example_inputs())
    return out


def diff(base: dict, new: dict) -> dict:
    res = {}
    for section in ("models", "probes"):
        for name, n in new.get(section, {}).items():
            b = base.get(section, {}).get(name)
            if b is None:
                continue
            res.setdefault(section, {})[name] = {
                "added_ops": sorted(set(n["ops"]) - set(b["ops"])),
                "removed_ops": sorted(set(b["ops"]) - set(n["ops"])),
                "newly_unsupported": sorted(set(n["unsupported"]) - set(b["unsupported"])),
                "ok_changed": n["ok"] != b["ok"],
            }
    return res


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    ap.add_argument("--baseline", type=Path)
    a = ap.parse_args(argv)
    r = report()
    if a.baseline and a.baseline.exists():
        r["diff_vs_baseline"] = {"baseline_torch": json.loads(a.baseline.read_text())["torch"],
                                 **diff(json.loads(a.baseline.read_text()), r)}  # fmt: skip
    out = a.out or paths.RESULTS / "python" / f"torch_compat_{torch.__version__.split('+')[0]}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(r, indent=2), encoding="utf-8")
    bad = {k: v["unsupported"] for s in ("models", "probes") for k, v in r[s].items() if v["unsupported"]}
    failed = [k for s in ("models", "probes") for k, v in r[s].items() if not v["ok"]]
    print(f"[compat] torch {r['torch']}: export failed={failed} unsupported={bad} -> {out}")


if __name__ == "__main__":
    main()
