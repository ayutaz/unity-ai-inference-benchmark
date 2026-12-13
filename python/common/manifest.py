"""Model manifest shared between Python generators and the Unity benchmark.

The JSON layout avoids dictionaries inside entries so that Unity's ``JsonUtility`` can read it.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class TensorSpec:
    name: str
    shape: list[int]
    dtype: str
    file: str = ""  # path relative to StreamingAssets/bench (inputs only)
    quant_scale: float = 0.0  # LiteRT int8 I/O
    quant_zero_point: int = 0


@dataclass
class ModelEntry:
    id: str
    track: str  # pytorch | litert
    model: str
    variant: str
    format: str  # pt2 | tflite | onnx
    precision: str  # fp32 | fp16 | bf16 | dynamic_range | int8
    asset_path: str  # relative to UnityProject/
    inputs: list[TensorSpec] = field(default_factory=list)
    outputs: list[TensorSpec] = field(default_factory=list)
    # runtime name -> one reference file per output (relative to StreamingAssets/bench)
    references: dict[str, list[str]] = field(default_factory=dict)
    dynamic: bool = False
    # alternative input sets for dynamic-shape checks: list of {"inputs": [...], "references": {...}}
    extra_input_sets: list[dict] = field(default_factory=list)
    signature: str = ""
    category: str = "model"  # model | probe | signature
    task: str = ""  # classification | regression | sequence
    notes: str = ""
    export_ok: bool = True
    export_error: str = ""
    convert_time_s: float = 0.0
    file_size_bytes: int = 0
    source_ops: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    # "" | "Float16" | "Uint8": Unity applies ModelQuantizer.QuantizeWeights after ModelLoader.Load (weight-only)
    sentis_quantize: str = ""
    # real-image evaluation (common.realimages): {"tag", "count", "input": TensorSpec-like dict with shape [N, ...],
    # "labels_file", "references": {runtime: file with outputs [N, ...]}}; empty when not evaluated
    eval_set: dict = field(default_factory=dict)

    def to_json(self) -> dict:
        d = asdict(self)
        d["references"] = [{"runtime": k, "files": v} for k, v in self.references.items()]
        for s in d["extra_input_sets"]:
            if isinstance(s.get("references"), dict):
                s["references"] = [{"runtime": k, "files": v} for k, v in s["references"].items()]
        if isinstance(d["eval_set"].get("references"), dict):  # JsonUtility (Unity) cannot read dictionaries
            d["eval_set"]["references"] = [{"runtime": k, "files": [v]} for k, v in d["eval_set"]["references"].items()]
        return d

    @classmethod
    def from_json(cls, d: dict) -> ModelEntry:
        d = dict(d)
        d["inputs"] = [TensorSpec(**t) for t in d.get("inputs", [])]
        d["outputs"] = [TensorSpec(**t) for t in d.get("outputs", [])]
        d["references"] = {r["runtime"]: r["files"] for r in d.get("references", [])}
        for s in d.get("extra_input_sets", []):
            if isinstance(s.get("references"), list):
                s["references"] = {r["runtime"]: r["files"] for r in s["references"]}
        ev = d.get("eval_set") or {}
        if isinstance(ev.get("references"), list):
            d["eval_set"] = dict(ev, references={r["runtime"]: r["files"][0] for r in ev["references"]})
        known = cls.__dataclass_fields__.keys()
        return cls(**{k: v for k, v in d.items() if k in known})


@dataclass
class Manifest:
    entries: list[ModelEntry] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    def upsert(self, entry: ModelEntry) -> None:
        for i, e in enumerate(self.entries):
            if e.id == entry.id:
                self.entries[i] = entry
                return
        self.entries.append(entry)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {"meta": self.meta, "entries": [e.to_json() for e in self.entries]}
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> Manifest:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(entries=[ModelEntry.from_json(e) for e in data.get("entries", [])], meta=data.get("meta", {}))


def merge_into(path: str | Path, entries: list[ModelEntry], track: str, meta: dict | None = None) -> Manifest:
    """Replace every entry of ``track`` in the manifest at ``path`` with ``entries``."""
    path = Path(path)
    m = Manifest.load(path) if path.exists() else Manifest()
    m.entries = [e for e in m.entries if e.track != track] + list(entries)
    m.entries.sort(key=lambda e: e.id)
    if meta:
        m.meta.setdefault("tracks", {})[track] = meta
    m.save(path)
    return m


SENTIS_QUANTIZE = {"sentis_fp16": "Float16", "sentis_uint8": "Uint8"}


def sentis_quantized_variants(base: ModelEntry) -> list[ModelEntry]:
    """Same asset as ``base`` (an FP32 model), quantized by Sentis itself at load time instead of by the converter."""
    import copy

    out = []
    for suffix, qtype in SENTIS_QUANTIZE.items():
        e = copy.deepcopy(base)
        e.id, e.variant, e.precision, e.sentis_quantize = (
            f"{base.id}+{suffix}",
            f"{base.variant}+{suffix}",
            suffix,
            qtype,
        )
        e.notes = (e.notes + " | " if e.notes else "") + f"ModelQuantizer.QuantizeWeights({qtype}) after load"
        out.append(e)
    return out
