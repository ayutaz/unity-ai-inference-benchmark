"""torch.export -> Core ATen -> .pt2 following the Sentis 2.6 documentation, plus ONNX export of the same weights."""

from __future__ import annotations

import json
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import torch

INT32_MIN = torch.iinfo(torch.int32).min
INT32_MAX = torch.iinfo(torch.int32).max

_SUPPORTED = frozenset(json.loads((Path(__file__).with_name("sentis_supported_ops.json")).read_text())["ops"])


def _clamp(obj):
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, int):
        return max(INT32_MIN, min(INT32_MAX, obj))
    if isinstance(obj, (list, tuple)):
        return type(obj)(_clamp(o) for o in obj)
    return obj


def export_program(model, args, dynamic_shapes=None, decompose: bool = True):
    """Export, decompose to Core ATen and clamp python ints to int32 (Sentis docs, steps 1-4)."""
    ep = torch.export.export(model, tuple(args), dynamic_shapes=dynamic_shapes)
    if decompose:
        ep = ep.run_decompositions(torch.export.default_decompositions())
    for node in ep.graph_module.graph.nodes:
        node.args = tuple(_clamp(a) for a in getattr(node, "args", ()))
    ep.graph_module.recompile()
    return ep


class GlobalMeanPool(torch.nn.Module):
    """``AdaptiveAvgPool2d(1)`` as ``mean(dim=(2, 3))``. With ``keepdim=False`` it also replaces the following
    ``flatten(x, 1)`` (which becomes a no-op on a 2-D tensor), so no shape arithmetic on the batch dimension
    (``sym_size`` / ``_operator.mul``) ends up in the exported graph."""

    def __init__(self, keepdim: bool):
        super().__init__()
        self.keepdim = keepdim

    def forward(self, x):
        return x.mean(dim=(2, 3), keepdim=self.keepdim)


def patch_global_pool(model: torch.nn.Module, head: str = "avgpool") -> int:
    """Replace every ``AdaptiveAvgPool2d(1)`` in place: the classifier head pool (attribute ``head`` of the root module,
    the torchvision convention; squeeze-excitation blocks also call theirs ``avgpool``) with a 2-D mean, the others (e.g. squeeze-excitation) with an exact 4-D mean.
    Sentis 2.6.1 rejects ``torch.ops.aten.sym_size.int`` outputs ("Named symbolic ints are not supported"), which
    ``torch.flatten(x, 1)`` produces under a dynamic batch."""
    count = 0
    for parent in model.modules():
        for name, child in list(parent.named_children()):
            if isinstance(child, torch.nn.AdaptiveAvgPool2d) and child.output_size in (1, (1, 1)):
                setattr(parent, name, GlobalMeanPool(keepdim=not (parent is model and name == head)))
                count += 1
    return count


def save_pt2(ep, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.export.save(ep, str(path))
    return path


def exported_ops(ep) -> list[str]:
    """Sorted unique call_function targets, named like Sentis (``torch.ops.aten.add.Tensor``)."""
    ops = set()
    for n in ep.graph.nodes:
        if n.op != "call_function":
            continue
        if isinstance(n.target, torch._ops.OpOverload):
            ops.add(f"torch.ops.{n.target}")
        elif getattr(n.target, "__module__", "") == "_operator":
            continue  # getitem etc. are handled structurally by the importer
        else:
            ops.add(f"{getattr(n.target, '__module__', '?')}.{getattr(n.target, '__name__', n.target)}")
    return sorted(ops)


def unsupported_by_sentis(ops: list[str]) -> list[str]:
    """Ops not in Sentis 2.6.1 ``TorchModelConverter.k_SupportedOperators`` (static prediction only)."""
    return sorted(op for op in ops if op not in _SUPPORTED)


def dynamic_batch(spec, max_batch: int = 16, min_batch: int = 1):
    batch = torch.export.Dim("batch", min=min_batch, max=max_batch)
    return tuple({0: batch} for _ in spec.input_names)


def dynamic_seq(spec, max_seq: int = 64):
    seq = torch.export.Dim("seq", min=2, max=max_seq)
    return tuple({spec.dynamic_seq_axis: seq} for _ in spec.input_names)


@dataclass
class ExportResult:
    ok: bool
    ep: object = None
    ops: list[str] = field(default_factory=list)
    error: str = ""
    seconds: float = 0.0


def try_export(model, args, dynamic_shapes=None) -> ExportResult:
    t0 = time.perf_counter()
    try:
        ep = export_program(model, args, dynamic_shapes)
        return ExportResult(True, ep, exported_ops(ep), "", time.perf_counter() - t0)
    except Exception as e:  # noqa: BLE001 - we record every failure
        msg = f"{type(e).__name__}: {e}".strip()
        tb = traceback.format_exc(limit=3)
        return ExportResult(False, None, [], f"{msg[:2000]}\n{tb[-1500:]}", time.perf_counter() - t0)


def export_onnx(model, args, path: str | Path, input_names, output_names=None, dynamic_shapes=None) -> Path:
    """Same module / weights -> ONNX via the dynamo exporter (default in torch 2.9)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        tuple(args),
        str(path),
        input_names=list(input_names),
        output_names=list(output_names) if output_names else None,
        dynamo=True,
        dynamic_shapes=dynamic_shapes,
        external_data=False,
        optimize=True,
        verbose=False,
    )
    return path
