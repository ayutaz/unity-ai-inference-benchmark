"""torch.export -> Core ATen -> .pt2 following the Sentis 2.6 documentation, plus ONNX export of the same weights."""

from __future__ import annotations

import json
import math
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


class TokenLinear(torch.nn.Module):
    """``nn.Linear`` over the last dim of a ``(B, S, E)`` tensor, written as a kernel-1 ``conv1d``.

    Core ATen decomposes ``linear`` on 3-D input into ``view(B*S, E) -> mm -> view(B, S, D)``, which needs
    ``sym_size`` / ``_operator.mul`` under a dynamic batch or sequence; ``convolution`` needs neither."""

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor):
        super().__init__()
        self.weight = torch.nn.Parameter(weight.detach().clone().unsqueeze(-1))  # (out, in, 1)
        self.bias = torch.nn.Parameter(bias.detach().clone())

    def forward(self, x):
        return torch.nn.functional.conv1d(x.transpose(1, 2), self.weight, self.bias).transpose(1, 2)


class HeadwiseSelfAttention(torch.nn.Module):
    """Self-attention equal to ``nn.MultiheadAttention(batch_first=True)`` without reshaping the batch / sequence:
    one projection per head (``TokenLinear``), ``bmm`` attention per head, heads joined with ``cat``."""

    batch_first = False  # keeps TransformerEncoder(Layer) off the fused fast path, which needs MultiheadAttention

    def __init__(self, mha: torch.nn.MultiheadAttention):
        super().__init__()
        e, h = mha.embed_dim, mha.num_heads
        d = e // h
        self.scale = 1.0 / math.sqrt(d)
        w, b = mha.in_proj_weight, mha.in_proj_bias

        def heads(offset):
            return torch.nn.ModuleList(
                TokenLinear(w[offset + i * d : offset + (i + 1) * d], b[offset + i * d : offset + (i + 1) * d])
                for i in range(h)
            )

        self.q, self.k, self.v = heads(0), heads(e), heads(2 * e)
        self.out = TokenLinear(mha.out_proj.weight, mha.out_proj.bias)

    def forward(self, query, key, value, attn_mask=None, key_padding_mask=None, need_weights=False, is_causal=False,
                **_):  # fmt: skip
        if attn_mask is not None or key_padding_mask is not None:
            raise NotImplementedError("masks are not supported by HeadwiseSelfAttention")
        out = [
            torch.softmax(torch.bmm(q(query), k(key).transpose(1, 2)) * self.scale, dim=-1).bmm(v(value))
            for q, k, v in zip(self.q, self.k, self.v, strict=True)
        ]
        return self.out(torch.cat(out, dim=-1)), None


def patch_transformer_encoder(model: torch.nn.Module) -> int:
    """Rewrite every ``nn.TransformerEncoderLayer(batch_first=True)`` in place so that ``torch.export`` with a dynamic
    batch or sequence emits no ``sym_size`` / ``_operator`` nodes (Sentis 2.6.1 rejects both). Returns the layer count."""
    count = 0
    for layer in model.modules():
        if isinstance(layer, torch.nn.TransformerEncoderLayer):
            if not layer.self_attn.batch_first:
                raise ValueError("only batch_first=True layers are supported")
            layer.self_attn = HeadwiseSelfAttention(layer.self_attn)
            layer.linear1 = TokenLinear(layer.linear1.weight, layer.linear1.bias)
            layer.linear2 = TokenLinear(layer.linear2.weight, layer.linear2.bias)
            count += 1
    return count


class UnrolledLSTM(torch.nn.Module):
    """``nn.LSTM(batch_first=True)`` with a zero initial state, written per time step with 2-D ``addmm`` only.

    ``aten.lstm`` is decomposed by torch.export into cell ops that build ``zeros(B, H)`` and reshape with
    ``_operator.mul`` under a dynamic batch; here the first step simply has no recurrent term, and the outputs are
    joined with ``unsqueeze`` + ``cat`` (``stack`` decomposes into ``cat`` + ``view(B, ...)``)."""

    def __init__(self, lstm: torch.nn.LSTM):
        super().__init__()
        if not lstm.batch_first or lstm.bidirectional or lstm.proj_size:
            raise ValueError("only batch_first, unidirectional LSTMs without projection are supported")
        self.layers = torch.nn.ModuleList()
        for i in range(lstm.num_layers):
            ih = torch.nn.Linear(lstm.input_size if i == 0 else lstm.hidden_size, 4 * lstm.hidden_size)
            hh = torch.nn.Linear(lstm.hidden_size, 4 * lstm.hidden_size, bias=False)
            with torch.no_grad():
                ih.weight.copy_(getattr(lstm, f"weight_ih_l{i}"))
                ih.bias.copy_(getattr(lstm, f"bias_ih_l{i}") + getattr(lstm, f"bias_hh_l{i}"))
                hh.weight.copy_(getattr(lstm, f"weight_hh_l{i}"))
            self.layers.append(torch.nn.ModuleList([ih, hh]))

    def forward(self, x, hx=None):
        if hx is not None:
            raise NotImplementedError("an explicit initial state is not supported")
        steps = [x[:, t] for t in range(x.shape[1])]
        for ih, hh in self.layers:
            h = c = None
            out = []
            for xt in steps:
                gates = ih(xt) if h is None else ih(xt) + hh(h)
                i, f, g, o = gates.chunk(4, dim=1)
                i, f, g, o = torch.sigmoid(i), torch.sigmoid(f), torch.tanh(g), torch.sigmoid(o)
                c = i * g if c is None else f * c + i * g
                h = o * torch.tanh(c)
                out.append(h)
            steps = out
        return torch.cat([h.unsqueeze(1) for h in steps], dim=1), None


def patch_lstm(model: torch.nn.Module) -> int:
    """Replace every ``nn.LSTM`` with ``UnrolledLSTM`` in place (dynamic batch only: the time loop stays unrolled,
    as in torch.export's own decomposition, so the sequence length cannot be dynamic). Returns the count."""
    count = 0
    for parent in model.modules():
        for name, child in list(parent.named_children()):
            if isinstance(child, torch.nn.LSTM):
                setattr(parent, name, UnrolledLSTM(child))
                count += 1
    return count


def patch_for_dynamic_shapes(model: torch.nn.Module) -> list[str]:
    """Apply every symbolic-shape workaround that matches the model; returns a description of each applied patch."""
    done = []
    if n := patch_global_pool(model):
        done.append(f"{n} AdaptiveAvgPool2d(1) -> mean(dim=(2,3))")
    if n := patch_lstm(model):
        done.append(f"{n} LSTM: per-step addmm cell, no zeros(B, H) initial state, unsqueeze + cat output")
    if n := patch_transformer_encoder(model):
        done.append(f"{n} TransformerEncoderLayer: linear -> kernel-1 conv1d, attention per head with bmm (no view)")
    return done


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
            if n.target.__name__ != "getitem":  # getitem is folded into multi-output nodes when serialized
                ops.add(f"_operator.{n.target.__name__}")  # symbolic shape arithmetic; Sentis rejects it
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
