"""Minimal models that isolate operators / features the Sentis docs mark as unsupported or restricted.

Every probe has a ``raw`` model (the natural PyTorch code) and a ``workaround`` model that is numerically
equivalent in eager mode but only uses operators Sentis supports.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from common.seeding import SEED, rng


def _randn(name: str, shape) -> torch.Tensor:
    return torch.from_numpy(rng(SEED, f"probe/{name}/{tuple(shape)}").standard_normal(shape).astype(np.float32))


@dataclass
class Probe:
    name: str
    description: str
    build_raw: Callable[[], nn.Module]
    build_workaround: Callable[[], nn.Module]
    example_inputs: Callable[[], tuple[torch.Tensor, ...]]
    input_names: list[str]
    expected_unsupported_op: str | None  # op that a static check flags (None = op-level ok, restriction is in args)
    sentis_doc_note: str
    rtol: float = 1e-5
    atol: float = 1e-5


# --- LayerNorm over two dims (Sentis: normalized_shape of rank > 1 is not supported) -------------
class LayerNorm2D(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln = nn.LayerNorm([8, 16])
        with torch.no_grad():
            self.ln.weight.copy_(_randn("ln2d_w", (8, 16)))
            self.ln.bias.copy_(_randn("ln2d_b", (8, 16)))

    def forward(self, x):
        return self.ln(x)


class LayerNorm2DWorkaround(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln = nn.LayerNorm(128)
        with torch.no_grad():
            self.ln.weight.copy_(_randn("ln2d_w", (8, 16)).reshape(-1))
            self.ln.bias.copy_(_randn("ln2d_b", (8, 16)).reshape(-1))

    def forward(self, x):
        return self.ln(x.flatten(-2)).unflatten(-1, (8, 16))


# --- LayerNorm without affine params (Sentis: weight and bias must be provided) -------------------
class LayerNormNoAffine(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln = nn.LayerNorm(64, elementwise_affine=False)

    def forward(self, x):
        return self.ln(x)


class LayerNormNoAffineWorkaround(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln = nn.LayerNorm(64)  # weight=1, bias=0 by default

    def forward(self, x):
        return self.ln(x)


# --- GroupNorm with groups != channels (Sentis maps native_group_norm to InstanceNormalization) ---
class GroupNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.gn = nn.GroupNorm(2, 8)
        with torch.no_grad():
            self.gn.weight.copy_(_randn("gn_w", (8,)))
            self.gn.bias.copy_(_randn("gn_b", (8,)))

    def forward(self, x):
        return self.gn(x)


class GroupNormWorkaround(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(_randn("gn_w", (8,)))
        self.bias = nn.Parameter(_randn("gn_b", (8,)))

    def forward(self, x):
        n, c, h, w = x.shape
        g = x.reshape(n, 2, (c // 2) * h * w)
        mean = g.mean(-1, keepdim=True)
        var = ((g - mean) ** 2).mean(-1, keepdim=True)
        y = ((g - mean) / torch.sqrt(var + 1e-5)).reshape(n, c, h, w)
        return y * self.weight.reshape(1, c, 1, 1) + self.bias.reshape(1, c, 1, 1)


# --- MaxPool ceil_mode (Sentis: ceil_mode is ignored) --------------------------------------------
class MaxPoolCeil(nn.Module):
    def forward(self, x):
        return F.max_pool2d(x, 2, ceil_mode=True)


class MaxPoolCeilWorkaround(nn.Module):
    def forward(self, x):
        return F.max_pool2d(F.pad(x, (0, 1, 0, 1), value=-1e9), 2)


# --- Adaptive average pool with non-uniform windows (Sentis: window sizes must be the same) -------
class AdaptivePoolNonUniform(nn.Module):
    def forward(self, x):
        return F.adaptive_avg_pool2d(x, (3, 3))


class AdaptivePoolNonUniformWorkaround(nn.Module):
    def forward(self, x):
        h, w = x.shape[-2], x.shape[-1]
        rows = []
        for i in range(3):
            h0, h1 = (i * h) // 3, math.ceil((i + 1) * h / 3)
            cols = [x[..., h0:h1, (j * w) // 3 : math.ceil((j + 1) * w / 3)].mean((-2, -1)) for j in range(3)]
            rows.append(torch.stack(cols, -1))
        return torch.stack(rows, -2)


# --- FFT (Sentis: aten._fft_r2c unsupported; complex dtypes unsupported) ----------------------------
class RFFTMag(nn.Module):
    def forward(self, x):
        return torch.fft.rfft(x, dim=-1).abs()


class RFFTMagWorkaround(nn.Module):
    def __init__(self, n: int = 32):
        super().__init__()
        k = torch.arange(n // 2 + 1, dtype=torch.float64)
        t = torch.arange(n, dtype=torch.float64)
        ang = 2 * math.pi * t[:, None] * k[None, :] / n
        self.register_buffer("cos", torch.cos(ang).float())
        self.register_buffer("sin", torch.sin(ang).float())

    def forward(self, x):
        re = x @ self.cos
        im = x @ self.sin
        return torch.sqrt(re * re + im * im)


# --- EmbeddingBag (Sentis: aten._embedding_bag unsupported) ---------------------------------------
class EmbBag(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.EmbeddingBag(100, 16, mode="mean")
        with torch.no_grad():
            self.emb.weight.copy_(_randn("embbag", (100, 16)))

    def forward(self, idx):
        return self.emb(idx)


class EmbBagWorkaround(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(100, 16)
        with torch.no_grad():
            self.emb.weight.copy_(_randn("embbag", (100, 16)))

    def forward(self, idx):
        return self.emb(idx).mean(1)


# --- cdist (Sentis: aten._cdist_forward unsupported) ----------------------------------------------
class CDist(nn.Module):
    def forward(self, a, b):
        return torch.cdist(a, b)


class CDistWorkaround(nn.Module):
    def forward(self, a, b):
        a2 = (a * a).sum(-1, keepdim=True)
        b2 = (b * b).sum(-1).unsqueeze(-2)
        return torch.sqrt(torch.clamp(a2 + b2 - 2 * a @ b.transpose(-1, -2), min=0.0))


# --- scaled_dot_product_attention (decomposition check) -------------------------------------------
class SDPA(nn.Module):
    def forward(self, q, k, v):
        return F.scaled_dot_product_attention(q, k, v)


class SDPAWorkaround(nn.Module):
    def forward(self, q, k, v):
        w = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1]), dim=-1)
        return w @ v


# --- Buffer mutation in forward (Sentis: Python side effects / mutation unsupported) --------------
class BufferMutation(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("count", torch.zeros(1))

    def forward(self, x):
        self.count.add_(1.0)
        return x + self.count


class BufferMutationWorkaround(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("count", torch.zeros(1))

    def forward(self, x):
        return x + (self.count + 1.0)


def _inputs(*specs):
    def f():
        out = []
        for name, shape, kind in specs:
            if kind == "index":
                g = rng(SEED, f"probe/{name}")
                out.append(torch.from_numpy(g.integers(0, 100, size=shape).astype(np.int64)))
            else:
                out.append(_randn(name, shape))
        return tuple(out)

    return f


PROBES: dict[str, Probe] = {
    p.name: p
    for p in [
        Probe("layernorm_2d", "nn.LayerNorm([8,16]) over the last two dims", LayerNorm2D, LayerNorm2DWorkaround,
              _inputs(("x", (1, 4, 8, 16), "f")), ["x"], None,
              "native_layer_norm: normalized_shape of rank greater than 1 is not supported", 1e-4, 1e-4),
        Probe("layernorm_no_affine", "nn.LayerNorm(64, elementwise_affine=False)", LayerNormNoAffine,
              LayerNormNoAffineWorkaround, _inputs(("x", (1, 8, 64), "f")), ["x"], None,
              "native_layer_norm: weight and bias must be provided", 1e-4, 1e-4),
        Probe("groupnorm", "nn.GroupNorm(2 groups, 8 channels)", GroupNorm, GroupNormWorkaround,
              _inputs(("x", (1, 8, 6, 6), "f")), ["x"], None,
              "native_group_norm -> InstanceNormalization", 1e-4, 1e-4),
        Probe("maxpool_ceil", "F.max_pool2d(k=2, ceil_mode=True) on 7x7", MaxPoolCeil, MaxPoolCeilWorkaround,
              _inputs(("x", (1, 3, 7, 7), "f")), ["x"], None,
              "max_pool2d_with_indices: dilation and ceil_mode arguments are ignored"),
        Probe("adaptive_pool_nonuniform", "F.adaptive_avg_pool2d(7x7 -> 3x3)", AdaptivePoolNonUniform,
              AdaptivePoolNonUniformWorkaround, _inputs(("x", (1, 3, 7, 7), "f")), ["x"], None,
              "_adaptive_avg_pool2d: Window sizes must be the same"),
        Probe("fft_rfft", "torch.fft.rfft(x).abs()", RFFTMag, RFFTMagWorkaround,
              _inputs(("x", (1, 4, 32), "f")), ["x"], "torch.ops.aten._fft_r2c.default",
              "aten._fft_r2c unsupported, complex dtypes unsupported", 1e-4, 1e-4),
        Probe("embedding_bag", "nn.EmbeddingBag(mode='mean')", EmbBag, EmbBagWorkaround,
              _inputs(("idx", (2, 5), "index")), ["idx"], "torch.ops.aten._embedding_bag.default",
              "aten._embedding_bag unsupported"),
        Probe("cdist", "torch.cdist(a, b)", CDist, CDistWorkaround,
              _inputs(("a", (1, 8, 16), "f"), ("b", (1, 12, 16), "f")), ["a", "b"],
              "torch.ops.aten._cdist_forward.default", "aten._cdist_forward unsupported", 1e-4, 1e-4),
        Probe("sdpa", "F.scaled_dot_product_attention", SDPA, SDPAWorkaround,
              _inputs(("q", (1, 4, 16, 32), "f"), ("k", (1, 4, 16, 32), "f"), ("v", (1, 4, 16, 32), "f")),
              ["q", "k", "v"], None, "not listed; decomposed by default_decompositions()", 1e-4, 1e-4),
        Probe("buffer_mutation", "self.count.add_(1) inside forward", BufferMutation, BufferMutationWorkaround,
              _inputs(("x", (1, 8), "f")), ["x"], None,
              "Python side effects: mutation of tensors during forward is not supported"),
    ]
}  # fmt: skip
