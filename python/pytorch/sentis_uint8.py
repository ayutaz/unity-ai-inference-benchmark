"""Reproduce Sentis ``ModelQuantizer.QuantizeWeights(QuantizationType.Uint8)`` in PyTorch.

Sentis 2.6.1 (``Runtime/Core/Quantization/QuantizeConstantsPass.cs``) quantizes every float constant input of Conv /
ConvTranspose / Gather / Dense / MatMul layers (weights *and* biases) with ONE asymmetric uint8 scale per tensor:
``scale = (max(0, max) - min(0, min)) / 255``, ``zero_point = round(clamp(-min / scale, 0, 255))``. BatchNorm is already
folded into the preceding Conv at that point (the imported graph has no BatchNormalization layer), so a channel with a
tiny running variance becomes an outlier and the per-tensor scale wipes out the other channels.

    uv run python -m pytorch.sentis_uint8      # Top-1 on the real-image set (after common.realimages)
"""

from __future__ import annotations

import copy

import numpy as np
import torch
import torch.fx.experimental.optimization as fx_optimization


def quantize(t: torch.Tensor, per_channel: bool = False) -> torch.Tensor:
    """Quantize + dequantize like Sentis' QuantizeUint8Job / DequantizeUint8 (per_channel=True: one scale per dim 0)."""
    if per_channel and t.dim() > 1:
        return torch.stack([quantize(c) for c in t])
    mn, mx = float(t.min()), float(t.max())
    scale = (max(0.0, mx) - min(0.0, mn)) / 255
    if scale == 0:
        return t.clone()
    zp = round(min(max(-mn / scale, 0), 255))
    return ((torch.clamp(torch.round(t / scale) + zp, 0, 255) - zp) * scale).to(t.dtype)


def simulate(
    model: torch.nn.Module, per_channel: bool = False, bias: bool = True, only: str | None = None
) -> torch.nn.Module:
    """BN-folded copy of ``model`` with Conv2d / Linear weights (and biases) quantized; ``only``: one module name."""
    m = fx_optimization.fuse(copy.deepcopy(model).eval())
    targets = {n: x for n, x in m.named_modules() if isinstance(x, (torch.nn.Conv2d, torch.nn.Linear))}
    if only is not None:
        if only not in targets:
            raise ValueError(f"{only!r} is not a Conv2d / Linear of the folded model")
        targets = {only: targets[only]}
    with torch.no_grad():
        for mod in targets.values():
            mod.weight.copy_(quantize(mod.weight, per_channel))
            if bias and mod.bias is not None:
                mod.bias.copy_(quantize(mod.bias))
    return m


def main() -> int:
    from common import paths
    from pytorch import models

    labels = np.load(paths.DATA_ROOT / "realimages" / "labels.npy")
    for name in ("resnet18", "mobilenet_v3_small"):
        x = torch.from_numpy(np.load(paths.DATA_ROOT / "realimages" / f"imagenette_nchw_{name}.npy"))
        base = models.ZOO[name].build().eval()
        folded = fx_optimization.fuse(copy.deepcopy(base).eval())
        stem = next(n for n, x in folded.named_modules() if isinstance(x, torch.nn.Conv2d))
        w = dict(folded.named_modules())[stem].weight.detach().flatten(1).abs().max(1).values
        with torch.no_grad():
            ref = base(x).argmax(1).numpy()
            cases = {
                "fp32": base,
                "uint8 per-tensor (Sentis)": simulate(base),
                f"uint8 per-tensor, only {stem}": simulate(base, only=stem),
                "uint8 per-channel weights": simulate(base, per_channel=True),
            }
            for label, m in cases.items():
                p = m(x).argmax(1).numpy()
                print(f"{name:20s} {label:42s} top1_acc={(p == labels).mean():.2f} agree={(p == ref).mean():.2f}")
        print(f"{name:20s} folded {stem}: per-channel max |w| median={float(w.median()):.3g} max={float(w.max()):.3g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
