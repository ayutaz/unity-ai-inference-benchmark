"""Numerical error metrics shared by every track (computed in float64)."""

from __future__ import annotations

import numpy as np


def _flat_pair(out, ref) -> tuple[np.ndarray, np.ndarray]:
    o = np.asarray(out, dtype=np.float64).reshape(-1)
    r = np.asarray(ref, dtype=np.float64).reshape(-1)
    if o.size != r.size:
        raise ValueError(f"size mismatch: output has {o.size} elements, reference has {r.size}")
    return o, r


def error_metrics(out, ref) -> dict:
    """MAE / RMSE / max absolute error between ``out`` and ``ref`` (flattened)."""
    o, r = _flat_pair(out, ref)
    has_nan = bool(np.isnan(o).any() or np.isnan(r).any())
    if o.size == 0:
        return {"mae": 0.0, "rmse": 0.0, "max_abs": 0.0, "n": 0, "has_nan": has_nan}
    d = np.abs(o - r)
    return {
        "mae": float(d.mean()),
        "rmse": float(np.sqrt(np.mean(d * d))),
        "max_abs": float(d.max()),
        "ref_abs_max": float(np.abs(r).max()),
        "n": int(o.size),
        "has_nan": has_nan,
    }


def top1_agreement(out, ref) -> float:
    """Fraction of rows whose argmax matches (last axis is the class axis)."""
    o = np.asarray(out)
    r = np.asarray(ref)
    o = o.reshape(-1, o.shape[-1])
    r = r.reshape(-1, r.shape[-1])
    if o.shape != r.shape:
        raise ValueError(f"shape mismatch {o.shape} vs {r.shape}")
    return float(np.mean(np.argmax(o, axis=-1) == np.argmax(r, axis=-1)))


def cosine_similarity(out, ref) -> float:
    o, r = _flat_pair(out, ref)
    denom = np.linalg.norm(o) * np.linalg.norm(r)
    if denom == 0:
        return 1.0 if np.allclose(o, r) else 0.0
    return float(np.dot(o, r) / denom)
