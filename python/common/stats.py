"""Latency statistics. Percentiles use numpy's default (linear) method; the Unity side uses the same definition."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def latency_stats(samples: Sequence[float]) -> dict:
    xs = np.asarray(list(samples), dtype=np.float64)
    if xs.size == 0:
        raise ValueError("no samples")
    return {
        "n": int(xs.size),
        "mean": float(xs.mean()),
        "std": float(xs.std(ddof=1)) if xs.size > 1 else 0.0,
        "min": float(xs.min()),
        "max": float(xs.max()),
        "p50": float(np.percentile(xs, 50)),
        "p95": float(np.percentile(xs, 95)),
        "p99": float(np.percentile(xs, 99)),
    }


def aggregate_trials(trials: Sequence[Sequence[float]]) -> dict:
    """Pool all iterations for percentiles; report spread of per-trial means separately."""
    trials = [list(t) for t in trials if len(t) > 0]
    if not trials:
        raise ValueError("no trials")
    pooled = latency_stats([x for t in trials for x in t])
    means = [float(np.mean(t)) for t in trials]
    pooled["n_trials"] = len(trials)
    pooled["trial_means"] = means
    pooled["trial_mean_std"] = float(np.std(means, ddof=1)) if len(means) > 1 else 0.0
    return pooled
