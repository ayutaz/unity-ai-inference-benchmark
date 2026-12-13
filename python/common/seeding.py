"""Seed helpers (seed 42 everywhere)."""

from __future__ import annotations

import os
import random

import numpy as np

SEED = 42


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:  # pragma: no cover
        pass


def rng(seed: int = SEED, salt: str = "") -> np.random.Generator:
    """Deterministic generator; ``salt`` gives independent streams per model/input."""
    h = sum((i + 1) * ord(c) for i, c in enumerate(salt))
    return np.random.default_rng(seed + h)
