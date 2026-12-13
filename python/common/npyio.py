"""Write .npy files in the simple form the Unity NpyReader understands (little endian, C order)."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def save(path: str | Path, array) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    a = np.asarray(array)
    a = np.ascontiguousarray(a.astype(a.dtype.newbyteorder("<"), copy=False))
    np.save(path, a, allow_pickle=False)
    return path
