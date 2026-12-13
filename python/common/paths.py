"""Repository paths."""

from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
UNITY_PROJECT = REPO / "UnityProject"
MODELS_ROOT = UNITY_PROJECT / "Assets" / "Models"
DATA_ROOT = UNITY_PROJECT / "Assets" / "StreamingAssets" / "bench"
MANIFEST = DATA_ROOT / "manifest.json"
RESULTS = REPO / "results"
RAW_RESULTS = RESULTS / "raw"
ASSET_PREFIX = "Assets/Models"
