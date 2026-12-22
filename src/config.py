"""Central configuration for paths, splits, and leak-free evaluation protocol."""
import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
WORKSPACE_DIR = PROJECT_DIR.parent
SPLITS_DIR = WORKSPACE_DIR / "splits"
OUTPUT_DIR = PROJECT_DIR / "outputs"
EDA_DIR = OUTPUT_DIR / "eda"
RESULTS_DIR = OUTPUT_DIR / "results"
CACHE_DIR = OUTPUT_DIR / "cache"

# Keep matplotlib cache inside workspace so sandboxed runs are fast & quiet
_mpl_dir = CACHE_DIR / "matplotlib"
_mpl_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_mpl_dir))

LOOKBACK_DAYS = 15
HORIZON_DAYS = 1
N_TICKERS = 308
TIMEZONE = "Asia/Shanghai"

SPLIT_NAMES = ("train", "val", "test")
RANDOM_SEED = 42
