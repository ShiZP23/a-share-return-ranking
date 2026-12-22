"""Resolve inputs and keep generated artifacts out of the source tree."""

import os
from pathlib import Path

ROOT = Path(
    os.environ.get(
        "SPRINT_ROOT", Path(__file__).resolve().parent.parent / "a-share-return-ranking"
    )
).resolve()
if not (ROOT / "experiments/sprint16/filter16.py").is_file():
    raise SystemExit("Set SPRINT_ROOT to a checkout of the main branch.")
HERE = ROOT / "outputs" / "stocklab"
HERE.mkdir(parents=True, exist_ok=True)
LAB = (
    Path(os.environ["STOCKLAB_DIR"]).resolve()
    if os.environ.get("STOCKLAB_DIR")
    else None
)
