"""Fit the published Sprint 19 price heads for the fixed validation and test periods."""

from pathlib import Path
import os, sys

os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="4", MKL_NUM_THREADS="1")
from paths_local import ROOT

sys.path.insert(0, str(ROOT / "experiments/sprint19"))

import law19 as law

os.chdir(ROOT)
law.W = Path(
    "outputs/stocklab/weights"
)  # LightGBM's Windows file API requires ASCII paths.

if __name__ == "__main__":
    law.W.mkdir(parents=True, exist_ok=True)
    p = law.panel()
    x, _ = law.features(p[law.FIELDS])
    assert x.shape == (687, 308, 67)
    for fold, start in [(3, 609), (4, 619)]:
        law.fit(p, x, fold, start)
    print("Fixed heads ready.")
