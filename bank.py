"""Build the fixed, seed 42 event bank using original prices and news."""

import os, sys

os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
from paths_local import ROOT, HERE

sys.path.insert(0, str(ROOT))
from src.data import load_prices
from src.features import build_feature_panel, PRICE_DAILY_COLS
from src.retrieval import compute_dual_retrieval_signals
import numpy as np
import torch

if __name__ == "__main__":
    torch.set_num_threads(4)
    p = load_prices()
    df, _, _ = build_feature_panel(p)
    df = df.sort_values(["date", "clean_ticker"]).reset_index(drop=True)
    print("Panel", df.shape, flush=True)
    np.save(HERE / "price_inputs.npy", df[PRICE_DAILY_COLS].to_numpy(dtype="f"))
    fit = (
        (df.split == "train") & df.is_valid_target & (df.date >= df.date.unique()[14])
    ).to_numpy()
    sig = compute_dual_retrieval_signals(df, fit, seed=42)
    dest = HERE / "banks"
    dest.mkdir(parents=True, exist_ok=True)
    np.savez(dest / "static_42.npz", event=sig.ev_cs_gated, vol=sig.vol_rel, fit=fit)
    print("Retrieved", len(sig.ev_cs_gated), "rows from", fit.sum(), "training rows.")
