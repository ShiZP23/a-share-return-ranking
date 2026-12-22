"""Build signals for one static fit and three quarterly fits without loading any base predictions."""
import importlib
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.config import LOOKBACK_DAYS,OUTPUT_DIR
from src.retrieval import compute_dual_retrieval_signals
import numpy as np
import torch

wf = importlib.import_module("05_walk_forward")
OUT = OUTPUT_DIR / "revised"
SEEDS = (42,1024,2026,7,99,123,314,512,777,888)

def masks(df):
    start = df.date.unique()[LOOKBACK_DAYS-1]
    yield "static", ((df.split=="train") & df.is_valid_target & (df.date>=start)).to_numpy(), "target_log_ret"
    for fold in wf.QUARTER_FOLDS:
        train,val,_ = wf.make_fold_masks(df,fold)
        yield fold["name"],train|val,"wf_target_log_ret"

def main():
    torch.set_num_threads(4)
    df,_=wf.build_continuous_panel()
    dest=OUT/'banks'
    dest.mkdir(exist_ok=True,parents=True)
    for fold,fit,target in masks(df):
        for seed in ((42,) if fold=="static" else SEEDS):
            sig=compute_dual_retrieval_signals(df,fit,target_col=target,seed=seed)
            np.savez(dest/f'{fold}_{seed}.npz',event=sig.ev_cs_gated,vol=sig.vol_rel,fit=fit)
            print(fold,seed,fit.sum(),flush=True)
if __name__ == '__main__':
    main()
