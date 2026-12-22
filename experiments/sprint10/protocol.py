"""Fixed folds. Training ends two full calendar months before a forecast period."""
import importlib
import sys
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from src.config import OUTPUT_DIR
wf=importlib.import_module('05_walk_forward')
rd=importlib.import_module('10_wf_grand_push')
OUT=OUTPUT_DIR/'sprint10'
OLD=OUTPUT_DIR/'revised'
OUT.mkdir(parents=True,exist_ok=True)
KEYS=['date','clean_ticker']

def historical(start):
    s=pd.Timestamp(start)
    end=s+pd.DateOffset(months=4)-pd.Timedelta(days=1)
    v=s-pd.DateOffset(months=2)
    return dict(name='H'+s.strftime('%Y%m'),train_end=str((v-pd.Timedelta(days=1)).date()),
                val_start=str(v.date()),val_end=str((s-pd.Timedelta(days=1)).date()),
                test_start=str(s.date()),test_end=str(end.date()))
HIST=[historical(s) for s in pd.date_range('2023-05-01','2025-01-01',freq='4MS')]
TEST=list(wf.QUARTER_FOLDS)

def panel(include_test=False):
    frame,cols=wf.build_continuous_panel()
    if not include_test:
        frame=frame[frame.split!='test'].copy()
        frame.loc[frame.date==frame.date.max(),'wf_valid']=False
        frame.loc[frame.date==frame.date.max(),'wf_target_log_ret']=float('nan')
    return rd.add_prior_tabular_features(frame,cols)

if __name__=='__main__':
    import torch
    import time
    torch.set_num_threads(6)
    df,_=panel()
    print('Development ends',df.date.max(),flush=True)
    for fold in HIST:
        if (OUT/'tf'/f"{fold['name']}.parquet").exists():
            continue
        wf.QUARTER_FOLDS=[fold]
        # Forward predictions for all stocks; validation/early stopping data precede each fold.
        wf.run_wf_dual_transformer(df,[42,1024],full_output=OUT/'tf')
