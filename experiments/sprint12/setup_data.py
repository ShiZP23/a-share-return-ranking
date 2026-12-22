"""Read completed out-of-sample folds from prior work. Never recompute the benchmark."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import rankdata
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'sprint11'))
import model as prev
from signals import N, KEYS, HIST, TEST, old, mean, std, ranks, load_prices, threadpool_limits
from src.data import build_daily_news_table

OUT=prev.OUT.parent/'sprint12'
OUT.mkdir(exist_ok=True)
HOLD='H202501'
DEV=HIST[2:]


def read(final=False):
    x=prev.load(final)
    tables=[pd.read_parquet(prev.OUT/(part+'_predictions.parquet')) for part in (['dev','test'] if final else ['dev'])]
    y=pd.concat(tables,ignore_index=True)
    x=x.merge(y[KEYS+['RM','R','M','regime_change']],on=KEYS,how='left',validate='1:1')
    assert x.loc[~x.fold.isin([f['name'] for f in HIST[:2]]),'RM'].notna().all()
    return x


def prices(final):
    p=load_prices(['train','val','test'] if final else ['train','val'])
    news=build_daily_news_table(p)
    news=news.loc[news.date<=p.date.max(),KEYS+['news_cnt','news_wsent_mean','news_rel_max','news_pol_mean','news_intraday_wsent']]
    return p.merge(news,on=KEYS,how='left',validate='1:1').sort_values(KEYS).reset_index(drop=True)


def zscore(a):
    return std(np.asarray(a).reshape(-1,N)).astype(float)


def panel(final=False):
    x=read(final)
    parts=[pd.read_parquet(OUT/(f['name']+'.parquet')) for f in HIST+(TEST if final else [])]
    extra=pd.concat(parts,ignore_index=True)
    assert extra[KEYS].equals(x[KEYS])
    return x.merge(extra,on=KEYS,validate='1:1')
