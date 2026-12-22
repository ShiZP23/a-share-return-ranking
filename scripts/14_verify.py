"""Independent check from raw prices and complete score panels. No training or selection."""
from pathlib import Path
import json
import pandas as pd
import numpy as np

PROJECT=Path(__file__).resolve().parents[1]
DEST=PROJECT/'outputs'/'revised'
KEYS=['date','clean_ticker']

def verify():
    raw=pd.read_csv(PROJECT.parent/'splits'/'test'/'prices.csv',dtype={'clean_ticker':str})
    raw=raw.sort_values(['clean_ticker','date'])
    raw['date']=pd.to_datetime(raw.date).dt.tz_localize('Asia/Shanghai')
    by=raw.groupby('clean_ticker')
    raw['y']=np.log(by.close.shift(-1)/raw.close)
    raw['next']=by.istrade.shift(-1)
    pred=pd.read_parquet(DEST/'predictions_full.parquet')
    joint=raw.merge(pred,on=KEYS,how='outer',validate='1:1',indicator=True)
    assert (joint._merge=='both').all()
    assert (joint.groupby('date').size()==308).all()
    assert len(joint)==185*308
    assert np.isfinite(pred.drop(columns=KEYS)).all().all()
    suspended=joint[(joint.istrade==1)&(joint.next==0)]
    assert len(suspended)==7 and (suspended[['wf_event','static_event','dual_tf']]!=0).all().all()
    scored=joint[(joint.istrade==1)&(joint.next==1)&np.isfinite(joint.y)]
    saved=pd.read_parquet(DEST/'test_scored.parquet')
    assert len(scored)==len(saved)==56658 and scored.date.nunique()==184
    order=scored.set_index(KEYS).sort_index()
    ref=saved.set_index(KEYS).sort_index()
    assert order.index.equals(ref.index)
    np.testing.assert_allclose(order.y,ref.target_log_ret)
    report=json.loads((DEST/'summary.json').read_text())
    for name,metrics in {**report['test'],**report['sensitivity']}.items():
        np.testing.assert_array_equal(order[name],ref[name])
        mse=((order.y-order[name])**2).mean()
        r=scored.groupby('date')[[name,'y']].rank()
        ic=r[name].groupby(scored.date).corr(r.y).mean() if name!='zero' else 0.
        np.testing.assert_allclose([mse,ic],[metrics['mse'],metrics['mean_rank_ic']],rtol=0,atol=1e-12)
    gain=(order.static_base-order.y)**2-(order.static_event-order.y)**2
    lim=np.where(order.index.get_level_values(1).str.startswith(('300','301','688')),.195,.095)
    up=(order.close_return>=lim)&(order.high-order.close<.005*order.close)
    down=(order.close_return<=-lim)&(order.close-order.low<.005*order.close)
    assert (up.sum(),down.sum())==(331,37)
    ratio=gain[up|down].sum()/gain.sum()
    np.testing.assert_allclose(ratio,sum(report['events'][i]['gain_share'] for i in (0,2)))
    print(f'Passed: {len(pred)} predictions, {len(scored)} scored, 7 suspensions, 18 score columns, tail share {ratio:.4%}.')
if __name__=='__main__':
    verify()
