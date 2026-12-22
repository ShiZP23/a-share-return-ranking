"""Independent score checks and changes to future labels/prices."""
from scipy.stats import spearmanr
import numpy as np
import pandas as pd

import signals as s
from model import load,predict,frozen,old,select,MODELS,TEST,HIST,KEYS,OUT,N


def main():
    chosen=frozen()
    x=load(True)
    dev,meta=predict(x,HIST[2:])
    pd.testing.assert_frame_equal(dev,pd.read_parquet(OUT/'dev_predictions.parquet'),check_exact=True)
    dv=dev.merge(x.loc[x.valid,KEYS+['y']],on=KEYS,validate='1:1')
    tab=select(old.daily_scores(dv,MODELS))
    pd.testing.assert_frame_equal(tab,pd.DataFrame.from_dict(chosen['validation'],orient='index').rename_axis('model'))
    print('PASS frozen validation scores and development predictions',chosen['winner'])
    pred=pd.read_parquet(OUT/'test_predictions.parquet')
    assert len(pred)==56980 and pred.groupby('date').size().eq(N).all()
    assert pred[KEYS].equals(x.loc[x.fold.isin([f['name'] for f in TEST]),KEYS].reset_index(drop=True))
    archived=pd.read_parquet(old.OUT/'test_predictions.parquet')
    for k in ['E3','E5','wf_event']:
        np.testing.assert_array_equal(pred[k],archived[k])
    np.testing.assert_allclose(pred.D,archived.head_gap+pred.adjusted_day,rtol=0,atol=1e-15)
    np.testing.assert_allclose(pred.DRM,pred.D+pred.R+pred.M-2*pred.E3,atol=1e-15)
    p=s.load_prices().sort_values(KEYS).reset_index(drop=True)
    assert p.groupby('date').size().eq(N).all()
    test=p[p.split.eq('test')].reset_index(drop=True)
    assert test[KEYS].equals(pred[KEYS])
    g=test.groupby('clean_ticker')
    y=np.log(g.close.shift(-1)/test.close)
    good=(test.istrade.eq(1)&g.istrade.shift(-1).eq(1)&np.isfinite(y))
    valid=pred[good].copy()
    valid['actual']=y[good]
    assert len(valid)==56658 and valid.date.nunique()==184
    for k,row in pd.read_csv(OUT/'test.csv',index_col='model').iterrows():
        ic=np.mean([spearmanr(day[k],day.actual).statistic for _,day in valid.groupby('date')])
        mse=np.mean((valid[k]-valid.actual)**2)
        np.testing.assert_allclose([ic,mse],row[['ic','mse']],atol=1e-12,rtol=0)
    print('PASS independent Spearman and MSE, 184 days, 56658 rows; archived E3, E5 and original unchanged')
    for f in TEST:
        start=x.loc[x.fold.eq(f['name']),'date'].min()
        cut=x.loc[x.date<start,'date'].max()
        changed=x.copy()
        future=changed.date>=cut
        changed.loc[future,['y','day','gap']]=.15
        changed.loc[future,'valid']=~changed.loc[future,'valid']
        result,_=predict(changed,[f])
        ref=pred.loc[pred.fold.eq(f['name']),result.columns].reset_index(drop=True)
        pd.testing.assert_frame_equal(result,ref,check_exact=True)
        print('PASS label and eligibility change including embargo day',f['name'])
    # Refit all new learners on the first test fold with corrupted future targets.
    lab,mask=s.labels(p)
    mask=mask.copy()
    dates=p.date.unique()
    i=np.flatnonzero(dates==pred.date.min())[0]
    lab[i-1:]=.19
    mask[i-1:]=False
    prepared=s.engineering(p)
    with s.threadpool_limits(limits=2,user_api='blas'):
        new=s.fit_fold(p,prepared,lab,mask,TEST[0])
    pd.testing.assert_frame_equal(new,pd.read_parquet(OUT/(TEST[0]['name']+'.parquet')),check_exact=True)
    print('PASS first test fold new learner retraining after replacing targets')
    # Concatenate disjoint 15-day windows and recompute every test-day feature
    # on its own window. The final row of each window must equal the full panel.
    for start in range(i,len(dates),16):
        ends=np.arange(start,min(start+16,len(dates)))
        ids=(ends[:,None]+np.arange(-14,1)).ravel()
        short_p=p.iloc[(ids[:,None]*N+np.arange(N)).ravel()]
        chunk=s.engineering(short_p)
        for b,short in zip(prepared,chunk):
            if isinstance(b,dict):
                pairs=[(b[k],short[k]) for k in b]
            elif isinstance(b,tuple):
                pairs=list(zip(b,short))
            else:
                pairs=[(b,short)]
            for series,window in pairs:
                np.testing.assert_allclose(series[ends],window[14::15],atol=1e-10,rtol=0)
    print('PASS last 15 days reproduce new features for all', len(dates)-i, 'test dates')


if __name__=='__main__':
    main()
