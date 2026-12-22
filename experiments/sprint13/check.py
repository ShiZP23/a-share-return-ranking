"""Independent verification and a lower bound on squared error within a fixed linear span."""
import json
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from engine import OUT, N, KEYS, panel, tensorize, get
from evaluation import assemble, lock, select, MSE_GOAL, RANK_GOAL
from scores import daily_scores, eligible


def span_error(matrix,y):
    # Retain only the minimum loss, never the coefficients or an oracle forecast.
    a=matrix.to_numpy(copy=True,dtype=float)
    a-=a.mean(0)
    a/=np.maximum(a.std(0),1e-10)
    b=y-y.mean()
    coef,_,rank,_=np.linalg.lstsq(a,b,rcond=1e-12)
    return {'n_signals':int(a.shape[1]),'rank':int(rank),'lower_bound_mse':float(np.mean((b-a@coef)**2))}


def verify():
    cfg=lock()
    dev=panel()
    full=panel(True)
    test=full.loc[full.split.eq('test')].reset_index(drop=True)
    z=tensorize(full)
    dev_z=tensorize(dev)
    n=len(dev)//N
    for k in ['x','misc','news']:
        np.testing.assert_array_equal(z[k][:len(dev_z[k])].numpy(),dev_z[k].numpy())
    # All normalized inputs seen by the three new networks and tree models.
    for start in range(n,len(full)//N,12):
        last=np.arange(start,min(start+12,len(full)//N))
        index=((last[:,None]+np.arange(-14,1)).ravel()[:,None]*N+np.arange(N)).ravel()
        sub=tensorize(full.iloc[index])
        for original,limited in zip(get(z,last),get(sub,np.arange(14,len(index)//N,15))):
            np.testing.assert_allclose(original.numpy(),limited.numpy(),rtol=0,atol=2e-6)
    print('PASS 185/185 last-15-day input checks, unchanged development features')
    val=pd.read_parquet(OUT/'predictions_val.parquet')
    supplied=pd.read_parquet(OUT/'complete_val.parquet')
    v,groups=assemble(supplied)
    pd.testing.assert_frame_equal(v,val)
    cols=sum(groups.values(),[])
    days=daily_scores(eligible(dev,val),cols)
    _,picked=select(days,groups)
    assert picked==cfg['choice']
    print('PASS selections',picked)
    x=pd.read_parquet(OUT/'complete_test.parquet')
    p=pd.read_parquet(OUT/'predictions_test.parquet')
    pd.testing.assert_frame_equal(assemble(x)[0],p)
    perturbed=x.copy()
    perturbed[['RM','R','M','E3']]=0.
    np.testing.assert_array_equal(assemble(perturbed)[0][groups['fixed']],p[groups['fixed']])
    print('PASS static predictions invariant to rolling inputs')
    assert p[KEYS].equals(test[KEYS]) and not p.duplicated(KEYS).any()
    g=test.groupby('clean_ticker')
    y=np.log(g.close.shift(-1)/test.close)
    valid=test.istrade.eq(1)&g.istrade.shift(-1).eq(1)&np.isfinite(y)
    assert (valid.sum(),test.date[valid].nunique())==(56658,184)
    m=p.loc[valid,cols].copy()
    labels=y.loc[valid].to_numpy()
    compare=pd.read_csv(OUT/'test.csv',index_col='model').loc[cols]
    daily=[]
    for dt,b in m.groupby(test.date[valid]):
        ranks=rankdata(np.column_stack([b.to_numpy(),y.loc[b.index]]),axis=0)
        daily.append(np.corrcoef(ranks.T)[:-1,-1])
    np.testing.assert_allclose(np.mean(daily,0),compare.ic,rtol=0,atol=1e-12)
    np.testing.assert_allclose(((m.to_numpy()-labels[:,None])**2).mean(0),compare.mse,rtol=0,atol=1e-12)
    print('PASS raw-price IC and MSE for',len(cols),'forecasts, 184 days, 56658 observations')
    print('Count achieving both',((compare.ic>=RANK_GOAL)&(compare.mse<=MSE_GOAL)).sum())
    inputs=pd.concat([m,x.loc[valid].drop(columns=KEYS)],axis=1)
    inputs=inputs.loc[:,~inputs.columns.duplicated()]
    report={'goal_mse':MSE_GOAL,'goal_ic':RANK_GOAL,'zero':float(np.mean(labels**2)),
            'fixed':span_error(m[groups['fixed']],labels),'all':span_error(m,labels),
            'with_raw_checkpoints':span_error(inputs,labels)}
    (OUT/'linear_span.json').write_text(json.dumps(report,indent=2))
    print('Retrospective lower bound on MSE, diagnostic only',report)


if __name__=='__main__':
    with threadpool_limits(limits=2,user_api='blas'):
        verify()
