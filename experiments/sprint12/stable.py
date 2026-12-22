"""Secondary exploratory study: learn incremental rank directions under a monthly variance penalty."""
from setup_data import OUT, N, KEYS, DEV, TEST, old, panel, std, ranks, threadpool_limits
from blend import scored,table,check_lock
import numpy as np
import pandas as pd
from pathlib import Path
import sys
import hashlib
import json

SAVE=OUT/'stable'
SAVE.mkdir(exist_ok=True)
METHODS=['RM','equal','regular','defensive','balanced','residual','state','ensemble']
LOCK=SAVE/'rule.json'


def features(x):
    def a(k):
        return x[k].to_numpy().reshape(-1,N)
    y=a('RM')
    # Earliest two folds lack RM. Provide a fixed, label-free proxy for its exposures.
    proxy=.00055*(.8*a('base')+.20*a('neutral'))+a('gap_event')+.7*a('day_event')
    anchor=ranks(np.where(np.isfinite(y),y,proxy))
    peer=a('peer_diff')
    cols={'ov':a('ov'),'intra':a('intr'),'tf':a('tf'),'gap':a('gap_lin')+a('gap_tree'),
          'day':a('day_lin')+a('day_tree'),'neutral':a('neutral_lin')+a('neutral'),
          'net_day':a('neutral_day'),'peer':peer,'news':a('news'),
          'closing':a('mixed'),'lead_lag':-a('preturn'),'shock':-a('shock'),
          'volume':a('s_amount'),'price':-a('s_price'),'beta':-a('s_beta'),'trend':a('s_trend'),
          'vol':-a('s_volatility'),'gap_event':a('gap_event'),'day_event':a('day_event')}
    # Remove the component parallel to RM to express a weight as a change in ranking.
    names=list(cols)
    z=np.stack([ranks(v) for v in cols.values()],axis=2)
    z=z-z.mean(axis=1,keepdims=True)
    z-=anchor[...,None]*(z*anchor[...,None]).mean(1,keepdims=True)
    return z,anchor,names


def fit(history,query):
    assert set(old.LABELS).isdisjoint(query)
    assert history.date.max()<query.date.min()
    h,anchor,names=features(history)
    q,_,_=features(query)
    good=history.valid.to_numpy().reshape(-1,N)
    y=ranks(np.where(good,history.y.to_numpy().reshape(-1,N),0))
    keep=good.sum(1)>.9*N
    pay=((h*(y*good)[...,None]).sum(1)/good.sum(1).clip(1)[:,None])[keep]
    ic=((anchor*y*good).sum(1)/good.sum(1).clip(1))[keep]
    h=h[keep]
    # Monthly observations have equal influence even in short holiday months.
    months=history.date.iloc[::N].dt.strftime('%Y-%m').to_numpy()[keep]
    by_month=pd.DataFrame(np.c_[ic,pay]).groupby(months).mean().to_numpy()
    by_month=by_month[pd.Series(months).value_counts().sort_index().to_numpy()>=10]
    mu=by_month[:,1:].mean(0)
    cov=np.cov(by_month,rowvar=False,ddof=1)
    risk=(h.transpose(0,2,1)@h).mean(0)/N
    # With standardized ranks, adding orthogonal noise attenuates the anchor IC.
    # A second quadratic term penalizes the variance of monthly IC.
    def allocate(penalty,include=None):
        mat=max(.04,ic.mean())*risk+penalty*cov[1:,1:]+np.eye(len(names))*.07
        rhs=mu-penalty*cov[1:,0]
        ind=np.arange(len(names)) if include is None else np.array([names.index(k) for k in include])
        w=np.zeros(len(names))
        w[ind]=np.linalg.solve(mat[np.ix_(ind,ind)],rhs[ind])
        return w/max(1,np.sqrt(w@risk@w)/.35)
    fitted={'regular':allocate(0),'balanced':allocate(4),'defensive':allocate(12),
            'residual':allocate(6,['net_day','peer','news','lead_lag','shock','neutral','gap','ov'])}
    w=np.zeros(len(names))
    w[[names.index(k) for k in ['gap','ov','neutral','net_day','lead_lag']]]=.07
    fitted['equal']=w
    dt=history.date.iloc[::N].to_numpy()[keep]
    markets=[c for c in history if c.startswith('m_')]
    raw=history[markets].to_numpy()[::N][keep]
    center=raw.mean(0)
    scale=raw.std(0).clip(1e-8)
    a=((raw-center)/scale).clip(-2.5,2.5)
    b=((query[markets].to_numpy()[::N]-center)/scale).clip(-2.5,2.5)
    effects=np.linalg.solve(a.T@a+len(dt)*10*np.eye(a.shape[1]),a.T@(pay-pay.mean(0)))
    conditional=np.tanh((b@effects)/.06)*.28
    cond=conditional@np.linalg.inv(risk+.5*np.eye(len(names)))
    result=query[KEYS+['fold','RM']].copy()
    # Limit the per-stock change instead of remapping all magnitudes.
    for label,w in fitted.items():
        result[label]=result.RM+.00065*(q@w).ravel().clip(-1,1)
    timing=(q@cond[...,None]).ravel().clip(-.6,.6)
    result['state']=result.balanced+.00065*timing
    result['ensemble']=(result.regular+result.residual+result.state+result.defensive)/4
    assert np.isfinite(result[METHODS]).all().all()
    return result,{k:dict(zip(names,v.tolist())) for k,v in fitted.items()}


def predict(x,folds):
    results=[]
    logs={}
    for f in folds:
        q=x[x.fold.eq(f['name'])].drop(columns=old.LABELS)
        history=x.loc[x.date<x.date[x.date<q.date.min()].max()]
        pred,logs[f['name']]=fit(history,q)
        results.append(pred)
    return pd.concat(results,ignore_index=True),logs


def run(final=False):
    check_lock()
    code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if final:
        rule=json.loads(LOCK.read_text())
        assert code==rule['code']
    x=panel(final)
    with threadpool_limits(limits=2,user_api='blas'):
        p,weights=predict(x,TEST if final else DEV)
    q=scored(p,x)
    d=old.daily_scores(q,METHODS)
    b,ms=table(d,METHODS)
    if not final:
        # The second approach also requires improvement after removing the best month.
        b['score']=.60*b.ic+.25*b.without_best+.15*b.bottom_quarter-.08*b.monthly_sd
        allowed=(b.without_best>=b.loc['RM','without_best'])&(b.monthly_sd<=b.loc['RM','monthly_sd'])
        best=b.loc[allowed,'score'].idxmax()
        rule=dict(code=code,leader=best,top_new=b.drop(index='RM').score.idxmax(),history=b.to_dict('index'))
        if LOCK.exists():
            assert rule==json.loads(LOCK.read_text())
        else:
            LOCK.write_text(json.dumps(rule,indent=2))
    part='test' if final else 'dev'
    print('Leader',rule['leader'],'Best new score on historical data',rule['top_new'])
    print(b.to_string(float_format='%.8f'))
    b.to_csv(SAVE/f'{part}.csv')
    ms.to_csv(SAVE/f'{part}_months.csv')
    d.to_csv(SAVE/f'{part}_daily.csv')
    p.to_parquet(SAVE/f'{part}_predictions.parquet',index=False)
    (SAVE/f'{part}_fits.json').write_text(json.dumps(weights,indent=2))


if __name__=='__main__':
    run('--test' in sys.argv)
