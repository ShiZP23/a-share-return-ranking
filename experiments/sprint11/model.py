"""Prequential combination. Run without --test first to select on 2024 and early 2025."""
import hashlib
import json
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from signals import old, OUT, HIST, TEST, N, KEYS, HERE, std, ranks, threadpool_limits

LOCK = OUT/'freeze.json'
FRESH = ['D','R','M','DR','DM','RM','DRM']
MODELS = ['E3','E5'] + FRESH
AUX = ['adjusted_day','old_day','orig_intr','split','mild','split_state','linear_day','tree_day','neutral_day','day_blend','gap_blend','fixed','low_risk']
STYLES = ['s_beta','s_volatility','s_amount','s_price','s_trend']


def code():
    return {f.name:hashlib.sha256(f.read_bytes()).hexdigest()
            for f in [HERE/'signals.py',HERE/'model.py',HERE.parent/'sprint10'/'study.py']}


def frozen():
    saved=json.loads(LOCK.read_text())
    if saved['code'] != code():
        raise ValueError('Model definition differs from the frozen historical study')
    return saved


def load(final):
    x=old.read_panel(final)
    signals=pd.concat([pd.read_parquet(OUT/(f['name']+'.parquet'))
                       for f in HIST+(TEST if final else [])],ignore_index=True)
    assert signals[KEYS].equals(x[KEYS])
    x=x.merge(signals,on=KEYS,validate='1:1')
    yhat=pd.concat([pd.read_parquet(old.OUT/(part+'_predictions.parquet'))
                     for part in (['dev','test'] if final else ['dev'])],ignore_index=True)
    x=x.merge(yhat[KEYS+['E3','E5','head_gap','head_day']],on=KEYS,how='left',validate='1:1')
    assert not x.duplicated(KEYS).any()
    return x


def cs(v,fn=std):
    return fn(np.asarray(v).reshape(-1,N)).ravel()


def decompose(x):
    # Orthogonal projections on styles and on incremental peer-group exposure.
    a=x[STYLES].to_numpy().reshape(-1,N,len(STYLES))
    b=x.base.to_numpy().reshape(-1,N,1)
    p=np.concatenate([np.ones_like(b),a],axis=2)
    g=np.concatenate([np.eye(24)[x.group.to_numpy().reshape(-1,N)],a],axis=2)
    style=(p@(np.linalg.pinv(p)@b)).ravel()
    group=(g@(np.linalg.pinv(g)@b)).ravel()-style
    return style,group


def blocks(x):
    # Component weights and feature normalization are cross-sectional on each date.
    b=pd.DataFrame(index=x.index)
    b['base']=x.base
    b['g']=cs(.45*x.gap_lin+.55*x.gap_tree)
    b['d']=cs(.35*x.day_lin+.65*x.day_tree)
    b['c']=cs(.35*x.close_lin+.65*x.close_tree)
    b['n']=cs(.5*x.neutral_lin+.5*x.neutral)
    b['nd']=x.neutral_day
    b['ge']=x.gap_event
    b['de']=x.day_event
    b['style'], b['peer']=decompose(x)
    b['shallow']=b.base-.4*b['style']-.25*b.peer
    return b


def adjust(states, hist, query, valid, truth):
    # Daily coefficients of risk and reversal signals. Learn *deviations* from
    # unconditional usefulness, shrinking noisy state effects toward zero.
    t=len(hist)//N
    zsc=StandardScaler().fit(states[:t])
    state=zsc.transform(states).clip(-2.5,2.5)
    def factors(b):
        return np.stack([cs(b.base),cs(b.d-b.g),cs(b['style']),cs(b.peer),
                         cs(b.n),cs(b.nd)],axis=1).reshape(-1,N,6)
    h=factors(hist)
    q=factors(query)
    y=ranks(np.where(valid,truth,0.).reshape(-1,N))
    # Use realized daily cross-sectional covariances without weighting high-volatility days more.
    m=valid.reshape(-1,N)
    loadings=(h*(y*m)[...,None]).sum(1)/m.sum(1)[:,None].clip(1)
    keep=m.sum(1)>N/2
    reg=Ridge(alpha=4*keep.sum()).fit(state[:t][keep],loadings[keep])
    delta=reg.predict(state[t:])-reg.intercept_
    delta=np.tanh(delta/.04)*.18
    return (q@delta[...,None]).ravel(),delta


def forecast(train,q):
    assert set(old.LABELS).isdisjoint(q)
    assert train.date.max()<q.date.min()
    assert train.groupby('date').size().eq(N).all()
    mask=(train.valid & train.y.abs().le(.23) & train.gap.abs().le(.23) & train.day.abs().le(.23)).to_numpy()
    h,b=blocks(train),blocks(q)
    result=q[KEYS+['fold','bucket','E3','E5']].copy()
    history={'rows':int(mask.sum()),'through':str(train.date.max().date()),'start':str(q.date.min().date())}
    def fit(label,cols,target,penalty=.15):
        a=h.loc[mask,cols].to_numpy()
        scale=a.std(0).clip(1e-9)
        model=Ridge(alpha=len(a)*penalty, fit_intercept=False).fit(a/scale,train.loc[mask,target])
        weights=model.coef_/scale
        history[label]=dict(zip(cols,weights.tolist()))
        return b[cols].to_numpy()@weights
    # Dedicated intraday and gap regressions use identical historical eligibility.
    result['linear_day']=q.day_lin
    result['tree_day']=q.day_tree
    result['neutral_day']=q.neutral_day
    result['day_blend']=fit('day',['base','d','c','de'],'day')
    result['gap_blend']=fit('gap',['base','g','c','ge'],'gap')
    split=result.day_blend+result.gap_blend
    result['split']=.5*(split+q.E3)
    result['fixed']=fit('close',['base','c','ge','de'],'y')
    # Retain event inputs alongside partially neutralized scores.
    style=fit('risk',['shallow','n','nd','ge','de'],'y')
    result['low_risk']=style
    states=[k for k in q if k.startswith('m_')]
    matrix=np.vstack([a[states].to_numpy()[::N] for a in [train,q]])
    gate,coefs=adjust(matrix,h,b,mask,train.y.to_numpy())
    result['regime_change']=gate
    history['state_rms']=np.sqrt((coefs**2).mean(0)).tolist()
    level=max(.00035, min(.001, history['close']['base']+history['close']['c']))
    # Factorial contrasts relative to E3; a combination activates both corrections.
    # Hold E3 gap forecast fixed and contrast the tree with two linear experts.
    d=.00015*(cs(q.day_tree)-.5*cs(q.day_lin)-.5*cs(q.intr))
    result['adjusted_day']=q.head_day+d
    result['old_day']=q.head_day
    result['orig_intr']=q.intr
    r=.35*(style-q.E3)
    m=2.5*level*gate
    result['mild']=q.E3+level*gate
    result['split_state']=result.split+level*gate
    for k in FRESH:
        result[k]=q.E3+('D' in k)*d+('R' in k)*r+('M' in k)*m
    assert np.isfinite(result.select_dtypes('number')).all().all()
    return result,history


def predict(x,folds):
    rows=[]
    meta={}
    with threadpool_limits(limits=2, user_api='blas'):
        for f in folds:
            name=f['name']
            q=x.loc[x.fold.eq(name)].drop(columns=old.LABELS)
            boundary=x.loc[x.date<q.date.min(),'date'].max()
            hist=x[x.date<boundary]
            out,meta[name]=forecast(hist,q)
            rows.append(out)
    return pd.concat(rows,ignore_index=True),meta


def select(d):
    s=pd.concat([old.summary(g,MODELS).add_suffix('_'+name) for name,g in
                [('2024',d[d.index.year==2024]),('val',d[d.index.year==2025])]],axis=1)
    s['score']=0.
    for period in ['2024','val']:
        mse=s['mse_'+period]
        s['score']+=.5*(s['ic_'+period]+.003*1e6*(mse['E3']-mse))
    return s


def run(final):
    if final:
        choice=frozen()
    x=load(final)
    pred,meta=predict(x,TEST if final else HIST[2:])
    cols=MODELS.copy()
    if final:
        archived=pd.read_parquet(old.OUT/'test_predictions.parquet')
        assert pred[KEYS].equals(archived[KEYS])
        pred['wf_event']=archived.wf_event
        cols=['wf_event']+cols
    scored=pred.merge(x[KEYS+old.LABELS],on=KEYS,validate='1:1')
    scored=scored.loc[scored.valid]
    d=old.daily_scores(scored,cols+['fixed','low_risk'])
    if final:
        print('Frozen',choice['winner'])
        tab=old.summary(d,cols)
        assert (len(pred),len(scored),len(d))==(56980,56658,184)
        tab.to_csv(OUT/'test.csv')
        print(tab.to_string(float_format='%.10f'))
    else:
        tab=select(d)
        print(tab.to_string(float_format='%.8f'))
        winner=tab.loc[['E3']+FRESH,'score'].idxmax()
        record={'code':code(),'winner':winner,'best_new':tab.loc[FRESH,'score'].idxmax(),
                'rule':'2024 and Jan-Apr 2025 equal, IC + 0.003 per 1e-6 MSE saved vs E3. E5 reference only.',
                'validation':tab.to_dict('index')}
        if '--dev' not in sys.argv:
            if LOCK.exists():
                assert frozen()==record
            else:
                LOCK.write_text(json.dumps(record,indent=2))
            print('Frozen',winner)
        tab.to_csv(OUT/'selection.csv')
    part='test' if final else 'dev'
    d.to_csv(OUT/(part+'_daily.csv'))
    pred.to_parquet(OUT/(part+'_predictions.parquet'),index=False)
    (OUT/(part+'_fits.json')).write_text(json.dumps(meta,indent=2))
    pd.concat({k:old.summary(v,cols) for k,v in d.groupby('fold')},names=['fold']).to_csv(OUT/(part+'_folds.csv'))
    ic=pd.concat({t:old.day_ic(scored,cols+AUX,t).mean() for t in ['y','gap','day']},axis=1)
    ic.to_csv(OUT/(part+'_heads.csv'))
    print(ic.round(6))


if __name__=='__main__':
    run('--test' in sys.argv)
