"""Point-in-time relative-price experts with train-only peer portfolios."""
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from setup_data import N, KEYS, DEV, HIST, TEST, OUT, mean, std, ranks, prices, threadpool_limits


def inputs(p):
    def mat(c):
        return p[c].fillna(0).to_numpy(float).reshape(-1,N)
    def ratio(a,b):
        return np.log(np.maximum(a,1e-5)/np.maximum(b,1e-5)).clip(-.22,.22)
    c,o,v,h,l=[mat(k) for k in ['close','open','vwap','high','low']]
    r=np.log1p(mat('close_return').clip(-.21,.25))
    day=ratio(c,o)
    gap=r-day
    late=ratio(c,v)
    early=ratio(v,o)
    spread=ratio(h,l)
    cp=(c-l)/(h-l+1e-7)-.5
    lot=np.log1p(mat('vol'))
    price=np.log(mat('close_nr').clip(.5))
    amount=price+lot
    flow=(lot-mean(lot,15)).clip(-3,3)
    noise=mean(np.abs(r),15)+.006
    market=r.mean(1,keepdims=True)
    beta=(mean(r*market,15)-mean(r,15)*mean(market,15))/(mean(market**2,15)-mean(market,15)**2+.00004)
    # All statistics aggregate raw measurements, not rolling estimates from earlier days.
    risk=np.stack([ranks(a) for a in [price,mean(amount,15),noise,beta,mean(r,15),mean(spread,15)]],2)
    base=[r,day,gap,late,early,cp,spread,flow,ratio(h,c),ratio(c,l),price,amount]
    for a in [r,day,gap,late,early,cp,spread]:
        base.extend([mean(a,k) for k in (3,6,15)])
        base.extend([mean(a,3)-mean(a,15),a-mean(a,15),mean(abs(a),15)])
        if a is not cp:
            base.extend([a/noise, mean(a,5)/noise, mean(a,15)/noise])
    for a in [r,gap,late,day]:
        base.extend([mean(a*lot,15)-mean(a,15)*mean(lot,15),a*flow,
                     mean(a*a,15)**.5,mean(np.maximum(a,0)**2,15)**.5,
                     mean(np.minimum(a,0)**2,15)**.5,mean(np.sign(a),15)])
    base.extend([mean(gap*day,15),mean(late*early,15),mean(r*market,15),
                 beta,mean(abs(early)-abs(late),15),np.abs(r)/(spread+.002),
                 mean(np.sign(day)*np.sign(gap),15),mean(cp*spread,15),
                 mean(lot**2,15)-mean(lot,15)**2,noise])
    news=[]
    for name in ['news_cnt','news_wsent_mean','news_rel_max','news_pol_mean','news_intraday_wsent']:
        a=mat(name)
        if name=='news_cnt':
            a=np.log1p(a)
        news.extend([a,mean(a,3),mean(a,15),a-mean(a,15),a*std(r),a*std(late)])
    features=np.stack([.6*ranks(a)+.4*std(a) for a in base+news],axis=2).astype('f')
    return r,features,risk,len(base)


def graph(historical):
    # Shrink the raw correlation graph to the 12 strongest off-diagonal edges.
    ret=historical-historical.mean(1,keepdims=True)
    corr=np.corrcoef(ret.T)
    np.fill_diagonal(corr,-np.inf)
    keep=np.argpartition(-corr,12,axis=1)[:,:12]
    w=np.zeros_like(corr)
    row=np.arange(N)[:,None]
    w[row,keep]=np.maximum(.02,corr[row,keep])**2
    return w/w.sum(1,keepdims=True)


def train(p,data,fold):
    dates=pd.DatetimeIndex(p.date.unique())
    t=dates.strftime('%Y-%m-%d')
    query=np.flatnonzero((t>=fold['test_start']) & (t<=fold['test_end']))
    fit=np.arange(14,query[0]-1)
    assert fit[-1]+2==query[0]
    days=np.r_[fit,query]
    k=len(fit)
    r,features,risk,nprice=data
    w=graph(r[fit])
    f=features[days]
    # Peer differences including same-day news surprises. W uses no query prices.
    diff=f-(w.astype('f')@f)
    g=risk[days]
    g=np.concatenate([np.ones((*g.shape[:2],1)),g],axis=2)
    inv=np.linalg.pinv(g)
    def clean(a):
        return a-(g[:len(a)]@(inv[:len(a)]@a[...,None]))[...,0]
    y=p.target_log_ret.to_numpy().reshape(-1,N)[fit]
    valid=p.is_valid_target.to_numpy().reshape(-1,N)[fit] & (np.abs(y)<.23)
    truth=ranks(np.where(valid,y,0.))
    neutral=clean(truth)
    relative=truth-truth@w.T
    label=np.stack([truth,neutral,relative],axis=2)
    label-=label.mean(axis=1,keepdims=True)
    frame=p.iloc[(query[:,None]*N+np.arange(N)).ravel()][KEYS].reset_index(drop=True)
    def predict(a,b,target,alpha):
        x=a[:k][valid]
        model=Ridge(alpha=alpha*len(x),fit_intercept=False).fit(x,target[valid])
        return model.predict(b[k:].reshape(-1,b.shape[2])).reshape(len(query),N,-1)
    rel=predict(diff,diff,label,.13)
    for i,key in enumerate(['peer_raw','peer_neutral','peer_diff']):
        z=rel[:,:,i]
        if i==1:
            z=z-(g[k:]@(inv[k:]@z[...,None]))[...,0]
        frame[key]=std(z).ravel()
    frame['news']=std(predict(diff[:,:,nprice:],diff[:,:,nprice:],label[:,:,2],.3)[:,:,0]).ravel()
    # Combine historical individual and peer features to learn relative lag/reversal effects.
    both=np.concatenate([f[:,:,:nprice],diff],axis=2)
    a=predict(both,both,label,.2)
    frame['mixed']=std(a[:,:,0]).ravel()
    frame['specific']=std(a[:,:,1]).ravel()
    frame['shock']=std((r[query]-r[query]@w.T)).ravel()
    frame['preturn']=std((mean(r,5)[query]-mean(r,5)[query]@w.T)).ravel()
    assert np.isfinite(frame.iloc[:,2:]).all().all()
    print(fold['name'],dates[fit[-1]].date(),dates[query[0]].date(),valid.sum(),len(frame),flush=True)
    return frame


def build(final=False):
    if final:
        from blend import check_lock
        check_lock()
    p=prices(final)
    assert p.groupby('date').size().eq(N).all()
    with threadpool_limits(limits=2,user_api='blas'):
        data=inputs(p)
        for fold in (TEST if final else HIST):
            train(p,data,fold).to_parquet(OUT/(fold['name']+'.parquet'),index=False)


if __name__=='__main__':
    build('--test' in sys.argv)
