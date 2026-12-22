"""Rebuild scores independently and check window boundaries and selection sensitivity."""
import pandas as pd
import numpy as np
from scipy.stats import rankdata
from inputs17 import (ROOT,OUT,KEY,N,FIELDS,RULE,panel,get_base,prepare,threadpool_limits,select)
from experiment import locked,choices,run_networks,context,predictions,calibrate,maps

def sensitivity(track,rec,p,raw):
    d=pd.read_parquet(OUT/f'{track}_history_daily.parquet')
    ic=d.filter(regex='^ic_').rename(columns=lambda k:k[3:])
    err=d.filter(regex='^mse_').rename(columns=lambda k:k[4:])
    key,t,m=select(track,ic,err,d.n.to_numpy())
    assert choices(t,key)==rec['choices'][track]
    q,b=get_base(p,track,False)
    ctx=context(p[FIELDS],q,b,track,{k:x[-len(q):] for k,x in raw.items()})
    x=dict(predictions(ctx,{key}))[key]
    style,_=calibrate(p,q,x)
    assert list(style)==rec['style'][track]
    month=d.index.strftime('%Y-%m')
    def choose(keep):
        sub=m.loc[sorted(set(month[keep]))]
        mse=np.average(err[keep],axis=0,weights=d.n[keep])
        gain=(mse[0]-mse)*1.e6
        ok=(gain>=0)&(sub.gt(sub.ref,axis=0).sum()>len(sub)/2)
        for y in np.unique(d.index.year[keep]):
            yearly=ic[keep&(d.index.year==y)].mean()
            ok&=yearly>yearly.ref
        ok.at['ref']=True
        score=ic[keep].mean()-.15*sub.std()+.003*gain
        return score[ok].idxmax()
    assert choose(np.ones(len(ic),bool))==key
    cuts=[]
    for date in m.index:
        alt=choose(month!=date)
        cuts.append(dict(track=track,cut=date,choice=alt,same=alt==key,
                         held= m.at[date,alt],prior=m.at[date,'prior'],ref=m.at[date,'ref']))
    folds=[]
    if track=='rolling':
        for start in (4,8,12):
            alt=choose(month<m.index[start])
            test=ic[month.isin(m.index[start:start+4])]
            folds.append(dict(start=m.index[start],end=m.index[start+3],model=alt,
                              selected=test[alt].mean(),prior=test.prior.mean(),ref=test.ref.mean()))
    print(track,'verified selection and calibration, same after excluding one month',
          sum(v['same'] for v in cuts),'of',len(cuts),flush=True)
    return cuts,folds

def audit():
    rec=locked()
    p=panel(True)
    p0=p[p.split!='test']
    a=prepare(p[FIELDS])
    indices=np.flatnonzero(p.date.iloc[::N].dt.year.ge(2024))
    for i in indices:
        window=prepare(p.iloc[(i-14)*N:(i+1)*N][FIELDS])
        for k,v in window.items():
            np.testing.assert_allclose(v[0].numpy(),a[k][i-14].numpy(),rtol=0,atol=1e-6,err_msg=f'{i} {k}')
    print(len(indices),'isolated 15-session windows matched',list(a),flush=True)
    qr,_=get_base(p0,'rolling',False)
    hist=run_networks(prepare(p0[FIELDS]),qr)
    cuts=[];folds=[]
    raw=pd.read_csv(ROOT.parent/'splits/test/prices.csv',dtype={'clean_ticker':str}).sort_values(KEY).reset_index(drop=True)
    raw.date=pd.to_datetime(raw.date).dt.as_unit('ns').dt.tz_localize('Asia/Shanghai')
    c=raw.close.to_numpy().reshape(-1,N)
    trade=raw.istrade.to_numpy().reshape(-1,N)==1
    valid=trade[:-1]&trade[1:]
    truth=np.log(c[1:]/c[:-1])
    assert valid.sum()==56658 and len(truth)==184
    for track in RULE['anchors']:
        c,f=sensitivity(track,rec,p0,hist)
        cuts.extend(c);folds.extend(f)
        x=pd.read_parquet(OUT/f'{track}_all.parquet')
        assert x[KEY].equals(raw[KEY])
        prior=pd.read_parquet(OUT.parent/f'sprint16/filter_{track}_prediction.parquet')
        final=pd.read_parquet(OUT/f'{track}_prediction.parquet')
        assert prior[KEY].equals(x[KEY]) and final[KEY].equals(x[KEY])
        np.testing.assert_allclose(prior.prediction,x.prior,rtol=0,atol=1e-12)
        np.testing.assert_array_equal(final.prediction,x.selected)
        np.testing.assert_allclose(.5*(x.uncal+maps(x.uncal,rec['style'][track])),x.selected,rtol=0,atol=1e-15)
        cols=list(x.columns[2:])
        vals=x[cols].to_numpy().reshape(185,N,-1)
        assert np.isfinite(vals).all()
        ic=[]
        for forecasts,target,mask in zip(vals[:-1],truth,valid):
            u=rankdata(np.column_stack([forecasts[mask],target[mask]]),axis=0)
            ic.append(np.corrcoef(u.T)[-1,:-1])
        ic=pd.DataFrame(ic,columns=cols,index=raw.date.iloc[::N].iloc[:-1])
        mse=((vals[:-1][valid]-truth[valid,None])**2).mean(0)
        t=pd.read_csv(OUT/f'{track}_test.csv',index_col=0)
        np.testing.assert_allclose(t.loc[cols,'ic'],ic.mean(),atol=1.e-12,rtol=0)
        np.testing.assert_allclose(t.loc[cols,'mse'],mse,atol=1.e-14,rtol=0)
        monthly=ic.groupby(ic.index.strftime('%Y-%m')).mean()
        np.testing.assert_allclose(t.loc[cols,'sd_month'],monthly.std(),atol=1e-12,rtol=0)
        for j in range(3):
            months=monthly.index[3*j:3*j+3]
            sub=ic[ic.index.strftime('%Y-%m').isin(months)]
            np.testing.assert_allclose(t.loc[cols,'block_'+str(j+1)],sub.mean(),rtol=0,atol=1e-12)
        for k in cols:
            keep=ic.index.strftime('%Y-%m')!=monthly[k].idxmax()
            np.testing.assert_allclose(t.loc[k,'ex_best'],ic[k][keep].mean(),atol=1e-12,rtol=0)
        d=pd.read_csv(OUT/f'{track}_daily.csv')
        np.testing.assert_allclose(d['ic_selected'],ic.selected,atol=1e-12,rtol=0)
        assert np.array_equal(d.n,valid.sum(axis=1))
        print(track,len(cols),'columns verified, 56980 forecasts, 56658 observations',flush=True)
    pd.DataFrame(cuts).to_csv(OUT/'sensitivity.csv',index=False)
    pd.DataFrame(folds).to_csv(OUT/'history_replay.csv',index=False)

if __name__=='__main__':
    with threadpool_limits(limits=2,user_api='blas'):audit()
