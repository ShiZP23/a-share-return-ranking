"""Independent labels and scores, historical re-selection, 15-session truncation checks."""
from pathlib import Path
import json
import pandas as pd
import numpy as np
from scipy.stats import rankdata
from lab import (OUT,ROOT,PRICE,KEY,N,RULE,panel,features,subset,get_base,fit_states,
                 threadpool_limits,digest,evaluate)
from screen import locked,choose
from trials import predict
from replay16 import forecast
import filter16

def reselect(tag,track,choice):
    d=pd.read_parquet(OUT/(tag+'_history_daily.parquet'))
    ic=d.filter(regex='^ic_').rename(columns=lambda k:k[3:])
    mse=d.filter(regex='^mse_').rename(columns=lambda k:k[4:])
    n=d.n.to_numpy()
    month=d.index.strftime('%Y-%m')
    m=ic.groupby(month).mean()
    def select_idx(inc):
        means=ic[inc].mean()
        years=d.index.year[inc]
        sub=m.loc[sorted(set(month[inc]))]
        errors=np.average(mse[inc],axis=0,weights=n[inc])
        gain=(errors[0]-errors)*1.e6
        ok=(gain>=0)&(sub.gt(sub.ref,axis=0).sum()>len(sub)/2)
        for y in np.unique(years):
            value=ic[inc][years==y].mean()
            ok&=value>value['ref']
        ok.at['ref']=True
        score=means-.15*sub.std()+.003*gain
        return score[ok].idxmax()
    key=select_idx(np.ones(len(n),bool))
    assert key==choice
    if not tag.startswith('filter_'):
        assert choose(track,ic,mse,n)[0]==locked()[0]['choices'][track]
    results=[]
    for here in m.index:
        other=select_idx(month!=here)
        results.append(dict(model=tag,cut=here,choice=other,same=key==other,
                            left_gain=m.loc[here,other]-m.loc[here,'ref']))
    print(tag,'winner verified',key,'same',sum(x['same'] for x in results),'of',len(results),flush=True)
    roll=[]
    if track=='rolling':
        for i in (4,8,12):
            history=month<m.index[i]
            nxt=(month>=m.index[i])&(month<=m.index[i+3])
            selected=select_idx(history)
            roll.append(dict(experiment=tag,first=m.index[i],last=m.index[i+3],name=selected,
                reference=ic.ref[nxt].mean(),chosen=ic[selected][nxt].mean(),n=int(sum(nxt))))
    return results,roll

def audit():
    rec,stats=locked()
    f=json.loads(filter16.LOCK.read_text())
    assert f['hash']==digest(Path(filter16.__file__))
    assert f['main']==digest(OUT/'freeze.json')
    p=panel(True)
    p0=p[p.split!='test']
    s,h=features(p[PRICE])
    assert fit_states(p,h)==stats
    dates=p.date.iloc[::N]
    indices=np.flatnonzero(dates.dt.year.ge(2024))
    # Test each intermediate variable against an isolated raw window with no other dates.
    for i in indices:
        cut=p.iloc[(i-14)*N:(i+1)*N][PRICE]
        assert len(cut)==15*N and cut.date.max()==dates.iloc[i]
        ss,hh=features(cut)
        for short,long in ((ss,s),(hh,h)):
            for k,x in short.items():
                np.testing.assert_allclose(x[0],long[k][i-14],rtol=0,atol=1.e-9,err_msg=f'{i} {k}')
    print(len(indices),'independent 15-session windows',len(s),'signals',len(h),'states OK',flush=True)
    raw=pd.read_csv(ROOT.parent/'splits/test/prices.csv',dtype={'clean_ticker':str}).sort_values(KEY).reset_index(drop=True)
    raw.date=pd.to_datetime(raw.date).dt.as_unit('ns').dt.tz_localize('Asia/Shanghai')
    c=raw.close.to_numpy().reshape(-1,N)
    trade=raw.istrade.to_numpy().reshape(-1,N)==1
    valid=trade[:-1]&trade[1:]
    truth=np.log(c[1:]/c[:-1])
    assert valid.sum()==56658 and len(truth)==184
    sensitivity=[];history=[]
    for track,choices in rec['choices'].items():
        fq,fb=get_base(p0,track,False)
        ss,hh=subset(s,h,fq)
        key=f['choice'][track]
        for tag,winner in [(track,choices['selected']),('filter_'+track,key)]:
            rows,hd=reselect(tag,track,winner)
            sensitivity+=rows
            history+=hd
            it=(filter16.signals(ss,hh,stats,fb,key) if tag!=track else predict(ss,hh,stats,fb,set(choices.values())))
            ref,errs,counts=evaluate(p0,fq,it)
            saved=pd.read_parquet(OUT/(tag+'_history_daily.parquet'))
            assert np.array_equal(saved.n,counts)
            for k in ref:
                np.testing.assert_allclose(ref[k],saved['ic_'+k],rtol=0,atol=1.e-12)
                np.testing.assert_allclose(errs[k],saved['mse_'+k],rtol=0,atol=1.e-14)
        q,b=get_base(p,track,True)
        x=pd.read_parquet(OUT/(track+'_all.parquet'))
        assert x[KEY].equals(raw[KEY])
        for tag,k in [(track,'selected'),('filter_'+track,'supplement')]:
            a=pd.read_parquet(OUT/(tag+'_prediction.parquet'))
            assert a[KEY].equals(raw[KEY])
            if k=='selected':np.testing.assert_array_equal(x[k],a.prediction)
            else:x[k]=a.prediction
        state,markets=subset(s,h,q)
        replay,_=forecast(state,markets,stats,b,choices)
        replay['supplement']=dict(filter16.signals(state,markets,stats,b,key))[key]
        for k,v in replay.items():np.testing.assert_allclose(x[k],v.ravel(),rtol=0,atol=1e-12)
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
        t.loc['supplement']=pd.read_csv(OUT/f'filter_{track}_test.csv',index_col=0).loc['selected']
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
        if track=='rolling':
            past=pd.read_parquet(OUT.parent/'sprint15/oneway_rolling_prediction.parquet')
            assert past[KEY].equals(x[KEY])
            np.testing.assert_allclose(past.prediction,x.prior,atol=1.e-12,rtol=0)
        print(track,len(cols),'columns verified; 56980 predictions, 184 days, 56658 labels',flush=True)
    pd.DataFrame(sensitivity).to_csv(OUT/'sensitivity.csv',index=False)
    pd.DataFrame(history).to_csv(OUT/'history_replay.csv',index=False)

if __name__=='__main__':
    with threadpool_limits(limits=2):audit()
