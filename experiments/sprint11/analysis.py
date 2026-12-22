"""Paired tests, risk attribution and open-time diagnostics, never fed into selection."""
import numpy as np
import pandas as pd
from model import load,OUT,KEYS,N,STYLES,MODELS,FRESH,old,frozen
from signals import load_prices

ALL=['wf_event']+MODELS


def simultaneous(d,block=15):
    # Center paired errors and use a studentized maximum over the seven comparisons.
    n=len(d)
    ix=np.random.default_rng(42).integers(n-block+1,size=(10000,(n+block-1)//block,1))
    ix=(ix+np.arange(block)).reshape(len(ix),-1)[:,:n]
    weights=d.n.to_numpy()
    out=pd.DataFrame(index=pd.Index(FRESH,name='model'))
    for metric in ['ic','mse']:
        reps=[]
        means=[]
        for k in FRESH:
            delta=(d[metric+'_'+k]-d[metric+'_E3']).to_numpy()
            if metric=='ic':
                reps.append(delta[ix].mean(1))
                means.append(delta.mean())
            else:
                reps.append(-1e6*(weights*delta)[ix].sum(1)/weights[ix].sum(1))
                means.append(-1e6*np.average(delta,weights=weights))
        b=np.array(reps)
        se=b.std(1,ddof=1)
        z=np.max(abs((b-b.mean(1)[:,None])/se[:,None]),axis=0)
        radius=np.quantile(z,.95)*se
        out[metric+'_low']=means-radius
        out[metric+'_high']=means+radius
    out.to_csv(OUT/'simultaneous.csv')


def risk_share(data):
    a=data[STYLES].to_numpy().reshape(-1,N,len(STYLES))
    a=a-a.mean(1,keepdims=True)
    groups=np.eye(24)[data.group.to_numpy().reshape(-1,N)]
    g=np.concatenate([a,groups],axis=2)
    y=data[ALL].to_numpy().reshape(-1,N,len(ALL))
    y=y-y.mean(1,keepdims=True)
    def explained(x):
        proj=x@(np.linalg.pinv(x)@y)
        return ((proj**2).sum(1)/(y**2).sum(1)).mean(0)
    pd.DataFrame(dict(model=ALL,style=explained(a),style_and_groups=explained(g))).to_csv(OUT/'exposure.csv',index=False)


def main():
    choice=frozen()['winner']
    data=load(True)
    pred=pd.read_parquet(OUT/'test_predictions.parquet')
    panel=pred.merge(data[KEYS+old.LABELS+STYLES+['group','m_dispersion']],on=KEYS,validate='1:1')
    x=panel[panel.valid]
    d=old.daily_scores(x,ALL)
    comparisons=[(k,m) for k in ['E3','E5','wf_event'] for m in FRESH]
    comparisons.extend([('M','DM'),('M','RM'),('R','RM'),('RM','DRM')])
    stats=[old.paired(d,k,m) for k,m in comparisons]
    for b in [5,30]:
        stats.extend(old.paired(d,'E3',m,b) for m in sorted({choice,'RM','M'}))
    pd.DataFrame(stats).to_csv(OUT/'paired.csv',index=False)
    simultaneous(d)
    risk_share(panel)
    # Dispersion threshold fixed by the development window, not by test medians.
    threshold=data.loc[data.date<panel.date.min()].groupby('date').m_dispersion.first().median()
    high=panel.groupby('date').m_dispersion.first().loc[d.index]>threshold
    byregime=pd.concat({label:old.summary(frame,ALL) for label,frame in
                        [('high',d[high]),('low',d[~high])]},names=['dispersion'])
    byregime['threshold']=threshold
    byregime.to_csv(OUT/'regimes.csv')
    pd.concat({k:old.summary(g,ALL) for k,g in d.groupby(d.index.strftime('%Y-%m'))},
              names=['month']).to_csv(OUT/'months.csv')
    p=load_prices(['test'])
    g=p.groupby('clean_ticker')
    p['open_open']=np.log(g.open.shift(-2)/g.open.shift(-1)).where(g.istrade.shift(-2).eq(1))
    panel=panel.merge(p[KEYS+['open_open','istrade']],on=KEYS,validate='1:1')
    now=panel[panel.istrade.eq(1)].copy()
    horizons=['y','gap','day','open_open']
    now.loc[~now.valid,horizons]=np.nan
    rows=[]
    for m in ALL:
        rank=now.groupby('date')[m].rank(method='first')
        top=rank>now.groupby('date')[m].transform('size')-61
        bottom=rank<=61
        spread=(now[top].groupby('date')[horizons].mean()-now[bottom].groupby('date')[horizons].mean())*1e4
        rows.append(dict(model=m,**spread.mean().to_dict(),days=spread.y.count(),open_days=spread.open_open.count()))
    pd.DataFrame(rows).to_csv(OUT/'spreads.csv',index=False)
    print('PASS paired intervals, exposure decomposition, dispersion regimes, monthly and open-price contrasts')


if __name__=='__main__':
    main()
