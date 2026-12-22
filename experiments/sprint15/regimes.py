"""Causal, cross-sectional signals and market state variables. Fitted gates use 2022-23 only."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from src.data import load_prices
OUT=ROOT/'outputs/sprint15'
OUT.mkdir(exist_ok=True,parents=True)
RULE=json.loads((HERE/'rules.json').read_text())
N=RULE['n_stocks']
KEY=['date','clean_ticker']
PRICE=KEY+['open','close','vwap','close_nr','vol','close_return','high','low']
def mat(x):return np.asarray(x,dtype=float).reshape(-1,N)
def avg(x,w=15):
    y=x.astype(float).copy()
    for k in range(1,w):y[k:]+=x[:-k]
    return y/np.minimum(w,np.arange(1,len(x)+1))[:,None]
def z(x):
    return ((x-x.mean(1,keepdims=True))/(x.std(1,keepdims=True)+1e-8)).clip(-4,4)
def rank(x):return z(rankdata(x,axis=1))
def cov(a,b):return (a*b).mean(1,keepdims=True)
def sd(x):return x.std(1,keepdims=True)
def center(x):return x-np.median(x,axis=1,keepdims=True)
def mu(x):return x.mean(1,keepdims=True)
def lag(x):return np.vstack([np.zeros_like(x[:1]),x[:-1]])
def band(x):return np.clip(x,0,1)

def panel(final=False):
    p=load_prices(['train','val']+(['test'] if final else [])).sort_values(KEY).reset_index(drop=True)
    assert p.groupby('date').size().eq(N).all() and not p.duplicated(KEY).any()
    assert np.all(p.clean_ticker.to_numpy().reshape(-1,N)==p.clean_ticker.to_numpy()[:N])
    return p

def get_base(p,track,final):
    ref=RULE['anchors'][track]
    path=OUT.parent/'sprint14'/('compact_test.parquet' if final else 'compact_val.parquet')
    if track=='rolling' and not final:path=OUT.parent/'sprint11/dev_predictions.parquet'
    base=pd.read_parquet(path,columns=KEY+[ref])
    q=np.flatnonzero(p.date.iloc[::N].ge(base.date.min()).to_numpy())
    assert base[KEY].equals(p.iloc[q[0]*N:][KEY].reset_index(drop=True))
    assert q[0]>=14 and len(q)==(185 if final else 78 if track=='fixed' else 320)
    return q,mat(base[ref])

def engineer(p):
    assert list(p)==PRICE
    def col(k):return mat(p[k].fillna(0))
    def ratio(x,y):return np.log(col(x).clip(1e-6)/col(y).clip(1e-6)).clip(-.23,.23)
    r=np.log1p(col('close_return').clip(-.23,.24))
    d=ratio('close','open')
    v=ratio('close','vwap').clip(-.2,.2)
    gap=r-d
    span=ratio('high','low')
    loc=(col('close')-col('low'))/(col('high')-col('low')+1e-6)-.5
    volume=np.log1p(col('vol'))
    cash=volume+np.log(col('close_nr').clip(.1))
    pressure=volume-avg(volume)
    sigma=np.sqrt(np.maximum(0,avg(r*r)-avg(r)**2)).clip(.007,.055)
    a=z(-np.tanh(center(d)/sigma))
    b=z(-np.tanh(center(v)/sigma))
    blend=z(a+b)
    gap_rev=z(-np.tanh(center(gap)/sigma))
    m=mu(r)
    risk=(avg(r*m)-avg(r)*avg(m))/(avg(m*m)-avg(m)**2+.00005)
    styles=np.stack([rank(x) for x in [sigma,avg(cash),risk,avg(r),avg(r,5),np.log(col('close_nr').clip(.1))]],axis=2)
    def neutral(x):
        return z(x-(styles@(np.linalg.pinv(styles)@x[:,:,None]))[:,:,0])
    # Current and lagged pairs use daily primitives only. A 14-pair window spans 15 sessions.
    vr,dr,rr=rank(v),rank(d),rank(r)
    def recent(x,y):return -cov(lag(x),rank(y))
    raw=dict(ret=m,day=mu(d),gap=mu(gap),vw=mu(v),breadth=mu(r>0),spread=sd(r),
             volume=mu(volume),cash=mu(cash),range=mu(span),wide=mu(abs(r)>.055),
             jump=sd(gap),daydisp=sd(d),vdisp=sd(v),location=mu(loc),
             gapshare=sd(gap)/(sd(d)+.001),concentration=sd(volume),
             closeflow=cov(vr,rank(volume)),cohesion=cov(dr,vr),
             gapday=cov(dr,rank(gap)),impulse=cov(rank(span),rr),
             skew=mu(np.tanh(z(r))**3),turn=mu(abs(r)),sync=abs(m)/(sd(r)+.002))
    pairs=dict(dayIC=recent(dr,r),vwIC=recent(vr,r),retIC=recent(rr,r),
               dayGap=recent(dr,gap),dayDay=recent(dr,d),vwGap=recent(vr,gap),vwDay=recent(vr,d),
               volShift=mu(volume-lag(volume)),shock=abs(m-lag(m)))
    states={}
    for k,x in raw.items():
        for w in (1,5,15):states[k+str(w)]=avg(x,w)
    for k,x in pairs.items():
        for w in (1,5,14):states[k+str(w)]=avg(x,w)
    states.update(expand=mu(pressure),cold=mu(pressure<-.35),volume_skew=cov(rank(pressure),rr),
                  valuation=cov(rank(sigma),rr),trend=cov(rank(avg(r,5)),rr),
                  breakout=sd(r)/(avg(sd(r))+.001),accel=mu(span)/(avg(mu(span))+.001),
                  activity=mu(pressure*(r>0)),market_risk=avg(abs(m)),vwap_bias=cov(vr,rank(pressure)))
    # Distinguish capital concentrated in a few stocks from broad participation.
    notional=col('vol')*col('close_nr')/1e6
    depth=mu(notional)
    for k,x in dict(total=depth,impact=depth/(mu(span)+.005),
                    share=mu(notional**.5)**2/(depth+.001),
                    block=mu(notional.clip(0,4)),flat=mu(abs(gap)<.0001),
                    density=mu(notional/(span+.015)),
                    fastgap=np.median(abs(center(gap)),1,keepdims=True)/
                            (np.median(abs(center(d)),1,keepdims=True)+.001)).items():
        states[k]=avg(x)
    # Reversal conditioned on volume surprise, stock risk, close location, trend and extreme events.
    quiet=band((.55-pressure)/.9)
    safe=band((.088-abs(r))/.045)
    price_rev=z(-np.tanh(center(r)/sigma))
    stress=band((abs(center(r))/sigma-.25)/1.5)
    signals=dict(vwap=b,intra=a,mix=blend,early=z(-np.tanh(center(d-v)/sigma)),
                 lowflow=z(quiet*safe*blend),highflow=z((1-quiet)*safe*blend),
                 small=z(blend/(sigma+.008)),neutral=neutral(blend),tail=z(stress*safe*blend),
                 gap=gap_rev,candle=z(-loc),close=price_rev,
                 clean=z(safe*(.5*a+.5*b)-.25*gap_rev),resid=z(b-.55*a))
    return signals,states

def state_matrix(states):
    return np.hstack(list(states.values()))

def train(p,S,H):
    # Exclude the last day in 2023 so no 2024 close can enter a training target.
    t=np.flatnonzero(p.date.iloc[::N].dt.year.to_numpy()<=2023)
    h=t[14:-1]
    assert p.date.iloc[(h[-1]+1)*N].year==2023
    y=mat(p.target_log_ret)[h]
    good=mat(p.is_valid_target)[h].astype(bool)&(np.abs(y)<.23)
    tr=rank(np.where(good,y,0))
    labels=np.column_stack([cov(rank(signal[h])*good,tr) for signal in S.values()])
    X=state_matrix(H)[h]
    model={'n':len(h),'order':list(S)}
    for style in ['all','recent','market']:
        idx=[i for i,k in enumerate(H) if style=='all' or (style=='recent')==('IC' in k or 'Gap' in k or 'Day' in k)]
        sc=StandardScaler().fit(X[:,idx])
        a=sc.transform(X[:,idx]).clip(-3,3)
        for l in (1,10):
            reg=Ridge(alpha=len(h)*l).fit(a,labels)
            model[style+str(l)]=dict(idx=idx,center=sc.mean_.tolist(),scale=sc.scale_.tolist(),
                                      coef=reg.coef_.tolist(),intercept=reg.intercept_.tolist())
    return model

def predict_gate(model,H,idx):
    X=state_matrix(H)[idx]
    out={}
    for k,fit in model.items():
        if k in ('n','order'):continue
        a=((X[:,fit['idx']]-fit['center'])/fit['scale']).clip(-3,3)
        out[k]=dict(zip(model['order'],(a@np.asarray(fit['coef']).T+fit['intercept']).T[:,:,None]))
    return out
