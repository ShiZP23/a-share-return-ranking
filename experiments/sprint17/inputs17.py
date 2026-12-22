"""Daily 15-session episodes with a graph and a disjoint support/query construction."""
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'sprint15'))
from regimes import ROOT,KEY,N,RULE,PRICE,panel,get_base,mat,z,rank,avg,sd,mu,cov,band,threadpool_limits
from study15 import select,evaluate,digest
from replay import summarize,paired
OUT=ROOT/'outputs/sprint17'
OUT.mkdir(exist_ok=True,parents=True)
torch.set_num_threads(4)
K=12
FIELDS=PRICE+['istrade']
def win(x,n):
    return np.moveaxis(np.lib.stride_tricks.sliding_window_view(x,n,axis=0),-1,1)

def as_tensor(x):
    assert np.isfinite(x).all()
    return torch.from_numpy(np.ascontiguousarray(x,dtype=np.float32))

def graph(xs):
    # Build the graph from days t-14 through t-1. Today's price can then be compared with peers.
    w=np.stack([win(x[:-1],14) for x in xs],axis=-1)
    graph_ids=[];weights=[]
    for i in range(0,len(w),24):
        a=w[i:i+24].copy()
        a-=a.mean(axis=1,keepdims=True)
        a/=np.sqrt((a*a).sum(1,keepdims=True)+1.e-6)
        v=np.swapaxes(a,1,2).reshape(len(a),N,-1)
        distance=v@v.transpose(0,2,1)/len(xs)
        distance[:,np.arange(N),np.arange(N)]=-2
        # Stable ordering of ties from the 308-ticker universe.
        order=np.argsort(-distance,axis=2,kind='stable')[:,:,:K]
        sims=np.take_along_axis(distance,order,axis=2)
        prob=np.exp(7*(sims-sims[:,:,:1]))
        weights.append(prob/prob.sum(2,keepdims=True))
        graph_ids.append(order)
    ix=np.concatenate(graph_ids)
    assert not (ix==np.arange(N)[None,:,None]).any()
    return torch.from_numpy(np.ascontiguousarray(ix)),as_tensor(np.concatenate(weights))

def support(x,r,d,g,close,trade):
    # Features of a support row are contemporaneous only. Outcome is known at the next close.
    realized=np.log(close[1:]/close[:-1])
    m=(trade[1:]*trade[:-1]>0)&np.isfinite(realized)&(abs(realized)<.23)
    y=np.stack([rank(np.where(m,a,0.)) for a in [realized,g[1:],d[1:]]]+
               [z(np.where(m,realized.clip(-.065,.065),0.))],axis=-1)
    design=x[:-1]*m[:,:,None]
    tx=design.transpose(0,2,1)
    # Meta-learner receives individual ridge optima, one per support date.
    slopes=np.linalg.solve(tx@design+N*.5*np.eye(x.shape[-1])[None],tx@y)
    return win(slopes,14)

def prepare(p):
    assert list(p)==FIELDS and len(p)%N==0
    def col(k):return mat(p[k].fillna(0.))
    def logret(a,b):return np.log(col(a).clip(.001)/col(b).clip(.001)).clip(-.23,.23)
    r=np.log1p(col('close_return').clip(-.23,.24))
    d=logret('close','open')
    v=logret('close','vwap')
    g=r-d
    spread=logret('high','low')
    loc=(col('close')-col('low'))/(col('high')-col('low')+1e-6)
    size=np.log1p(col('vol'))
    value=np.log(col('close_nr').clip(.1))
    amt=size+value
    risk=np.sqrt((avg(r*r)-avg(r)**2).clip(0)).clip(.007,.055)
    flow=size-avg(size)
    core=[r,d,v,g,spread,loc,size,value,abs(r),d-v,amt,abs(g)]
    daily=np.stack([rank(a) for a in core],axis=2)
    extra=[z(x) for x in core[:6]]+[rank(risk),rank(flow),rank(avg(amt)),rank(avg(spread))]
    for x in (r,d,g,v,d-v):
        extra+=[rank(avg(x,k)) for k in (3,6,15)]
        extra+=[rank(x/risk),z(x/risk)]
    for x in (r,d,v,g):
        extra+=[rank(x)*rank(flow),rank(x)*rank(risk),rank(x)*rank(amt)]
    price=np.stack(extra,axis=2)
    market=np.hstack([mu(r)/.012,(sd(r)-.018)/.006,(mu(r>0)-.48)/.23,
                      mu(g)/.008,sd(g)/.008,mu(d)/.012,(mu(amt)-13.65)/.5,
                      cov(rank(g),rank(d))*3,cov(rank(r),rank(amt))*4,mu(abs(r)>.055)*15]).clip(-4,4)
    states=win(market,15)
    support_beta=support(daily,r,d,g,col('close').clip(.001),col('istrade'))
    ids,weights=graph([rank(a) for a in [r,g,v]])
    # Eight observable groups for worst-state training, with no calendar or label thresholds.
    grp=((mu(r)>0)*4+(sd(r)>.018)*2+(cov(rank(g),rank(d))<-.08)).astype(int)
    return {'x':as_tensor(np.concatenate([daily,price],axis=2)[14:]),
            's':as_tensor(states),'beta':as_tensor(support_beta),'edge':ids,'w':weights,
            'group':torch.tensor(grp[14:,0],dtype=torch.long)}

def targets(p):
    # No evaluation-period labels are used. Exclude 2023's last close as a signal date.
    train=p[p.date.dt.year<=2023].copy()
    assert train.split.eq('train').all()
    c=mat(train.close)
    gap=np.log(mat(train.open)[1:]/c[:-1])[14:]
    y=np.log(c[1:]/c[:-1])[14:]
    tr=mat(train.istrade)==1
    ok=(tr[1:]&tr[:-1])[14:]&(abs(y)<.23)&np.isfinite(gap)
    def ranked(a):return rank(np.where(ok,a,0))
    cash=np.where(ok,y,0.)
    centered=(cash-cash.sum(1,keepdims=True)/ok.sum(1,keepdims=True).clip(1))/.02
    labels=np.stack([ranked(y),ranked(gap),ranked(y-gap),centered.clip(-6,6)],axis=2)
    assert len(ok)==352
    return as_tensor(labels),as_tensor(ok)
