"""Five-day distribution models. Each query uses its own frozen model on all eleven dates."""
import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from lightgbm import LGBMRegressor,LGBMClassifier,Booster
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/k) for k in ['sprint18','sprint16','sprint15']]
from features18 import prior
from regimes import ROOT,N,KEY,RULE,PRICE,mat,avg,z,mu,sd,band,rank,cov,panel,get_base,threadpool_limits
from study15 import digest,evaluate,select
from replay import summarize,paired
OUT=ROOT/'outputs/sprint19'
W=OUT/'weights'
W.mkdir(exist_ok=True,parents=True)
LOCK=OUT/'freeze.json'
FIELDS=PRICE+['istrade']
TRACKS=('fixed','rolling')
HEADS=['up','down','pos','neg','q10','q25','q50','q75','q90','ret','ord']
def features(frame):
    assert list(frame)==FIELDS
    def col(k):return mat(frame[k].fillna(0))
    def ratio(k,m):return np.log(col(k).clip(.001)/col(m).clip(.001)).clip(-.23,.23)
    r=np.log1p(col('close_return').clip(-.23,.24))
    d=ratio('close','open')
    v=ratio('close','vwap')
    g=r-d
    span=ratio('high','low')
    nr=col('close_nr').clip(.1)
    price=np.log(nr)
    lot=np.log1p(col('vol'))
    cash=lot+price
    loc=ratio('close','low')/(span+.0001)
    bar=ratio('vwap','low')/(span+.0001)
    sigma=np.sqrt((avg(r*r,5)-avg(r,5)**2).clip(.00004,.005))
    flow=lot-avg(lot,5)
    turn=avg(span,5)
    vol=rank(sigma)
    q=rank(flow)
    close=z(-v/sigma)
    rev=z(-rank(d/sigma)-rank(v/sigma))
    dry=-q
    tight=-rank(turn)
    liq=rank(avg(cash,5))
    impact=rank(avg(np.log(.003+span)-cash,5))
    shock=-rank(abs(r))
    delta=rank((v-.5*d)/(.004+span))
    quoted=rank(.01/nr/(sigma+.002))
    trend=rank(avg(r,5)/sigma)
    vwap=rank(avg(v,5)/sigma)
    gap=rank(g/sigma)
    lag=-rank(avg(r,3)/sigma)
    base=[r,d,g,v,span,price,lot,cash,loc,bar,nr<10,sigma,turn,flow,
          q,vol,close,rev,tight,liq,impact,shock,delta,quoted,trend,vwap,gap,lag]
    for x in (r,d,v,g):
        base.extend([rank(x),x/sigma,avg(x,3),avg(x,5),rank(avg(x,5)),avg(abs(x),5)])
    base+=[rank(loc),rank(bar),vol*q,rev*vol,rev*q,rev*liq,rev*shock,abs(r)/sigma,
          np.tanh((abs(r)-.095)*140),np.tanh((abs(r)-.175)*100),avg(loc,5),
          avg(lot,5),avg(cash,5),v/(span+.004),d/(span+.004)]
    a=np.stack(base,axis=2).astype('f')
    assert np.isfinite(a).all()
    # The factor monitor uses unstandardized dates only inside the 15-day slice.
    factors=dict(rev=rev,close=close,dry=dry,low=-vol,range=tight,liq=liq,shock=shock,
                 trend=trend,lag=lag,gap=-gap,cost=-vwap,quality=z(tight+dry),
                 micro=z(-delta-rank(loc)),price=-rank(price),active=rank(cash),depth=-impact)
    return a,factors

def model_path(fold,k):return W/f'{fold}_{k}.txt'
def forecast(x,fold,ids):
    values=x[ids].reshape(-1,x.shape[2])
    return {k:Booster(model_file=str(model_path(fold,k))).predict(values,num_threads=4).reshape(len(ids),N) for k in HEADS}

def fit(p,x,fold,start):
    # The ten support signals preceding a fold are also unseen when fitting the model.
    tr=np.arange(4,start-11)
    assert tr[-1]+1<start-10
    y=mat(p.target_log_ret)[tr]
    ok=mat(p.is_valid_target)[tr].astype(bool)&(abs(y)<.23)
    pct=(rankdata(np.where(ok,y,np.nan),axis=1,nan_policy='omit')-.5)/ok.sum(1,keepdims=True)
    targets=dict(up=y>0,down=y<0,pos=y,neg=-y,ret=y,ord=pct)
    for i in [10,25,50,75,90]:targets['q'+str(i)]=pct>i/100
    for k in HEADS:
        mask=ok & ((y>0) if k=='pos' else (y<0) if k=='neg' else True)
        cls=LGBMClassifier if k.startswith('q') or k in ('up','down') else LGBMRegressor
        model=cls(n_estimators=74,learning_rate=.055,num_leaves=12,max_depth=5,min_child_samples=450,
                  reg_lambda=65.,colsample_bytree=.78,random_state=2301,force_col_wise=True,n_jobs=4,verbosity=-1)
        model.fit(x[tr][mask],targets[k][mask])
        model.booster_.save_model(model_path(fold,k))
    print(fold,'last signal',p.date.iloc[tr[-1]*N],'last outcome',p.date.iloc[(tr[-1]+1)*N],
          'first support',p.date.iloc[(start-10)*N],int(ok.sum()),flush=True)

def train():
    if LOCK.exists():raise FileExistsError('Selection locked')
    p=panel()
    x,_=features(p[FIELDS])
    months=p.date.iloc[::N].dt.strftime('%Y-%m')
    folds=['2024-01','2024-05','2024-09','2025-01','2025-05']
    for i,(left,right) in enumerate(zip(folds,folds[1:])):
        q=np.flatnonzero((months>=left)&(months<right))
        fit(p,x,i,q[0])
        np.savez(OUT/f'fold{i}.npz',q=q,**forecast(x,i,np.arange(q[0]-10,q[-1]+1)))
    print('test models, training outcomes through 2024-12 only')
    fit(p,x,4,int(np.flatnonzero(months>='2025-01')[0])+10)
    (OUT/'train_hash.json').write_text(json.dumps({str(f.relative_to(ROOT.parent)):digest(f) for f in
      [HERE/'law19.py',ROOT/'src/data.py',HERE.parent/'sprint15/regimes.py',ROOT.parent/'splits/train/prices.csv',
       ROOT.parent/'splits/val/prices.csv',*sorted(W.glob('*.txt'))]},indent=2))

if __name__=='__main__':
    with threadpool_limits(limits=2,user_api='blas'):train()
