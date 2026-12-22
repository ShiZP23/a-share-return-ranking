"""Purged expanding validation. No training label after 2024-12-31, even for test replay."""
import numpy as np
import pandas as pd
import json
from lightgbm import LGBMRegressor,Booster
from features18 import OUT,HERE,ROOT,N,KEY,PRICE,load,mat,build,rank,z,threadpool_limits,digest
WEIGHTS=OUT/'weights'
WEIGHTS.mkdir(exist_ok=True)
def sources():
    paths=[HERE/k for k in ['news18.py','features18.py','learn18.py']]+[
        ROOT.parent/'splits'/k/f for k in ['train','val'] for f in ['prices.csv','news.parquet']]
    paths+=[ROOT/'src/data.py',ROOT/'src/news_clean.py',OUT/'news_dev.parquet']
    return {str(f.relative_to(ROOT.parent)):digest(f) for f in paths}

def fit(p,features,q,train,g):
    c=mat(p.close)[train]
    y=mat(p.target_log_ret)[train]
    ok=mat(p.is_valid_target)[train].astype(bool)&(abs(y)<.23)
    gap=np.log(mat(p.open)[train+1]/c)
    assert train.max()+1<q.min() and p.date.iloc[(train.max()+1)*N].year<=2024
    def masked(a):return np.where(ok,a,0)
    def ordinal(a):return rank(masked(a))
    targets=np.stack([ordinal(y),z(masked(y).clip(-.07,.07)),ordinal(gap),ordinal(y-gap)],axis=2)[ok]
    periods=pd.DatetimeIndex(p.date.iloc[train*N])
    periods=np.asarray(periods.year*2+(periods.month>6).astype(int))
    groups=np.broadcast_to(periods[:,None],ok.shape)[ok]
    bundle={};out={}
    for mode in ['base','news','stock','both']:
        keys=['base']+(['news','stock'] if mode=='both' else [mode] if mode!='base' else [])
        def extract(i):return np.concatenate([features[k][i] for k in keys],axis=2)
        data=extract(train)[ok].astype(float)
        mean=data.mean(0)
        std=data.std(0).clip(.09)
        data=((data-mean)/std).clip(-5,5)
        query=((extract(q)-mean)/std).clip(-5,5)
        def ridge(x,y,penalty):
            return np.linalg.solve(x.T@x+len(x)*penalty*np.eye(x.shape[1]),x.T@y)
        full=ridge(data,targets,.09)
        fits=np.stack([ridge(data[groups==j],targets[groups==j],.20) for j in np.unique(groups)])
        # Shrink coefficient changes that do not replicate in different half-years.
        ensemble=fits.mean(0)
        stable=ensemble*(.25+.75*np.abs(np.sign(fits).mean(0)))
        bundle.update({mode+'_'+k:v for k,v in dict(mean=mean,std=std,full=full,stable=stable,ensemble=ensemble).items()})
        for k,coef in [('full',full),('stable',stable),('ensemble',ensemble)]:
            out[mode+'_'+k]=query@coef
        for i in [0,1]:
            model=LGBMRegressor(n_estimators=75,num_leaves=10,learning_rate=.06,min_child_samples=550,
                reg_lambda=90,colsample_bytree=.75,n_jobs=4,random_state=172+i,verbosity=-1,force_col_wise=True)
            model.fit(data,targets[:,i])
            name=f'{mode}_tree{i}'
            out[name]=model.booster_.predict(query.reshape(-1,data.shape[-1]),num_threads=4).reshape(len(q),N)
            model.booster_.save_model(WEIGHTS/(name+'.txt'))
    np.savez(WEIGHTS/'ridge.npz',**bundle)
    print('train',p.date.iloc[train[0]*N],p.date.iloc[train[-1]*N],int(ok.sum()),
          'predict',p.date.iloc[q[0]*N],p.date.iloc[q[-1]*N],flush=True)
    return out

def infer(features,q):
    out={}
    with np.load(WEIGHTS/'ridge.npz') as bundle:
        for mode in ['base','news','stock','both']:
            keys=['base']+(['news','stock'] if mode=='both' else [mode] if mode!='base' else [])
            arr=np.concatenate([features[k][q] for k in keys],axis=2)
            query=((arr-bundle[mode+'_mean'])/bundle[mode+'_std']).clip(-5,5)
            for k in ('full','stable','ensemble'):
                out[mode+'_'+k]=query@bundle[mode+'_'+k]
            for i in [0,1]:
                name=f'{mode}_tree{i}'
                model=Booster(model_file=str(WEIGHTS/(name+'.txt')))
                out[name]=model.predict(query.reshape(-1,query.shape[-1]),num_threads=4).reshape(len(q),N)
    return out

def train_all():
    if (OUT/'freeze.json').exists():raise FileExistsError('already locked')
    p,articles=load(False)
    features,g=build(p[PRICE],articles)
    print({k:v.shape for k,v in features.items()},flush=True)
    dates=pd.DatetimeIndex(p.date.iloc[::N])
    starts=['2024-01','2024-05','2024-09','2025-01','2025-05']
    raw=[]
    for start,end in zip(starts,starts[1:]):
        q=np.flatnonzero((dates.strftime('%Y-%m')>=start)&(dates.strftime('%Y-%m')<end))
        train=np.arange(14,q[0]-1)
        raw.append(fit(p,features,q,train,g))
    for k,x in infer(features,q).items():np.testing.assert_allclose(x,raw[-1][k],rtol=0,atol=1e-11)
    data={k:np.concatenate([r[k] for r in raw]) for k in raw[0]}
    assert len(data['base_full'])==320
    np.savez(OUT/'oof.npz',**data)
    np.savez(OUT/'gates.npz',**{k:v[-320:] for k,v in g.items()})
    (OUT/'train_hash.json').write_text(json.dumps(sources(),indent=2))

if __name__=='__main__':
    with threadpool_limits(limits=2,user_api='blas'):train_all()
