"""Tree-based location, asymmetric tail probability and conditional variance forecasts."""
from engine import panel, tensorize, OUT, KEYS, N
import numpy as np
import lightgbm as lgb
import pandas as pd
from scipy.special import ndtr


def features(data):
    x=data['x'].numpy().reshape(-1,N,15,12).astype('f')
    n=data['news'].numpy().reshape(-1,N,15,8).astype('f')
    # The current day, five-session aggregates and 15-day range are computed on raw day features.
    return np.concatenate([data['misc'][14:].numpy(),x[:,:,-1],x[:,:,-5:].mean(2),
                x.mean(2),x.std(2),x.max(2),x.min(2),n[:,:,-1],n.mean(2),
                n[:,:,-3:].mean(2),x[:,:,-1,:6]*n[:,:,-1,1:2]],axis=2)


def learn(p,data):
    dates=data['days']['train'].numpy()
    valid=data['mask'][dates].numpy().astype(bool)
    target=data['y'][dates].numpy()
    # Prior-scale shrinkage for today's market-adjusted cross-section.
    mid=np.sum(target*valid,1,keepdims=True)/valid.sum(1,keepdims=True)
    excess=(target-mid).clip(-.18,.18)
    raw=excess[valid]
    rank=data['rank'][dates].numpy()[valid]
    feat=features(data)[dates-14][valid]
    for k,y in [('mean',raw),('var',np.log(.002+np.abs(raw))),
                ('central',raw.clip(-.025,.025)),('rank',rank),
                ('up',(raw>.045).astype(float)),('down',(raw<-.045).astype(float)),
                ('win',(raw>0).astype(float))]:
        positive=k in ('up','down','win')
        model=lgb.train(dict(objective='binary' if positive else 'regression',num_leaves=10,
             learning_rate=.05,min_data_in_leaf=400,lambda_l2=25 if positive else 200,
             feature_fraction=.7,bagging_fraction=.85,bagging_freq=1,max_bin=63,
             seed=134,n_jobs=4,verbosity=-1,force_col_wise=True,deterministic=True),
             lgb.Dataset(feat,label=y),num_boost_round=75)
        model.save_model(str(OUT/f'{k}.txt'))
        print(k,'done',flush=True)


def scores(data,split):
    i=data['days'][split].numpy()
    feats=features(data)[i-14]
    xx=feats.reshape(-1,feats.shape[-1])
    def pred(k):
        return lgb.Booster(model_file=str(OUT/f'{k}.txt')).predict(xx,num_threads=4).reshape(-1,N)
    raw=pred('mean')
    location=pred('central')+.04*(pred('up')-pred('down'))
    sigma=np.exp(pred('var')).clip(.004,.045)
    win=pred('win')
    pairs=[]
    for a,v in zip(.5*location+.5*raw,sigma):
        prob=ndtr((a[:,None]-a[None,:])/np.hypot(v[:,None],v[None,:]))
        pairs.append(prob.mean(1))
    return pd.DataFrame(dict(tree_mean=raw.ravel(),tree_tail=location.ravel(),tree_cdf=np.ravel(pairs),
                             tree_rank=pred('rank').ravel(),tree_win=win.ravel()))


if __name__=='__main__':
    p=panel()
    learn(p,tensorize(p))
