"""Forward-only retrieval, split experts, market states and style-neutral signals."""
from protocol import OUT, OLD, HIST, TEST, KEYS, panel, wf, rd
from src.retrieval import build_peer_correlation_graph, classify_ashare_microstructure_events
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
from sklearn.linear_model import Ridge
from scipy.stats import rankdata
import numpy as np
import pandas as pd
import torch
import sys

def z(a):
    return np.clip((a-a.mean(axis=1,keepdims=True))/(a.std(axis=1,ddof=1,keepdims=True)+1e-8),-5,5)

def residual(a,x):
    # Batched day-specific residuals; x includes the group indicators.
    return a-(x@(np.linalg.pinv(x,rcond=1e-7)@a[...,None]))[...,0]

def retrieve(df,fit,query,W):
    # Replicate the current 24-D state and use the identical neighbours for both labels.
    n=len(W)
    b,glitch=classify_ashare_microstructure_events(df)
    t=np.arange(len(df))//n
    full=np.zeros(len(df))
    full[fit]=df.loc[fit,'wf_target_log_ret']
    good=fit & (np.abs(full)<=.23) & ~glitch
    cols='ret_1d ret_sum_3d ret_sum_5d ret_sum_15d intraday_ret overnight_ret close_pos upper_shadow lower_shadow close_to_vwap hl_range vol_ratio_5d log_amount_csz ret_std_15d log_news_cnt news_wsent_mean news_wsent_sum_5d'.split()
    pieces=[df[c].fillna(0).to_numpy('f') for c in cols]
    for c in ('ret_1d','ret_sum_5d','close_to_vwap'):
        a=df[c].fillna(0).to_numpy('f').clip(-10,10).reshape(-1,n)
        pieces.append((a-a@W.T).ravel())
    gd=df.groupby('date',sort=False)
    pieces.extend([gd.ret_1d.transform('mean'),gd.ret_sum_5d.transform('mean'),
                   gd.ret_1d.transform('std').fillna(0),(df.ret_1d>0).groupby(df.date).transform('mean')])
    X=np.nan_to_num(np.column_stack(pieces).astype('f'),posinf=0,neginf=0)
    X=StandardScaler().fit(X[good]).transform(X).clip(-5,5)
    X/=np.linalg.norm(X,axis=1,keepdims=True)+1e-8
    y=np.zeros((len(df),2),dtype='f')
    y[fit,0]=full[fit].clip(-.23,.23)
    y[fit,1]=df.loc[fit,'wf_y_ov'].to_numpy()
    y-=pd.DataFrame(y).groupby(t).transform('mean').to_numpy()
    ans=np.zeros((len(df),2))
    for i in range(8):
        bank=np.flatnonzero(good & (b==i))
        if not len(bank): continue
        if len(bank)>16000:
            bank=np.sort(np.random.RandomState(42+i).choice(bank,16000,replace=False))
        pool=np.flatnonzero(good & (b==i))
        queries=np.flatnonzero(b==i)
        k=min(80 if i<6 else 180,max(16,len(bank)//3),len(bank))
        B=torch.from_numpy(X[bank]); Y=torch.from_numpy(y[bank])
        # All queries postdate all bank rows. Prefix sums also purge the category prior.
        sums=np.vstack([np.zeros(2),np.cumsum(y[pool],axis=0,dtype=float)])
        # Retain original batch alignment so float32 ties resolve identically.
        for j in range(0,len(queries),4096):
            batch=queries[j:j+4096]
            if not query[batch].any():
                continue
            a=batch
            sim=torch.from_numpy(X[a])@B.T
            sim[torch.from_numpy(t[a,None]-t[bank]<=15)]=-9
            val,idx=torch.topk(sim,k,dim=1)
            weights=torch.exp((6*val).clamp(-20,20))*(val>-5)
            weights/=weights.sum(dim=1,keepdim=True)+1e-8
            count=np.searchsorted(t[pool],t[a]-15)
            prior=torch.tensor(sums[count]/np.maximum(1,count)[:,None],dtype=torch.float32)
            for h in range(2):
                ans[a,h]=(.85*(weights*Y[:,h][idx]).sum(1)+.15*prior[:,h]).numpy()
    scale=np.choose(b,[1,1,1,1,.35,.35,.08,.08])
    out=(ans*scale[:,None]).reshape(-1,n,2)
    out-=out.mean(1,keepdims=True)
    vol=df.ret_std_15d.fillna(.02).to_numpy(float).clip(.008,.055)
    return out.reshape(-1,2)[query], vol[query]/vol[good].mean(), b[query]

def make(df,cols,fold):
    n=df.clean_ticker.nunique()
    name=fold['name']
    tr,va,_=wf.make_fold_masks(df,fold)
    fit=tr|va
    q=df.date.dt.strftime('%Y-%m-%d').between(fold['test_start'],fold['test_end']).to_numpy()
    assert df.date[fit].max()<df.date[q].min() and (np.flatnonzero(q)[0]-np.flatnonzero(fit)[-1])>n
    W=build_peer_correlation_graph(df,fit.reshape(-1,n).sum(1)>=10,len(df)//n,n)
    event,vol,b=retrieve(df,fit,q,W)
    out=df.loc[q,KEYS].reset_index(drop=True)
    out['event']=event[:,0]
    out['gap_event']=event[:,1]
    out['day_event']=event[:,0]-event[:,1]
    out['vol']=vol
    out['bucket']=b
    # Production Ridge uses the same fold-specific validation selection and refit.
    rd.wf_mod.QUARTER_FOLDS=[fold]
    _,ref=rd.run_wf_ridge_decomposed_and_priors(df,cols)
    assert ref[KEYS].reset_index(drop=True).equals(out[KEYS])
    out['ridge']=ref.pred.to_numpy()
    if fold in TEST:
        old=np.load(OLD/'banks'/f'{name}_42.npz')
        print(name,'event parity',np.max(abs(old['event'][q]-event[:,0])),flush=True)
        np.testing.assert_array_equal(old['fit'],fit)
        np.testing.assert_allclose(old['vol'][q],vol,rtol=1e-10)
        np.testing.assert_allclose(old['event'][q],event[:,0],rtol=1e-4,atol=2e-7)
        archived=pd.read_parquet(OLD/'ridge_full.parquet')
        oldrd=out[KEYS].merge(archived,on=KEYS,validate='1:1')
        np.testing.assert_allclose(out.ridge,oldrd.pred,rtol=1e-5,atol=1e-8)
    # Peer clusters approximate industries; no external or full-period taxonomy.
    labels=AgglomerativeClustering(n_clusters=24,linkage='average',metric='precomputed').fit_predict(
        1-np.maximum(W,W.T)-np.eye(n))
    def mat(col):
        return np.nan_to_num(df[col].to_numpy(float)).reshape(-1,n)
    r=mat('ret_1d').clip(-.23,.23)
    styles=np.stack([z(mat(c)) for c in ['log_amount','ret_std_15d','ret_sum_15d','ret_1d']],axis=2)
    exposures=np.concatenate([np.broadcast_to(np.eye(24)[labels],(len(r),n,24)),styles],axis=2)
    # Predict residual next-day cross-sectional rank after removing today's exposures.
    y=np.zeros(len(df))
    y[fit]=np.clip(df.loc[fit,'wf_target_log_ret'],-.23,.23)
    resid=residual(y.reshape(-1,n),exposures)
    feats=df[cols].replace([np.inf,-np.inf],0).fillna(0).to_numpy('f')
    xs=StandardScaler().fit(feats[fit]).transform(feats).clip(-5,5)
    for c,arr in [('ov','wf_y_ov'),('intr','wf_y_intra'),('neutral',None)]:
        target=np.zeros(len(df))
        target[fit]=df.loc[fit,arr] if arr else resid.ravel()[fit]
        ranks=rankdata(target.reshape(-1,n),axis=1).ravel()/n-.5
        mod=Ridge(alpha=5000).fit(xs[fit],ranks[fit])
        pred=mod.predict(xs[q]).reshape(-1,n)
        if c=='neutral':
            pred=residual(pred,exposures[q.reshape(-1,n)[:,0]])
        out[c]=z(pred).ravel()
    # Current-day and trailing summaries of observed prices, never of forecast errors.
    tick=(r>0).mean(1)
    reversal=-(z(r[1:])*z(r[:-1])).mean(1)
    states={'breadth':tick-.5,'disp':r.std(1),'trend':mat('ret_sum_5d').mean(1),
            'limits':(np.abs(r)>.09).mean(1),'rev5':pd.Series(np.r_[0,reversal]).rolling(5,min_periods=1).mean().to_numpy(),
            'volume':mat('vol_ratio_5d').mean(1),'sent':mat('news_wsent_mean').std(1)}
    for c,s in states.items():
        out[c]=np.repeat(s,n)[q]
    out['group']=np.tile(labels,len(out)//n)
    out['fold']=name
    assert np.isfinite(out.select_dtypes('number')).all().all()
    dest=OUT/'components'
    dest.mkdir(exist_ok=True)
    out.to_parquet(dest/f'{name}.parquet',index=False)
    print(name,'saved',len(out),df.date[fit].max(),flush=True)

if __name__=='__main__':
    torch.set_num_threads(3)
    final='--test' in sys.argv
    if final:
        assert (OUT/'freeze.json').exists()
    df,cols=panel(final)
    for fold in (TEST if final else HIST):
        make(df,cols,fold)
