"""Fixed-training models. Query features require only the current and 14 prior sessions."""
import sys
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from lightgbm import LGBMRegressor
from articles import N, KEY, OUT, WORDS, prices, rule

def mat(a): return np.asarray(a).reshape(-1,N)

def z(a):
    v=mat(a).astype(float)
    return ((v-v.mean(1,keepdims=True))/(v.std(1,keepdims=True)+1e-8)).clip(-4,4).ravel()

def mean(a,k=15):
    return pd.DataFrame(mat(a)).rolling(k,min_periods=1).mean().to_numpy().ravel()

def px(p):
    r=np.log1p(p.close_return.fillna(0).to_numpy().clip(-.23,.24))
    intr=np.nan_to_num(np.log(p.close/p.open)).clip(-.23,.23)
    vol=np.log1p(p.vol.fillna(0).to_numpy())
    value=np.log(p.close_nr.fillna(1).to_numpy().clip(.5))
    risk=np.sqrt(np.maximum(mean(r*r)-mean(r)**2,0))
    m=np.repeat(mat(r).mean(1),N)
    beta=(mean(r*m)-mean(m)*mean(r))/(mean(m*m)-mean(m)**2+.00005)
    state=np.repeat(mat(r).std(1),N)
    return dict(r=r,day=intr,gap=r-intr,range=np.nan_to_num(np.log(p.high/p.low)),
        vw=np.nan_to_num(np.log(p.close/p.vwap)).clip(-.2,.2),trend=mean(r,5),
        drift=mean(r),vol=vol-mean(vol),risk=risk,beta=beta,cost=value,
        size=mean(vol+value),disp=state,breadth=np.repeat((mat(r)>0).mean(1),N))

def training(p,P):
    # Only train is accessed for constructing responses. No validation or test returns.
    h=p[p.split.eq('train')]
    y=h.target_log_ret.to_numpy()
    gap=np.log(h.groupby('clean_ticker').open.shift(-1)/h.close).to_numpy()
    ok=h.is_valid_target.to_numpy() & (abs(y)<.23) & np.isfinite(gap)
    def ordinal(u): return z(rankdata(mat(np.where(ok,u,0)),axis=1))
    style=np.stack([mat(z(P[k][:len(h)])) for k in ('risk','beta','cost','size','trend','drift','r','day','vol','vw')],axis=-1)
    def residual(u):
        v=mat(u)[:,:,None]
        w=mat(ok)[:,:,None]
        return (v-style@(np.linalg.pinv(style*w)@(v*w))).ravel()
    targets=dict(rank=ordinal(y),neutral=residual(ordinal(y)),overnight=residual(ordinal(gap)),
                 intraday=residual(ordinal(y-gap)),cash=residual(z(np.where(ok,y.clip(-.065,.065),0))))
    ids=np.flatnonzero(ok & (np.arange(len(h))>=14*N))
    assert ids.max()<len(h)-N
    return ids,{k:v[ids] for k,v in targets.items()}

def graph(X,P,news):
    # Compare against the same stock in the last 14 sessions and today's other stocks.
    sim=np.zeros(X.shape[0])
    for k in range(1,15):
        d=k*N
        for i in range(d,len(sim),18000):
            j=min(i+18000,len(sim))
            s=X[i:j].multiply(X[i-d:j-d]).sum(axis=1).A1
            sim[i:j]=np.maximum(sim[i:j],s)
    buf=[]
    raw=np.column_stack([z(P[k]) for k in ('r','day','gap','vol','trend')]+[news.bsent.to_numpy()])
    for i in range(0,len(sim),N):
        u=X[i:i+N]
        g=(u@u.T).toarray()
        np.fill_diagonal(g,0)
        w=(g-.08).clip(0)**2
        mass=w.sum(axis=1)
        linked=(w@raw[i:i+N])/(mass[:,None]+.005)
        buf.append(np.column_stack([g.max(1),mass,linked,linked[:,0]-raw[i:i+N,0]*mass/(mass+.005)]))
    result=dict(zip('best mass ret day gap vol trend sent excess'.split(),np.vstack(buf).T))
    result['repeat']=sim
    return result

def fit(p,news,part):
    P=px(p)
    ids,y=training(p,P)
    q=np.flatnonzero(p.split.eq(part))
    assert news[KEY].equals(p[KEY]) and np.isfinite(np.array(list(P.values()))).all()
    signals={}
    def add(k,v): signals[k]=z(v)
    hv=HashingVectorizer(analyzer='char',ngram_range=(2,2),n_features=65536,
                         dtype=np.float32,lowercase=False,norm='l2')
    graphs={}
    for text in ('title','lead','tail','focus','novel'):
        print('hash',text,flush=True)
        if text!='novel':
            X=hv.transform(news[text])
            if text=='title': title=X
            graphs['link_'+text]=graph(X,P,news)
            if text=='focus':
                G=graphs.pop('link_focus')
                perm=np.roll(mat(np.arange(len(p))),97,axis=1).ravel()
                graphs['rotate_link']=graph(X[perm],P,news.iloc[perm])
                graphs['structure']={k:G[k] for k in ['best','mass','repeat','sent']}
                graphs['reaction']={k:G[k] for k in ['ret','day','gap','vol','trend','excess']}
                graphs['local']={'weighted_ret':z(P['r'])*G['mass']/(G['mass']+.005),
                                 'repeat':G['repeat'],'mass':G['mass']}
        else:
            overlap=X.multiply(title).sum(1).A1
            X=(X-title.multiply(overlap[:,None])).tocsr()
            X=X.multiply((1-G['repeat'].clip(0,1))[:,None]).tocsr()
        train=X[ids]
        tq=X[q]
        for target in ('neutral','overnight','intraday'):
            model=Ridge(alpha=35,fit_intercept=False,solver='lsqr',tol=.002,max_iter=12)
            model.fit(train,y[target].astype('f'))
            add(text+'_'+target,model.predict(tq))
        del train,tq
    del X,title
    def read(keys): return {k:news[k].to_numpy(float) for k in keys.split()}
    suffix=list(WORDS)+['sent','spread','late','pre','pct','change']
    T=read('count late intraday relevance tone '+' '.join('t'+k for k in suffix))
    B=read('length mention conflict revision divergence signed_news '+' '.join('b'+k for k in suffix))
    T['count']=np.log1p(T['count'])
    def rolling(d,keys):
        for k in keys.split():
            d[k+'_jump']=d[k]-mean(d[k])
            d[k+'_persistence']=mean(d[k],4)
    rolling(T,'count tsent tchange tone')
    rolling(B,'bsent bchange conflict revision')
    A={k:v for k,v in B.items() if k in ['bchange','bpct','bearn','bfuture','bflow','bpos','bneg'] or 'bchange' in k}
    C=read('conflict revision divergence signed_news bspread bsent tlate blate bpre tpre')
    fresh=(1-G['repeat']).clip(0,1)
    C['shock']=C['revision']*fresh
    C['new']=C['bsent']*fresh
    C['stale']=C['bsent']*(1-fresh)
    J={}
    for k,v in dict(revision=C['revision'],flow=B['bflow'],news=C['new'],number=A['bchange'],
                    peer=G['excess'],late=B['blate'],buzz=T['count_jump']).items():
        for m in ['r','day','vol','risk','beta','trend']:
            J[k+'_'+m]=v*z(P[m])
        J[k+'_turbulent']=v*(P['disp']>.018)
        J[k+'_bear']=v*(P['breadth']<.35)
    all_news={**T,**B,**C,**G}
    print('fitting dense blocks',len(ids),len(q),flush=True)
    for k,d in dict(titlemeta=T,body=B,numbers=A,conflict=C,network=G,joint=J,
                    combined={**all_news,**J},price=P,price_title={**P,**T},
                    price_all={**{'p_'+a:v for a,v in P.items()},**all_news,**J},**graphs).items():
        # Separate prefixes avoid price/news key collisions.
        x=np.column_stack(list(d.values())).astype('f')
        x=StandardScaler().fit(x[ids]).transform(x).clip(-5,5)
        for target in ['neutral','overnight','cash','rank']:
            reg=Ridge(alpha=80000,fit_intercept=False).fit(x[ids],y[target])
            add(k+'_'+target,reg.predict(x[q]))
        for target in ['neutral','rank']:
            tree=LGBMRegressor(n_estimators=72,num_leaves=9,learning_rate=.065,
                    min_child_samples=600,reg_lambda=300,colsample_bytree=.7,
                    n_jobs=4,random_state=42,verbosity=-1,force_col_wise=True)
            tree.fit(x[ids],y[target])
            add(k+'_tree_'+target,tree.booster_.predict(x[q],num_threads=4))
    for t in ['neutral','rank','tree_rank','tree_neutral']:
        add('increment_'+t,signals['price_all_'+t]-signals['price_title_'+t])
    for t in ['rank','tree_rank','tree_neutral']:
        add('links_'+t,np.mean([signals[k+'_'+t] for k in ['network','link_lead','link_tail']],axis=0))
    add('hybrid',signals['increment_rank']+signals['links_tree_rank'])
    add('hybrid_focus',signals['increment_rank']+signals['network_tree_rank'])
    for target in ['neutral','overnight','intraday']:
        add('passages_'+target,np.mean([signals[k+'_'+target] for k in ['lead','tail','focus','novel']],axis=0))
    add('ensemble',np.mean([signals[k+'_neutral'] for k in ['passages','combined','body','network','joint']],axis=0))
    add('gap_blend',np.mean([signals[k+'_overnight'] for k in ['passages','combined','body','network','joint']],axis=0))
    for k in ['ensemble','gap_blend','passages_neutral','body_neutral']:
        add('rotate_'+k,np.roll(mat(signals[k]),97,axis=1))
    df=pd.DataFrame(signals)
    assert np.isfinite(df.to_numpy()).all()
    result=pd.concat([p.loc[q,KEY].reset_index(drop=True),df],axis=1)
    result.to_parquet(OUT/f'signals_{part}.parquet',index=False)
    print(result.shape,flush=True)

def inputs(final):
    p=prices(final)
    news=pd.concat([pd.read_parquet(OUT/f'articles_{k}.parquet')
                    for k in (['dev','test'] if final else ['dev'])],ignore_index=True)
    assert news[KEY].equals(p[KEY])
    return p,news

if __name__=='__main__':
    final='--test' in sys.argv
    if final: rule()
    with threadpool_limits(limits=2):
        fit(*inputs(final),'test' if final else 'val')
