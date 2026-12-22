"""Recreate the shortlist, truncate the inputs and independently score all forecasts."""
from run18 import (OUT,ROOT,PRICE,N,KEY,locked,load,build,dispersion,historical_table,screen,TRACKS,
                   infer,threadpool_limits,np,pd,mat,get_base)
from scipy.stats import rankdata

def check_windows(p,news):
    full,g=build(p[PRICE],news)
    dates=p.date.iloc[::N]
    indices=np.flatnonzero(dates.dt.year>=2024)
    d=dispersion(p[PRICE],indices)
    for j,i in enumerate(indices):
        ix=slice((i-14)*N,(i+1)*N)
        assert p.iloc[ix].date.max()==dates.iloc[i]
        a,b=build(p.iloc[ix][PRICE],news.iloc[ix])
        x=dispersion(p.iloc[ix][PRICE],[-1])
        for small,big,k in [(a,full,i),(b,g,i),(x,d,j)]:
            for name,v in small.items():
                np.testing.assert_allclose(v[-1],big[name][k],rtol=0,atol=1.e-7,err_msg=f'{i} {name}')
    print(len(indices),'independent 15-day windows verified',flush=True)
    q=np.flatnonzero(p.split.iloc[::N]=='val')
    replay=infer(full,q)
    with np.load(OUT/'oof.npz') as dev:
        for k,x in replay.items():
            np.testing.assert_allclose(x,dev[k][-len(q):],rtol=0,atol=1e-10)
    print(len(replay),'validation arrays verified with full panel',flush=True)

def audit():
    rec=locked()
    pool,controls=screen({k:historical_table(k) for k in TRACKS})
    assert rec['keys']==list(pool.index[pool.keep]) and controls==rec['controls']
    print('selection verified',rec['keys'],flush=True)
    p,news=load(True)
    check_windows(p,news)
    raw=pd.read_csv(ROOT.parent/'splits/test/prices.csv',dtype={'clean_ticker':str}).sort_values(KEY).reset_index(drop=True)
    raw.date=pd.to_datetime(raw.date).dt.as_unit('ns').dt.tz_localize('Asia/Shanghai')
    c=raw.close.to_numpy().reshape(-1,N)
    trade=raw.istrade.to_numpy().reshape(-1,N)==1
    valid=trade[:-1]&trade[1:]
    truth=np.log(c[1:]/c[:-1])
    assert valid.sum()==56658 and len(truth)==184
    for track in TRACKS:
        x=pd.read_parquet(OUT/f'{track}_all.parquet')
        assert x[KEY].equals(raw[KEY])
        prior=pd.read_parquet(OUT.parent/f'sprint16/filter_{track}_prediction.parquet')
        final=pd.read_parquet(OUT/f'{track}_prediction.parquet')
        assert prior[KEY].equals(x[KEY]) and final[KEY].equals(x[KEY])
        np.testing.assert_allclose(prior.prediction,x.prior,rtol=0,atol=1e-12)
        np.testing.assert_array_equal(final.prediction,x.selected)
        np.testing.assert_allclose(.5*(x.member0+x.member1),x.raw,rtol=0,atol=1e-13)
        u,v,knot=rec['style']
        np.testing.assert_allclose(np.sign(x.raw)*(u*np.minimum(abs(x.raw),knot)+
                                  v*np.maximum(abs(x.raw)-knot,0)),x.selected,rtol=0,atol=1e-13)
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

if __name__=='__main__':
    with threadpool_limits(limits=2):audit()
