"""Independent raw scoring, support chronology, truncated-window and replay checks."""
from run19 import *
def window_audit(p):
    x,f=features(p[FIELDS])
    _,_,_,stored,hist=context(p.loc[p.split!='test'],'rolling',False,*read_dev())
    offset=0
    for i in range(5):
        if i==4:
            q,_=get_base(p,'fixed',True)
        else:
            q=np.load(OUT/f'fold{i}.npz')['q']
        ix=np.arange(q[0]-10,q[-1]+1)
        raw=forecast(x,i,ix)
        if i<4:
            with np.load(OUT/f'fold{i}.npz') as saved:
                for k in raw:np.testing.assert_allclose(raw[k],saved[k],atol=1e-12,rtol=0)
        full,stats=monitor(p[FIELDS],f,q,raw)
        if i<4:
            for small,large in [(full,stored),(stats,hist)]:
                for k,v in small.items():np.testing.assert_allclose(v,large[k][offset:offset+len(q)],atol=1e-12,rtol=0)
        for j,t in enumerate(q):
            cut=p.iloc[(t-14)*N:(t+1)*N][FIELDS]
            assert len(cut)==15*N and cut.date.max()==p.date.iloc[t*N]
            short,sf=features(cut)
            np.testing.assert_allclose(short[4:],x[t-10:t+1],rtol=0,atol=1e-7)
            # x and the frozen weights are identical. Only the 11 in-window forecasts are needed.
            xp={k:r[j:j+11] for k,r in raw.items()}
            single,mem=monitor(cut,sf,np.array([14]),xp)
            for small,fullset in [(single,full),(mem,stats)]:
                for k,v in small.items():np.testing.assert_allclose(v[0],fullset[k][j],atol=1e-9,rtol=0,err_msg=f'{t} {k}')
        offset+=len(q)
        print('fold',i,len(q),'windows and support trajectories correct',flush=True)
    assert offset==505
    return full,stats

def audit():
    rec=locked()
    book={k:history(k) for k in TRACKS}
    key,s=choose(book)
    assert key==rec['key'] and controls(book,s)==rec['controls']
    p=panel(True)
    testf,testm=window_audit(p)
    dev={}
    for track in TRACKS:
        p0=p[p.split!='test']
        q,b,a,f,m=context(p0,track,False,*read_dev())
        x,g=predict_one(a,f,m,key)
        dev[track]=(p0,q,x,g)
    assert list(calibration(dev)[0])==rec['style']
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
        old=pd.read_parquet(OUT.parent/f'sprint16/filter_{track}_prediction.parquet')
        final=pd.read_parquet(OUT/f'{track}_prediction.parquet')
        assert old[KEY].equals(x[KEY]) and final[KEY].equals(x[KEY])
        np.testing.assert_allclose(old.prediction,x.prior,rtol=0,atol=1e-12)
        np.testing.assert_array_equal(final.prediction,x.selected)
        a=mat(x.prior)
        score,g=predict_one(a,testf,testm,key)
        np.testing.assert_allclose(mat(x.selected),calibrated(score,g,rec['style']),atol=1e-12,rtol=0)
        gate=g[:,0]==0
        np.testing.assert_array_equal(mat(x.selected)[gate],a[gate])
        np.testing.assert_array_equal(mat(x.selected)[~gate],mat(x.no_fallback)[~gate])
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
        np.testing.assert_array_equal(d.gate,g[:-1,0])

if __name__=='__main__':
    with threadpool_limits(limits=2):audit()
