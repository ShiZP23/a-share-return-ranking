"""Recompute labels directly from teacher files, independent Spearman, and timing checks."""
import json
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.feature_extraction.text import HashingVectorizer
from articles import ROOT, OUT, N, KEY, rule
from signals import inputs, px, graph, mean, mat
from contest import choose, REFS

def audit(part,frozen):
    raw=pd.read_csv(ROOT.parent/f'splits/{part}/prices.csv',dtype={'clean_ticker':str}).sort_values(KEY).reset_index(drop=True)
    raw.date=pd.to_datetime(raw.date).dt.as_unit('ns').dt.tz_localize('Asia/Shanghai')
    c=mat(raw.close)
    trade=mat(raw.istrade)==1
    valid=trade[:-1]&trade[1:]
    y=np.log(c[1:]/c[:-1])
    valid&=np.isfinite(y)
    frame=pd.read_parquet(OUT/f'predictions_{part}.parquet')
    joint=pd.read_parquet(OUT/f'compact_{part}.parquet')
    cols=frozen['models']
    assert list(frame.columns)==KEY+cols and raw[KEY].equals(frame[KEY]) and raw[KEY].equals(joint[KEY])
    for ref in REFS:
        np.testing.assert_allclose(joint[ref+'_selected'],frame[frozen['selected'][ref]],rtol=0,atol=1e-14)
        np.testing.assert_allclose(joint[ref+'_joint']-joint[ref+'_selected'],frame[frozen['bias'][ref]]-frame[ref],rtol=0,atol=1e-14)
    decomposition={}
    for mode,df in [('menu',frame),('compact',joint),('solo',pd.read_parquet(OUT/f'signals_{part}.parquet'))]:
        assert df[KEY].equals(raw[KEY])
        data=df.iloc[:,2:].to_numpy()
        if mode=='solo': data=data*.0005
        assert np.isfinite(data).all()
        data=data.reshape(len(c),N,-1)[:-1]
        err=data-y[:,:,None]
        mse=(err[valid]**2).mean(0)
        all_ic=[]
        for a,b,v in zip(data,y,valid):
            g=rankdata(a[v],axis=0)
            r=rankdata(b[v])
            g-=g.mean(0)
            r-=r.mean()
            all_ic.append((r[:,None]*g).sum(0)/np.sqrt((g*g).sum(0)*(r*r).sum()))
        daily=np.array(all_ic)
        tbl=pd.read_csv(OUT/f'{mode}_{part}.csv',index_col=0).loc[df.columns[2:]]
        np.testing.assert_allclose(tbl.ic,daily.mean(0),rtol=0,atol=1e-12)
        np.testing.assert_allclose(tbl.mse,mse,rtol=0,atol=1e-14)
        if mode=='compact':
            # Best possible daily scalar after observing outcomes. Diagnostic only.
            mu=np.where(valid[:,:,None],err,0).sum(1)/valid.sum(1)[:,None]
            floor=((err-mu[:,None,:])[valid]**2).mean(0)
            for k,start,end in zip(tbl.index,mse,floor):
                decomposition[k]=dict(mse=start,daily_shift_floor=end,share=1-end/start)
            for ref in REFS:
                np.testing.assert_allclose(tbl.loc[ref+'_joint','ic'],tbl.loc[ref+'_selected','ic'],atol=1e-12)
        if mode=='menu':
            monthly=pd.DataFrame(daily,columns=tbl.index).groupby(raw.date.iloc[::N].dt.strftime('%Y-%m').to_numpy()[:-1]).mean()
            np.testing.assert_allclose(monthly,pd.read_csv(OUT/f'months_{part}.csv',index_col=0),rtol=0,atol=1e-12)
            if part=='val':
                for ref in REFS:
                    assert choose(tbl,monthly,ref)[0]==frozen['selected'][ref]
                    names=[ref]+[k for k in tbl.index if k.startswith(ref+'__bias_')]
                    diff=(err[:,:,[tbl.index.get_loc(k) for k in names]]**2)
                    perday=pd.DataFrame(np.where(valid[:,:,None],diff,0).sum(1),columns=names)
                    bymo=perday.groupby(raw.date.iloc[::N].dt.month.to_numpy()[:-1]).sum()
                    viable=[ref]+[k for k in names if (bymo[k]<bymo[ref]).sum()>=3]
                    assert tbl.loc[viable,'mse'].idxmin()==frozen['bias'][ref]
        print(part,mode,len(tbl),len(daily),int(valid.sum()),'checked',flush=True)
    (OUT/f'decomposition_{part}.json').write_text(json.dumps(decomposition,indent=2))

def windows():
    p,n=inputs(True)
    # Only raw fields on 15 trading days are needed at each query.
    ids=np.flatnonzero(mat(p.split.eq('test'))[:,0])
    features=px(p)
    focus=HashingVectorizer(analyzer='char',ngram_range=(2,2),n_features=65536,
                            dtype=np.float32,lowercase=False,norm='l2')
    start=(ids[0]-14)*N
    X=focus.transform(n.focus.iloc[start:])
    g=graph(X,{k:v[start:] for k,v in features.items()},n.iloc[start:])
    tests=['count','tsent','tchange','tone','bsent','bchange','conflict','revision']
    historic={k:mean(n[k]) for k in tests}
    for j,i in enumerate(ids):
        cut=slice((i-14)*N,(i+1)*N)
        short=px(p.iloc[cut])
        for k,x in short.items():
            np.testing.assert_allclose(x[-N:],features[k][i*N:(i+1)*N],atol=1e-10)
        for k in tests:
            np.testing.assert_allclose(mat(n[k].iloc[cut].to_numpy(float)).mean(0),historic[k][i*N:(i+1)*N],atol=1e-10)
        if j%20==0 or j==len(ids)-1:
            sub=graph(X[j*N:(j+15)*N],short,n.iloc[cut])
            for k,x in sub.items():
                np.testing.assert_allclose(x[-N:],g[k][(j+14)*N:(j+15)*N],atol=1e-6)
    print(len(ids),'15-day price and news windows checked, 11 focus graph slices checked')

if __name__=='__main__':
    frozen=rule()
    for part in ('val','test'): audit(part,frozen)
    windows()
