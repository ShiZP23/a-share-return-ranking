"""Incremental headline study using only headlines available by the close."""
import sys
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import Ridge
from setup_data import N, DEV, TEST, OUT, KEYS, load_prices, ranks, std, threadpool_limits
from src.data import load_news, align_news_to_trading_day
from src.news_clean import deduplicate_news
from regime import states

SAVE=OUT/'text'
SAVE.mkdir(exist_ok=True)


def documents(p,splits):
    raw=load_news(splits,columns=['newsid','clean_ticker','newsts','newstitle','ticker_name','relevance'])
    dates=pd.DatetimeIndex(p.date.unique())
    raw=raw[raw.clean_ticker.isin(p.clean_ticker.unique())]
    news=deduplicate_news(align_news_to_trading_day(raw,dates)).reset_index(drop=True)
    assert (news.newsts<=news.aligned_date).all()
    title=news.title_clean.str.replace(r'\d+(\.\d+)?','0',regex=True).str.replace(' ','',regex=False)
    names=news.ticker_name.fillna('').astype(str).str.replace(' ','',regex=False)
    # Separate identifiers from the content of announcements.
    text=[t.replace(k,'企') if k else t for t,k in zip(title,names)]
    news['date']=news.aligned_date
    idx=pd.MultiIndex.from_frame(p[KEYS]).get_indexer(pd.MultiIndex.from_frame(news[KEYS]))
    assert (idx>=0).all()
    age=(news.aligned_date-news.newsts).dt.total_seconds().to_numpy()/3600
    weight=news.relevance.fillna(.5).to_numpy().clip(.05,1)*np.where(age<5.5,1.,.60)
    print('Aligned headlines',len(news),'max timestamp',news.newsts.max(),flush=True)
    hv=HashingVectorizer(analyzer='char',ngram_range=(2,2),n_features=2**16,norm='l2',
                         alternate_sign=True,dtype=np.float32,lowercase=False)
    parts=[]
    # idx is sorted by stock, not by date; use a stable day-major aggregation.
    order=np.argsort(idx,kind='stable')
    for start in range(0,len(p),30000):
        stop=min(start+30000,len(p))
        sel=order[np.searchsorted(idx[order],start):np.searchsorted(idx[order],stop)]
        if not len(sel):
            parts.append(sparse.csr_matrix((stop-start,2**16),dtype=np.float32))
            continue
        a=hv.transform(text[i] for i in sel)
        group=sparse.csr_matrix((weight[sel].astype('f'),(idx[sel]-start,np.arange(len(sel)))),shape=(stop-start,len(sel)))
        z=(group@a).tocsr()
        norm=np.asarray(z.multiply(z).sum(1)).ravel()
        parts.append(z.multiply((1/np.sqrt(1+norm))[:,None]).tocsr())
    return sparse.vstack(parts).tocsr()


def fit(p,X,styles,fold):
    dates=p.date.unique().strftime('%Y-%m-%d')
    q=np.flatnonzero((dates>=fold['test_start'])&(dates<=fold['test_end']))
    h=np.arange(14,q[0]-1)
    valid=p.is_valid_target.to_numpy().reshape(-1,N)[h]
    y=p.target_log_ret.to_numpy().reshape(-1,N)[h]
    mask=valid&(abs(y)<.23)
    g=p.groupby(['split','clean_ticker'],sort=False)
    gap=np.log(g.open.shift(-1)/p.close).to_numpy().reshape(-1,N)[h]
    truth=np.stack([ranks(np.where(mask,a,0)) for a in [y,gap]],axis=2)
    risk=styles[h]
    resid=truth-risk@(np.linalg.pinv(risk)@truth)
    ids=(h[:,None]*N+np.arange(N))[mask]
    query=(q[:,None]*N+np.arange(N)).ravel()
    # The day preceding each fold is purged. All fitted samples precede each query.
    assert ids.max()<query.min()-N
    reg=Ridge(alpha=45,fit_intercept=False,solver='lsqr',tol=.002,max_iter=14)
    reg.fit(X[ids],resid[mask].astype('f'))
    raw=reg.predict(X[query]).reshape(len(q),N,2)
    out=p.iloc[query][KEYS].reset_index(drop=True)
    for j,k in enumerate(['text_close','text_gap']):
        out[k]=std(raw[:,:,j]).ravel()
    print(fold['name'],dates[h[-1]],len(out),flush=True)
    return out


def run(final):
    if final:
        from text_model import validate_rule
        validate_rule()
    splits=['train','val']+(['test'] if final else [])
    p=load_prices(splits).sort_values(KEYS).reset_index(drop=True)
    X=documents(p,splits)
    with threadpool_limits(limits=2):
        _,styles=states(p)
        if final:
            # The longer news panel must not change the last historical fold.
            ref=fit(p,X,styles,DEV[-1])
            stored=pd.read_parquet(SAVE/(DEV[-1]['name']+'.parquet'))
            np.testing.assert_allclose(ref.iloc[:,2:],stored.iloc[:,2:],rtol=1e-5,atol=1e-6)
        for f in TEST if final else DEV:
            fit(p,X,styles,f).to_parquet(SAVE/(f['name']+'.parquet'),index=False)


if __name__=='__main__':
    run('--test' in sys.argv)
