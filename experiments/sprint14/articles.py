"""Aggregate supplied articles at their first available close. No prices or labels used."""
from pathlib import Path
import sys, re, json, hashlib
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from src.data import load_prices, load_news, align_news_to_trading_day
from src.news_clean import deduplicate_news
OUT=ROOT/'outputs/sprint14'
OUT.mkdir(exist_ok=True,parents=True)
KEY=['date','clean_ticker']
N=308
WORDS={
'pos':'增长 上升 上调 增加 提高 扭亏 改善 预增 利好 超预期 增持 买入 反弹 创新高 净流入 涨停 净买入',
'neg':'下滑 下跌 降低 减少 下降 下调 转亏 亏损 预减 不及预期 减持 承压 净流出 跌停 创新低 净卖出',
'future':'计划 预计 有望 拟 目标 预期 将于 或将 预测',
'doubt':'风险 波动 不确定 澄清 尚未 暂无 传闻 否认 终止',
'deal':'签约 中标 合同 订单 合作 投产 项目 收购 重组',
'earn':'净利润 营收 营业收入 扣非 业绩 同比 环比 季报 年报 毛利率',
'cash':'分红 派发 派息 除权 除息 分配 利润分配',
'issue':'回购 增发 配售 解禁 质押 融资融券 股权激励',
'law':'处罚 违规 调查 立案 涉嫌 诉讼 监管函 警示函',
'flow':'主力 龙虎榜 北向资金 融资余额 资金流向 换手率 大宗交易 盘中 尾盘',
'analyst':'研报 评级 调研 券商 机构 分析师',
}
LOOKUP={w:i for i,x in enumerate(WORDS.values()) for w in x.split()}
LEX=re.compile('|'.join(sorted(LOOKUP,key=len,reverse=True)))
NUM=re.compile(r'(增长|下降|减少|下滑|上升|增加|降低|同比|环比|上涨|下跌|涨幅|跌幅|涨|跌)?[约为达了：: ]{0,2}([+\-]?\d{1,5}(?:\.\d+)?)\s*[%％]')
DOWN={'下降','减少','下滑','降低','下跌','跌幅','跌'}
DIG=re.compile(r'[0-9]+(?:[.,]\d+)*')
CLEAN=re.compile(r'\s+|[，。：、；【】（）()《》"“”]')
def lexical(t):
    counts=[0]*len(WORDS)
    for w in LEX.findall(t):
        counts[LOOKUP[w]]+=1
    return counts

def get_numbers(t):
    hits=NUM.findall(t)
    sign=sum((-1 if k in DOWN else 1)*max(-100,min(100,float(x))) for k,x in hits if k)
    return len(hits),sign/100

def masked(t,name):
    if name:
        t=t.replace(name,'企')
    return DIG.sub('0',CLEAN.sub('',t))

def prices(final):
    splits=['train','val']+(['test'] if final else [])
    p=load_prices(splits).sort_values(KEY).reset_index(drop=True)
    assert p.groupby('date').size().eq(N).all() and not p.duplicated(KEY).any()
    return p

def manifest():
    return {f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in HERE.glob('*.py') if f.stem in ['articles','signals','contest']}

def rule():
    x=json.loads((OUT/'freeze.json').read_text())
    assert x['source']==manifest()
    return x

def build(final):
    if final: rule()
    p=prices(final)[KEY+['split']]
    parts=['val','test'] if final else ['train','val']
    cols='newsid clean_ticker newstitle newssummary ticker_name newsts relevance emotionindicator'.split()
    raw=load_news(parts,columns=cols)
    dates=pd.DatetimeIndex(p.date.unique())
    raw=raw[raw.clean_ticker.isin(p.clean_ticker.unique())]
    if final:
        raw=raw[raw.newsts>p.loc[p.split.eq('val'),'date'].max()]
        p=p[p.split.eq('test')].reset_index(drop=True)
    frame=align_news_to_trading_day(raw,dates)
    del raw
    news=deduplicate_news(frame).reset_index(drop=True)
    del frame
    news['date']=news.aligned_date
    ix=pd.MultiIndex.from_frame(p[KEY]).get_indexer(pd.MultiIndex.from_frame(news[KEY]))
    assert (ix>=0).all() and (news.newsts<=news.date).all()
    order=dates.get_indexer(news.date)
    assert (news.newsts[order>0]>dates[order[order>0]-1]).all()
    age=(news.date-news.newsts).dt.total_seconds().to_numpy()/3600
    rel=news.relevance.to_numpy()
    weight=rel*np.where(age<=5.5,1,.65)
    # Select the most relevant recent item, breaking ties deterministically.
    ids=np.lexsort((np.arange(len(ix)),age,-weight,ix))
    top=ids[np.r_[True,np.diff(ix[ids])!=0]]
    keep=np.zeros(len(ix),bool)
    keep[top]=True
    print('kept',len(news),'covered',len(top),flush=True)
    a=np.empty((len(ix),2*len(WORDS)+6),dtype='f')
    docs={k:['']*len(p) for k in ('title','lead','focus','tail')}
    for j,(t,b,n) in enumerate(news[['newstitle','newssummary','ticker_name']].fillna('').itertuples(index=False,name=None)):
        b=b.replace(t,'') if t else b
        pos=b.find(n) if n else -1
        a[j]=lexical(t)+lexical(b)+list(get_numbers(t))+list(get_numbers(b))+[len(b),pos>=0]
        if keep[j]:
            k=ix[j]
            docs['title'][k]=masked(t,n)
            docs['lead'][k]=masked(b[:112],n)
            docs['tail'][k]=masked(b[-112:],n)
            start=max(0,pos-45) if pos>=0 else max(0,(len(b)-140)//2)
            docs['focus'][k]=masked(b[start:start+140],n)
        if j and j%150000==0: print(j,flush=True)
    def total(x): return np.bincount(ix,weights=x,minlength=len(p))
    den=total(weight)
    def avg(x): return total(weight*x)/np.maximum(.01,den)
    out=dict(count=total(np.ones_like(age)),late=avg(age<=2),intraday=avg(age<=5.5),
             relevance=avg(rel),tone=avg(news.emotionindicator.to_numpy()-1))
    for k,prefix in enumerate(('t','b')):
        block=a[:,k*len(WORDS):(k+1)*len(WORDS)]
        for i,w in enumerate(WORDS):
            out[prefix+w]=avg(np.minimum(block[:,i],4))
        val=(block[:,0]-block[:,1])/(1+block[:,0]+block[:,1])
        out[prefix+'sent']=avg(val)
        out[prefix+'spread']=np.sqrt(np.maximum(0,avg(val**2)-avg(val)**2))
        out[prefix+'late']=avg(val*(age<=2))
        out[prefix+'pre']=avg(val*(age>5.5))
        out[prefix+'pct']=avg(np.minimum(10,a[:,-6+2*k]))
        out[prefix+'change']=avg(np.clip(a[:,-5+2*k],-3,3))
        if not k: title=val
    out.update(length=avg(np.log1p(a[:,-2])),mention=avg(a[:,-1]),conflict=avg(val*title<0),
               revision=avg(val-title),divergence=avg(abs(val-title)),signed_news=avg(val*(a[:,-1]>0)))
    name='test' if final else 'dev'
    pd.concat([p[KEY],pd.DataFrame(out,dtype='f'),pd.DataFrame(docs)],axis=1).to_parquet(OUT/f'articles_{name}.parquet',index=False)
    info=dict(articles=len(ix),covered=len(top),rows=len(p),last=str(news.newsts.max()),
              mentioned=int(a[:,-1].sum()),disagreement=int((val*title<0).sum()),
              percentages=int((a[:,-4]>0).sum()),empty=int((a[:,-2]==0).sum()))
    (OUT/f'coverage_{name}.json').write_text(json.dumps(info,indent=2))
    print(info,flush=True)

if __name__=='__main__': build('--test' in sys.argv)
