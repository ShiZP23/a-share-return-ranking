"""Causal article-level polarity, subjects, publication time and intraday snapshots."""
import sys,json,re
import numpy as np
import pandas as pd
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'outputs/sprint18'
OUT.mkdir(exist_ok=True,parents=True)
sys.path[:0]=[str(ROOT),str(HERE.parent/'sprint15'),str(HERE.parent/'sprint16')]
from src.data import load_news,align_news_to_trading_day
from src.news_clean import deduplicate_news
from regimes import KEY,N,panel
TAPE=re.compile(r'涨停|跌停|盘中|报[0-9]|资金流|龙虎榜|涨超|跌超|指数|融资余额|融资买入|净买入|净卖出|大宗交易|ETF|主力|放量|股价|北向|收盘|融券|涨幅|跌幅|换手率|净流入|净流出')
EVENT=re.compile(r'净利|业绩|营收|收入|季报|年报|分红|回购|解禁|定增|增持|减持|盈利|亏损|预告|中标|签约|合同|收购|订单|重组|并购|产能|监管函|处罚|预增|预减|立案|扭亏|评级|调研|上调|下调')
GOOD=re.compile(r'预增|扭亏|超预期|增长|上调|中标|获批|签约|改善|突破|增持|回购|新高|利好|盈利|提价|斩获|修复')
BAD=re.compile(r'不及预期|预减|亏损|下降|下滑|下调|减持|终止|承压|处罚|立案|违规|风险|不确定|解禁|新低|澄清|否认|被查')
QUOTE=re.compile(r'(?:上涨|下跌)\s*[0-9.]+[%％][,，]报([0-9]+(?:\.[0-9]+)?)元/股')

def build(final):
    if final:
        from run18 import locked
        locked()
    p=panel(final)
    calendar=pd.DatetimeIndex(p.date.unique())
    raw=load_news(['val','test'] if final else ['train','val'],
        'newsid clean_ticker newstitle newssummary ticker_name newsts relevance emotionindicator emotionweight'.split())
    if final:
        raw=raw.loc[raw.newsts>p.loc[p.split.eq('val'),'date'].max()]
        p=p[p.split.eq('test')].reset_index(drop=True)
    outside=int((~raw.clean_ticker.isin(p.clean_ticker)).sum())
    raw=raw.loc[raw.clean_ticker.isin(p.clean_ticker)]
    frame=align_news_to_trading_day(raw,calendar)
    n=deduplicate_news(frame).reset_index(drop=True)
    count=len(frame)
    del raw,frame
    n['date']=n.aligned_date
    ix=pd.MultiIndex.from_frame(p[KEY]).get_indexer(pd.MultiIndex.from_frame(n[KEY]))
    days=calendar.get_indexer(n.date)
    assert (ix>=0).all() and (n.newsts<=n.date).all()
    assert (n.newsts[days>0]>calendar[days[days>0]-1]).all()
    age=(n.date-n.newsts).dt.total_seconds().to_numpy()/3600
    rel=n.relevance.fillna(0).to_numpy()
    emo=n.emotionindicator.to_numpy()
    assert np.isin(emo,[0,1,2]).all()
    polar=np.array([0.,1.,-1.])[emo]*n.emotionweight.fillna(0.).to_numpy()
    tape,event,lex,mention,quote=np.zeros((5,len(n)))
    for j,(title,body,name) in enumerate(n[['newstitle','newssummary','ticker_name']].fillna('').itertuples(index=False,name=None)):
        tape[j]=bool(TAPE.search(title))
        pos=body.find(name) if name else -1
        mention[j]=bool(name and name in title)
        text=title+' '+(body[max(0,pos-30):pos+75] if pos>=0 else body[:75])
        event[j]=bool(EVENT.search(text))
        lex[j]=np.tanh(.7*(len(GOOD.findall(text))-len(BAD.findall(text))))
        if age[j]<=5.5 and mention[j] and (hit:=QUOTE.search(title)):
            quote[j]=float(hit[1])
    def total(x):return np.bincount(ix,weights=x,minlength=len(p))
    weight=rel**2*(.45+.55*mention)
    sentiment=.65*polar+.35*lex
    result={}
    flags={'all':1.,'tape':tape,'event':event*(1-tape),'story':1-tape,
           'am':(age>5.5)*(1-tape),'live':(age<=5.5)*(1-tape),'late':(age<=2)*(1-tape)}
    for name,f in flags.items():
        a=weight*f
        mass=total(a)
        score=total(a*sentiment)/(mass+.35)
        result[name]=score
        result[name+'_cnt']=np.log1p(mass)
    result['disagree']=total(weight*abs(polar-lex))/(total(weight)+.35)
    result['polar']=total(weight*polar)/(total(weight)+.35)
    result['lex']=total(weight*lex)/(total(weight)+.35)
    result['spread']=np.sqrt((total(weight*sentiment**2)/(total(weight)+.35)-result['all']**2).clip(0))
    ids=np.flatnonzero(quote>0)
    ids=ids[np.lexsort((age[ids],ix[ids]))]
    top=ids[np.r_[True,np.diff(ix[ids])!=0]] if len(ids) else ids
    for k,v in [('quote',quote),('age',age)]:
        result[k]=np.zeros(len(p))
        result[k][ix[top]]=v[top]
    tag='test' if final else 'dev'
    pd.concat([p[KEY],pd.DataFrame(result)],axis=1).to_parquet(OUT/f'news_{tag}.parquet',index=False)
    info=dict(outside=outside,rows=len(p),aligned=count,kept=len(n),covered=int((total(weight)>0).sum()),events=int((result['event_cnt']>0).sum()),
              snapshots=len(top),latest=str(n.newsts.max()),first=str(n.newsts.min()),counts=np.bincount(emo).tolist())
    print(info)
    (OUT/f'news_{tag}.json').write_text(json.dumps(info,indent=2))

if __name__=='__main__':build('--test' in sys.argv)
