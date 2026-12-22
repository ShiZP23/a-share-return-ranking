"""Daily features for the fixed universe, using at most 15 close buckets."""
import numpy as np
import pandas as pd
from news18 import HERE,ROOT,OUT,N,KEY,panel
from regimes import PRICE,rank,z,avg,mat,sd,mu,cov,band,center,lag,threadpool_limits,RULE,get_base
from study15 import digest,evaluate,select
from replay import paired,summarize
import lab,filter16,json

def load(final):
    p=panel(final)
    paths=['dev','test'] if final else ['dev']
    news=pd.concat([pd.read_parquet(OUT/f'news_{k}.parquet') for k in paths],ignore_index=True)
    assert p[KEY].equals(news[KEY])
    return p,news

def build(frame,articles):
    assert list(frame)==PRICE and frame[KEY].equals(articles[KEY])
    def col(k):return mat(frame[k].fillna(0))
    def ln(a,b):return np.log(col(a).clip(.01)/col(b).clip(.01)).clip(-.22,.22)
    def n(k):return mat(articles[k])
    r=np.log1p(col('close_return').clip(-.23,.24))
    v=ln('close','vwap')
    d=ln('close','open')
    g=r-d
    span=ln('high','low')
    price=np.log(col('close_nr').clip(.5))
    money=np.log1p(col('vol'))+price
    lot=np.log1p(col('vol'))
    flow=lot-avg(lot)
    risk=np.sqrt((avg(r*r)-avg(r)**2).clip(0)).clip(.006,.06)
    tick=(.01/col('close_nr').clip(.5))
    noise=span.clip(.004)+tick
    loc=ln('close','low')/noise
    openloc=ln('open','low')/noise
    costloc=ln('vwap','low')/noise
    # Conditional surprises relative to other stocks of similar risk, activity and price.
    liquidity=rank(avg(money))
    size=rank(price)
    sigma=rank(risk)
    depth=rank(avg(money-np.log(span+.006)))
    m=mu(r)
    beta=rank((avg(r*m)-avg(m)*avg(r))/(avg(m*m)-avg(m)**2+.00006))
    phase=rank(flow)
    attrs=[liquidity,sigma,size,beta,rank(avg(r,5)),rank(avg(r)),phase]
    styles=np.stack([np.ones_like(r),*attrs,sigma*liquidity,size*sigma],axis=2)
    xt=styles.transpose(0,2,1)
    inv=np.linalg.solve(xt@styles+N*.12*np.eye(styles.shape[2])[None],xt)
    def idio(a):return a-(styles@(inv@a[:,:,None]))[:,:,0]
    intr=rank(d/risk)
    closing=rank(v/risk)
    rv=-z(intr+closing)
    surprise=z(-idio(z(risk**-.6*v)))
    pure=-z(idio(rank(v/noise)))
    # Opening/closing displacement relative to VWAP and to the high-low midpoint.
    auction=-z(rank(v/noise)-.5*rank((d-v)/noise))
    gap=rank(g/risk)
    ret=rank(r/risk)
    bounce=-z(center(v)/(span+.5*risk))
    path=-z(center(loc)-.4*center(costloc)-.2*center(openloc))
    quiet=band((.088-abs(r))/.045)
    stable=band(.6-.25*phase-.18*sigma)
    cheap=band(.55-.3*size)
    own=-avg(lag(rank(v))*rank(r),14)
    match=z(avg(lag(rank(d))*rank(g),14))
    visc=rank(avg(abs(v)/(span+.005)))
    # Industry-free peer projection from 14 prior cross-sections, excluding the ticker itself.
    def peers(a):
        u=rank(r)
        x=np.stack([np.roll(u,j,axis=0) for j in range(1,15)],axis=2)
        x[:14]=0
        x-=x.mean(2,keepdims=True)
        x/=np.sqrt((x*x).sum(2,keepdims=True)+1.e-6)
        aa=rank(a)
        return z((x@(x.transpose(0,2,1)@aa[:,:,None]))[:,:,0]-(x*x).sum(2)*aa)
    peer=peers(v)
    local=z(-closing+.55*peer)
    # News sentiment inconsistent with already observed prices.
    event,story,tape=n('event'),n('story'),n('tape')
    morning,live,late=n('am'),n('live'),n('late')
    att=n('story_cnt')
    burst=att-avg(att)
    strength=band(att)
    novelty=band(.3+.65*burst)
    surprise_news=story-avg(story)
    excess=story-.32*strength*np.tanh(ret)
    conflict=-ret*band(-story*ret)
    muted=story/(1+abs(ret))
    update=live-morning
    quote=n('quote')
    drift=np.log(col('close_nr').clip(.01)/quote.clip(.01))
    observed=(quote>0)&(abs(drift)<.18)
    snap=np.where(observed,(drift/risk).clip(-3,3),0)
    headline=z(event+late+.4*morning)
    echo=z(excess*novelty+.4*conflict+.25*late)
    noinfo=rv*(1-strength)
    gapnews=morning*gap
    intrnews=live*intr
    volume=rank(avg(abs(r)/(span+.008)))
    # Use feature groups separately so news, price interactions and their combination are identifiable.
    base=dict(gap=gap,intr=intr,closing=closing,ret=ret,flow=phase,risk=sigma,depth=depth,price=size,
              beta=beta,short=rank(avg(r,3)),medium=rank(avg(r,10)),loc=z(loc),costloc=z(costloc),
              opening=z(openloc),volume=volume,volrank=rank(span/risk),spike=z(abs(r)/risk))
    text=dict(event=event,story=story,tape=tape,morning=morning,live=live,late=late,
              allcnt=n('all_cnt'),storycnt=att,burst=burst,disagree=n('disagree'),polar=n('polar'),
              lex=n('lex'),spread=n('spread'),surprise=surprise_news,excess=excess,
              conflict=conflict,muted=muted,revision=update,snap=snap,age=snap*n('age'),
              opening=gapnews,day=intrnews,chase=late*closing,under=event/(1+abs(ret)),
              stale=tape*ret,noinfo=noinfo,delay=avg(story,3),slow=avg(event,5),
              priceonly=rv*band(n('tape_cnt')),div=story*phase,mismatch=echo,
              clash=event*np.tanh(-ret*event),fundamental=event*novelty)
    micro=dict(auction=auction,surprise=surprise,pure=pure,local=local,peer=peer,path=path,
               bounce=bounce,match=match,own=own,visc=visc,delta=rank((d-v)/risk),
               gapday=gap*intr,openclose=intr*closing,absgap=abs(gap),delay=rank(lag(v)),
               shadow=rank(loc+openloc-1),skew=rank(costloc-.5),accel=rank(v-(d-v)*.5),
               quiet=rv*quiet,trend=rank(avg(d,5)),prior=rank(avg(v,3)),bias=rank(avg(g,10)))
    for k,a in dict(cheap=size,depth=depth,volatile=sigma,shock=phase,elastic=own,
                    noise=visc,active=liquidity,split=beta,signal=rank(abs(r)),jump=abs(gap)).items():
        for tag,x in dict(close=closing,day=intr,gap=gap,path=path).items():
            micro[tag+'_'+k]=a*x
    assert np.isfinite(np.array(list(text.values()))).all()
    def matrix(f):return np.stack([v.clip(-5,5) for v in f.values()],axis=2).astype('f')
    gates=dict(rv=rv,bounce=bounce,pure=pure,local=local,surprise=surprise,path=path,auction=auction,
               cheap=cheap,stable=stable,quiet=quiet,headline=headline,echo=echo,story=story,
               strength=strength,depth=depth,phase=phase,own=own,sigma=sigma,noise=visc,ret=ret,
               spread=sd(r),market=m,regime=(m>0)*2+(sd(r)>.018).astype(int))
    return dict(base=matrix(base),news=matrix(text),stock=matrix(micro)),gates

def prior(p,q,b,track):
    s,h=lab.subset(*lab.features(p[PRICE]),q)
    stats=json.loads((OUT.parent/'sprint16/scaler.json').read_text())
    key=json.loads((OUT.parent/'sprint16/filter_lock.json').read_text())['choice'][track]
    return dict(filter16.signals(s,h,stats,b,key))[key]
