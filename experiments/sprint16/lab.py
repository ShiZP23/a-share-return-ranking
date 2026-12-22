"""Reversal, multi-day drift, participation and within-window change points."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import rankdata
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'sprint15'))
from regimes import (ROOT,N,KEY,RULE,PRICE,mat,panel,get_base,z,rank,band,avg,mu,
                     sd,center,cov,threadpool_limits)
from study15 import evaluate,metrics,select,digest
from replay import summarize,paired
OUT=ROOT/'outputs/sprint16'
OUT.mkdir(exist_ok=True,parents=True)

def windows(x,k=15):
    return np.moveaxis(np.lib.stride_tricks.sliding_window_view(x,k,axis=0),-1,1)

def structural(r,d,v,gap,span,lot,share):
    # Daily primitives only. Contrast adjacent segments inside each 15-date block.
    rr=rank(r)
    features=np.hstack([sd(r),sd(d),sd(gap),sd(v),mu(span),mu(lot),mu(r>0),
                        (share**2).sum(1,keepdims=True),cov(rr,rank(lot)),
                        cov(rank(d),rank(gap)),cov(rank(v),rank(d)),mu(abs(r)>.045)])
    w=windows(features)
    w=(w-w.mean(1,keepdims=True))/(w.std(1,keepdims=True)+1.e-10)
    strength=[]
    for k in range(3,13):
        a=w[:,-k:].mean(1)-w[:,:-k].mean(1)
        strength.append((k*(15-k)/15*(a*a)).mean(1))
    dist=np.column_stack(strength)
    chosen=dist.argmax(1)+3
    # Compare directions of standardized return panels without estimating a 308x308 inverse.
    u=windows(rr)
    gram=(u@np.swapaxes(u,1,2))/N
    def coherence(a):
        i,j=np.triu_indices(a.shape[1],1)
        return (a[:,i,j]**2).mean(1)
    early=coherence(gram[:,:9,:9])
    late=coherence(gram[:,9:,9:])
    overlap=(gram[:,:9,9:]**2).mean((1,2))
    return dict(breaks=dist.max(1)[:,None],length=chosen[:,None],rotation=((early+late)/2-overlap)[:,None],
                contagion=(late-early)[:,None])

def features(frame):
    assert list(frame)==PRICE
    def col(k):return mat(frame[k].fillna(0))
    def ret(a,b):return np.log(col(a).clip(1e-6)/col(b).clip(1e-6)).clip(-.23,.23)
    r=np.log1p(col('close_return').clip(-.23,.24))
    d=ret('close','open')
    v=ret('close','vwap').clip(-.2,.2)
    g=r-d
    span=ret('high','low')
    lot=np.log1p(col('vol'))
    money=col('vol')*col('close_nr')
    share=money/money.sum(1,keepdims=True).clip(1)
    states=structural(r,d,v,g,span,lot,share)
    a=slice(14,None)
    # All return memories are recomputed within this window, not averages of rolling signals.
    vol=np.sqrt(np.maximum(0,avg(r*r)-avg(r)**2)).clip(.007,.055)
    def contrarian(t):return z(-np.tanh(center(t)/vol))
    rev_d,rev_v=contrarian(d),contrarian(v)
    rev=z(rev_d+rev_v)
    quiet=band((.09-abs(r))/.055)
    def past(x,k):return (avg(x,k+1)*(k+1)-x)/k
    trend=rank(past(r,10)/vol)
    short=rank(past(r,4)/vol)
    mid=rank(past(d,10)/vol)
    jump=rank(past(g,10)/vol)
    speed=past(r,10)/(past(abs(r),10)+1.e-5)
    # Analogues of inventory pressure, cost and crowding. No actual positions are observed.
    shares=rank(np.log(share.clip(1.e-10)))
    unexpected=rank(lot-past(lot,10))
    shift=rank(avg(share,3)/(avg(share)+1.e-9))
    direction=rank(r)
    crowded=z(.35*shares+.35*unexpected+.30*shift)
    signed=z(avg(direction*(1+np.tanh(shares)),5))
    ownership=avg((direction>0)*share)/(avg(share)+1e-9)
    cost=np.log(col('close').clip(.01)/(avg(col('vwap')*col('vol'))/(avg(col('vol'))+.000001)).clip(.01))
    noise=rank(span/(abs(d)+.004))
    liq=rank(np.log1p(money)-np.log(.005+span))
    aligned=z(trend*direction)
    conf=band(.5+.25*crowded+.2*aligned-.18*noise)
    persistence=z(.4*trend+.35*short+.25*rank(speed))
    hot=z(.5*signed+.25*rank(ownership)+.25*rank(cost/vol))
    surprise=z((d-v)/vol)
    # Avoid collapsing the momentum sleeve into a negative multiple of today's reversal.
    def residual(x,y):
        return z(x-y*cov(y,x)/cov(y,y).clip(.01))
    momentum=residual(persistence,rev)
    volume_mom=residual(z(past(direction*rank(np.diff(lot,axis=0,prepend=lot[:1])),8)),rev)
    pressure=residual(-hot,rev)
    active=band(.5+crowded/2)
    candidates=dict(mix=rev,vwap=rev_v,intra=rev_d,drift=momentum,follow=volume_mom,
        path=residual(mid,rev),overnight=residual(jump,rev),pullback=z(momentum*(direction*momentum<0)),
        chase=z(quiet*(rev*(1-conf)+.65*momentum*conf)),
        trend=z(quiet*(rev*band(1-abs(speed))+.7*momentum*abs(speed))),
        quiet=z(quiet*rev*(1-active)),busy=z(quiet*rev*active),cost=pressure,
        friction=z(rev*(1-.38*liq)*quiet),unwind=z(quiet*(rev*active+.35*pressure)),
        divergence=z(quiet*(rev_v+.32*surprise*active)),inventory=z(quiet*(rev+.38*pressure)),
        crowdtrend=z(quiet*(rev*(1-active)+.5*volume_mom*active)),
        balanced=z(quiet*(rev+.24*momentum+.25*pressure)),wick=z(rev_v*band(.6+.25*noise)))
    # Accumulated return pressure after unusually large changes in participation.
    # Differences use one preceding day, so 12 historical contributions need 14 sessions.
    volume_change=rank(np.diff(lot,axis=0,prepend=lot[:1]))
    share_change=rank(np.diff(share,axis=0,prepend=share[:1]))
    for label,day in [('total',r),('day',d),('late',v),('gap',g)]:
        y=rank(day)
        for k in (3,8,12):
            candidates[label+str(k)]=residual(-rank(past(y*volume_change,k)),rev)
        candidates[label+'share']=residual(-rank(past(y*share_change,8)),rev)
        candidates[label+'level']=residual(-rank(past(y*shares,8)),rev)
    candidates['flow']=z(candidates['total8']+candidates['day8']+candidates['lateshare'])
    candidates['release']=z(candidates['flow']+pressure)
    candidates['continuation']=-pressure
    # Directional forecasting competition on the last 14 realized daily pairs.
    R=windows(rank(r))
    reversal=-.5*(windows(rank(d))+windows(rank(v)))
    def competition(s):
        return np.mean(s[:,:-1]*R[:,1:],axis=2)
    lead=competition(reversal)
    # Momentum scores at each past close use at most three observations available inside the window.
    cs=R.cumsum(1)
    cs[:,3:]-=cs[:,:-3].copy()
    follow=competition(cs/(cs.std(2,keepdims=True)+1e-6))
    for k,x in [('revert',lead),('drift',follow),('advantage',lead-follow)]:
        states[k]=x.mean(1,keepdims=True)
        states[k+'fast']=x[:,-4:].mean(1,keepdims=True)
    def win(x):return avg(x)[a]
    states.update(gap=win(sd(g)/(sd(d)+.001)),disp=win(sd(r)),flow=win(mu(lot)),
                  capital=win(mu(np.log1p(money))),impact=win(mu(money)/(mu(span)+.005)),
                  burst=(avg(mu(lot),3)-avg(mu(lot)))[a],slope=(avg(sd(r),3)/(avg(sd(r))+.001))[a],
                  top=win(np.sort(share,axis=1)[:,-31:].sum(1,keepdims=True)),
                  hhi=win((share**2).sum(1,keepdims=True)),
                  turnover=win(cov(direction,shares)),herding=win(abs(cov(direction,shares))),
                  skew=win(abs(mu(direction*share)*N)),peaks=win(mu(abs(r)>.05)),
                  unchanged_open=win(mu(abs(g)<.0001)),breadth=win(mu(r>0)),
                  today_top=np.sort(share,axis=1)[a,-31:].sum(1,keepdims=True),
                  today_net=(share*direction).sum(1,keepdims=True)[a])
    # After a possible break, re-estimate the local environment on its last segment.
    weights=np.arange(15)[None,:]>=15-states['length']
    for k,x in [('disp',sd(r)),('gap',sd(g)/(sd(d)+.001)),('flow',mu(lot))]:
        states['reset_'+k]=(windows(x)[:,:,0]*weights).sum(1,keepdims=True)/states['length']
    results={k:x[a] for k,x in candidates.items()}
    assert all(np.isfinite(x).all() for x in [*states.values(),*results.values()])
    return results,states

def fit_states(p,H):
    dates=p.date.iloc[14*N::N].dt.year.to_numpy()
    h=np.flatnonzero(dates<=2023)
    assert len(h)==353
    # Quantile calibration sees 2022-23 inputs only. No return labels are needed.
    return {k:np.quantile(a[h,0],[.1,.25,.5,.75,.9]).tolist() for k,a in H.items()}

def subset(S,H,q):
    assert q.min()>=14
    return tuple({k:x[q-14] for k,x in group.items()} for group in [S,H])

def gates(h,stats):
    def scale(k):
        lo,l,med,u,hi=stats[k]
        return ((h[k]-med)/max((u-l)/1.35,1e-7)).clip(-3,3)
    spread=(h['disp']-.018)/.006
    jump=(h['gap']-.395)/.085
    baseline=(spread+jump)/2
    change=band(.25+.32*scale('breaks')+.22*scale('rotation'))
    reset=((h['reset_disp']-.018)/.006+(h['reset_gap']-.395)/.085)/2
    fresh=baseline+change*(reset-baseline)
    competition=(h['advantage']+.6*h['advantagefast'])/.18
    priority=(h['revert']+.4*h['revertfast']-.02)/.10
    concentration=(scale('top')+scale('hhi'))/2
    crowded=.4*concentration+.3*scale('herding')+.3*scale('skew')
    liquidity=.6*((h['capital']-13.72)/.25)+.4*((h['flow']-10.78)/.24)
    flux=band(.25+.25*scale('rotation')+.18*scale('contagion'))
    return dict(open=baseline,duel=competition,feedback=priority,
        contested=.7*baseline+.3*competition,confirm=.65*baseline+.35*priority,
        crowded=crowded,liquid=liquidity,participation=.65*baseline+.35*liquidity,
        thin=.65*baseline-.35*crowded,hot=.65*baseline+.35*crowded,
        skew=.65*baseline+.35*scale('herding'),concentration=.6*baseline+.4*concentration,
        turnover=.65*baseline+.35*scale('turnover'),reset=fresh,breakout=baseline+change-.4,
        calm=baseline-.9*change,rotate=baseline+.7*(flux-.4),hedge=baseline-.7*(flux-.4),
        shock=.65*fresh+.35*priority,
        joint=.55*fresh+.25*liquidity+.2*competition,
        joint_hot=.6*fresh+.2*crowded+.2*priority,joint_thin=.6*fresh-.2*crowded+.2*priority,
        consensus=.45*baseline+.2*fresh+.2*competition+.15*liquidity)
