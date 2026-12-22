"""Predict centered cross-sectional style payoffs using market histories up to t."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from setup_data import mean, N, ranks, std, KEYS, prices

def states(p):
    def a(k):
        return p[k].fillna(0).to_numpy(float).reshape(-1,N)
    r=np.log1p(a('close_return').clip(-.2,.23))
    d=np.log((a('close')+1e-7)/(a('open')+1e-7)).clip(-.22,.22)
    volume=np.log1p(a('vol'))
    cost=np.log(a('close_nr').clip(.5))
    m=r.mean(axis=1,keepdims=True)
    v=np.sqrt(np.maximum(mean(r*r,15)-mean(r,15)**2,0))
    beta=(mean(r*m,15)-mean(r,15)*mean(m,15))/(mean(m*m,15)-mean(m,15)**2+.00005)
    def cov(a,b):
        return (ranks(a)*ranks(b)).mean(1,keepdims=True)
    styles=[v,beta,mean(volume+cost,15),cost,mean(r,15),mean(r,5)]
    def historic_cov(a,k):
        # Today's exposures and aggregate returns over k sessions are each
        # functions of t-14...t only, without overlapping historical betas.
        return cov(a,mean(r,k))
    states=[]
    disp=r.std(1,keepdims=True)
    spread=(r>0).mean(1,keepdims=True)
    shock=(abs(r)>.06).mean(1,keepdims=True)
    def level(x,k):
        return mean(x,k)/(mean(abs(x),15)+1e-6)
    for k in (1,5,15):
        states.extend([level(m,k),mean(spread,k),mean(disp,k),mean(shock,k),
                       mean(d,k).mean(1,keepdims=True),mean(r-d,k).mean(1,keepdims=True),
                       mean(abs(m),k),mean(m,k)*mean(disp,k)])
        states.extend([historic_cov(ex,k) for ex in styles[:4]])
    states.extend([level(disp,3),level(abs(m),3),cov(r,d-r),cov(r,volume-mean(volume,15)),
                   (volume-mean(volume,15)).mean(1,keepdims=True),
                   cov(r,mean(r,15)-r/15),cov(mean(r,3),mean(r,15)-mean(r,3)*.2)])
    # Ordered Gram-Schmidt. A stock's market sensitivity enters net of its volatility.
    ortho=[]
    for a in styles:
        b=ranks(a)
        for previous in ortho:
            b=b-(b*previous).mean(1,keepdims=True)*previous
        ortho.append((b-b.mean(1,keepdims=True))/(b.std(1,keepdims=True)+1e-7))
    return np.concatenate(states,axis=1),np.stack(ortho,axis=2)


def make(final=False):
    p=prices(final)
    s,g=states(p)
    return p,s,g


def change(info,fold):
    p,s,g=info
    dates=p.date.unique()
    t=dates.strftime('%Y-%m-%d')
    q=np.flatnonzero((t>=fold['test_start'])&(t<=fold['test_end']))
    h=np.arange(14,q[0]-1)
    valid=p.is_valid_target.to_numpy().reshape(-1,N)[h]
    label=p.target_log_ret.to_numpy().reshape(-1,N)[h]
    valid=valid & (np.abs(label)<.23)
    y=ranks(np.where(valid,label,0.))
    premia=(g[h]*(valid*y)[:,:,None]).sum(1)/valid.sum(1)[:,None].clip(1)
    keep=valid.sum(1)>N*.9
    h=h[keep]
    scaler=StandardScaler().fit(s[h])
    z=scaler.transform(s).clip(-2.5,2.5)
    model=Ridge(alpha=8*len(h)).fit(z[h],premia[keep])
    change=model.predict(z[q])-model.intercept_
    change=.8*np.tanh(change/.08)
    delta=(g[q]@change[...,None])[...,0]
    low=-(g[q,:,0]+.4*g[q,:,1])
    # Attenuate static low-risk style when the conditional premium reverses.
    tilt=change[:,0]+.4*change[:,1]
    return dict(adapt=delta,low=low,style_timing=-tilt[:,None]*low,
                style_rest=delta-(g[q,:,:2]@change[:,:2,None])[...,0])
