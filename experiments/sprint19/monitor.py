"""Compute rolling diagnostic scores without reading a prediction made before the window."""
from law19 import *
def law(raw):
    up,dn=raw['up'],raw['down']
    mass=np.maximum(up+dn,1)
    u,d=up/mass,dn/mass
    ev=u*raw['pos']-d*raw['neg']
    # Project five marginal exceedance estimates onto decreasing order by rearrangement.
    q=np.sort(np.stack([raw['q'+str(i)] for i in [10,25,50,75,90]]),axis=0)[::-1]
    ordinal=.05+.125*(q[0]+q[4])+.20*(q[1]+q[3])+.25*q[2]
    assert np.all((q>=0)&(q<=1)) and (u+d<=1.000000001).all()
    return dict(prob=z(u-d),pay=z(ev),middle=z(q[2]),cdf=z(ordinal),risk=z(q[4]+1-q[0]),
                tails=z(q[4]+q[0]),ord=z(raw['ord']),cash=z(raw['ret']),
                blend=z(z(ordinal)+z(ev)+z(raw['ord'])+z(raw['ret'])),
                skew=z(z(ordinal)-z(ev)),odds=z((u-d)/(raw['pos']+raw['neg']).clip(.005)),
                upside=z(raw['pos']-raw['neg']),ev=ev)
def ranks(x,ok):
    r=rankdata(np.where(ok,x,np.nan),axis=1,nan_policy='omit')
    v=np.nan_to_num(r-(ok.sum(1,keepdims=True)+1)*.5)
    return v/np.sqrt((v*v).mean(1,keepdims=True)).clip(.00001)

def monitor(prices,factors,q,raw):
    assert list(prices)==FIELDS and np.all(np.diff(q)==1) and q[0]>=14
    ix=np.arange(q[0]-10,q[-1]+1)
    f={k:v[ix] for k,v in factors.items()}
    f.update(law(raw))
    close=mat(prices.close)[ix]
    traded=mat(prices.istrade)[ix]==1
    y=np.log(close[1:]/close[:-1])
    ok=traded[1:]&traded[:-1]&np.isfinite(y)
    yr=ranks(y,ok)
    # Proxy for the inherited ranker with the same short lookback as each candidate.
    # Outcomes end at today's close and include no information after that close.
    proxy=z(f['blend']+.45*f['rev']+.25*f['dry'])
    base=ranks(proxy[:-1],ok)
    prior_ic=cov(base,yr)
    def memory(x):
        return np.lib.stride_tricks.sliding_window_view(x[:,0],10).copy()
    out={};signals={k:v[10:] for k,v in f.items()}
    for k,x in f.items():
        if k=='ev':continue
        r=ranks(x[:-1],ok)
        ic=cov(r,yr)
        residual=ic-cov(r,base)*prior_ic
        gain=cov(ranks((proxy+.30*x)[:-1],ok),yr)-prior_ic
        # Approximate MSE skill versus the distribution mean. Insensitive to market shifts.
        diff=np.where(ok,y-f['ev'][:-1],0)
        change=(2*r*diff*.0002-(r*.0002)**2).sum(1,keepdims=True)*1e6/ok.sum(1,keepdims=True)
        out[k]=np.stack([memory(a) for a in [ic,residual,gain,change]],axis=1)
    signals['spread']=sd(np.log1p(mat(prices.close_return.fillna(0))[q].clip(-.23,.24)))
    signals['state']=2*(mu(mat(prices.close_return.fillna(0))[q].clip(-.23,.24))>0)+(signals['spread']>.018).astype(int)
    return signals,out

def pack(p,final=False):
    x,f=features(p[FIELDS])
    if final:
        q,_=get_base(p,'fixed',True)
        raw=forecast(x,4,np.arange(q[0]-10,q[-1]+1))
        return q,*monitor(p[FIELDS],f,q,raw)
    slots=[];days=[]
    for i in range(4):
        with np.load(OUT/f'fold{i}.npz') as data:
            q=data['q']
            slots.append(monitor(p[FIELDS],f,q,data));days.extend(q)
    def combine(j):
        return {k:np.concatenate([s[j][k] for s in slots]) for k in slots[0][j]}
    return np.array(days),combine(0),combine(1)

def cache():
    assert not LOCK.exists()
    p=panel()
    q,f,m=pack(p)
    assert np.array_equal(q,get_base(p,'rolling',False)[0])
    np.savez(OUT/'signals.npz',**f)
    np.savez(OUT/'memory.npz',**m)
    print(len(q),len(f),len(m),m['rev'].shape)

def read_dev():
    with np.load(OUT/'signals.npz') as f,np.load(OUT/'memory.npz') as m:
        return dict(f),dict(m)

def context(p,track,final,f,m):
    q,b=get_base(p,track,final)
    a=prior(p[PRICE],q,b,track)
    return q,b,a,{k:v[-len(q):] for k,v in f.items()},{k:v[-len(q):] for k,v in m.items()}

if __name__=='__main__':
    with threadpool_limits(limits=2):cache()
