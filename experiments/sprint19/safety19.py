"""Monitor incremental skill and decline the entire daily overlay when evidence is weak."""
from mix import *

def components(a,f,m,ablate=''):
    w=gates(m)
    def v(k,mode):
        return f[k]*(w[k][mode] if ablate!='online' else 1.)
    heat=band((f['spread']-.012)/.012)
    pred=rank(a)
    rep=band((.58-cov(pred,f['low']))/.38)
    pressure=band((.55-cov(pred,f['lag']))/.40)
    chance=.5*(v('cdf','restart')+v('tails','edge'))
    pay=.5*(v('prob','doubt')+v('pay','doubt'))
    risk=.5*(v('low','trust')+v('range','restart'))
    rev=v('lag','soft')
    calm=(1-heat)*risk*rep
    fast=heat*rev*pressure
    dist=pay*heat+chance*(1-heat)
    broad=.5*(chance+pay)
    yield 'rotate',.75*(calm+fast),.55*dist
    yield 'blend',.55*(calm+fast),.8*broad
    yield 'yield',.55*(calm+fast),.7*pay
    yield 'shock',.5*(calm+heat*v('shock','restart')),.8*broad
    yield 'trend',.5*fast,.8*broad
    yield 'thin',.5*(calm+heat*v('dry','trust')),.8*broad
    yield 'defense',.4*(calm+heat*v('shock','restart')),.75*pay
    yield 'smooth',.3*(fast+calm),broad
    yield 'expect',0.*risk,broad
    yield 'independent',.45*risk,.75*pay

def brakes(f,m):
    # Score a diversified set of proxies, computed before the current query.
    def stats(names):
        raw=np.mean([m[k] for k in names],axis=0)
        score=raw[:,1,:]+raw[:,2,:]*1.5+.12*raw[:,3,:]
        return (score.mean(1,keepdims=True)/(score.std(1,keepdims=True)+.03)*np.sqrt(10),
                score[:,-4:].mean(1,keepdims=True)/(score.std(1,keepdims=True)+.03)*2,
                raw[:,0,:].mean(1,keepdims=True))
    risk,srisk,ric=stats(['low','range','quality'])
    flow,sflow,fic=stats(['lag','rev','dry'])
    density,fast,dic=stats(['cdf','tails','prob','pay'])
    hot=band((f['spread']-.012)/.012)
    style=risk*(1-hot)+flow*hot
    recent=srisk*(1-hot)+sflow*hot
    # Continuous taper and hard stops. No information carried over from an earlier query.
    def ramp(x):return band(.65+.85*x)
    return dict(open=np.ones_like(hot),safe=(style>-.3)*1.,recent=(recent>-.45)*1.,
         veto=((recent>-.6)&(style>-.7))*1.,crash=((ric>0)|(fic>0))*1.,
         health=((dic>0)&((ric>0)|(fic>0)))*1.,
         broad=((dic>0)|(fic>0))*1.,lose=((dic>0)|(ric>0))*1.,
         median=(np.median([risk,flow,density],axis=0)>-.35)*1.,
         calm=ramp(.6*style+.4*recent),counter=ramp(-.6*density-.4*fast),
         protect=(dic>0)*ramp(.6*style+.4*recent),diverse=((style>-.5)|(density>-.2))*1.,
         pause=(np.minimum(style,density)>-.65)*1.,
         recovery=((recent>-.3)|(style>0))*1.,resilient=((style>-.6)&(fast<.55))*1.,
         cooldown=((fast<.6)|(density<0))*1.)

def guarded(a,f,m,wanted=None,ablate='',return_gate=False):
    gateset=brakes(f,m)
    for name,x,y in components(a,f,m,ablate):
        if ablate=='factor':x=np.zeros_like(x)
        if ablate=='dist':y=np.zeros_like(y)
        for mode,guard in gateset.items():
            if ablate=='fallback':guard=np.ones_like(guard)
            for scale in (300,475,650):
                k=f'{name}__{mode}__{scale}'
                if wanted is not None and k not in wanted:continue
                result=a+scale*1.e-6*guard*(x+y)
                yield k,(result,guard) if return_gate else result

if __name__=='__main__':
    with threadpool_limits(limits=2):scan(guarded,'safety')
