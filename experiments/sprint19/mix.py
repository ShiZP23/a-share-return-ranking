"""Combination rules. Monitoring is restricted to the 10 closed transitions per query."""
from policies import *

def views(a,f,m,disable=''):
    w=gates(m)
    def v(key,how):
        y=w[key][how]
        if disable=='online':y=np.ones_like(y)
        if disable=='reverse':y=np.roll(y*0+1,0,axis=0)-y
        return f[key]*y
    # A reversal after three weak sessions is distinct from a lower-risk tilt.
    risk={
       'vol':v('low','trust'),'range':v('range','restart'),
       'calm':.5*v('low','trust')+.5*v('range','hard'),
       'jump':v('shock','restart'),'flow':v('dry','trust'),
       'risk':.55*v('low','trust')+.45*v('shock','restart'),
       'mean':v('lag','soft'),'late':v('lag','trust'),
       'offset':.5*v('range','restart')+.5*v('lag','soft'),
       'quiet':.45*v('quality','restart')+.55*v('shock','restart')}
    pay=.5*v('prob','doubt')+.5*v('pay','doubt')
    chance=.5*v('cdf','restart')+.5*v('tails','edge')
    # Countercyclical weights test whether recent weak performance is transient.
    law={'chance':chance,'pay':pay,'deep':.5*pay+.5*chance,'ret':v('cash','all'),
         'tail':v('tails','trust'),'center':v('middle','trust')}
    heat=band((f['spread']-.012)/.012)
    # Shrink an innovation whose primary styles are already represented in the ranker.
    pred=rank(a)
    rep=band((.58-cov(pred,f['low']))/.38)
    pressure=band((.55-cov(pred,f['lag']))/.40)
    conflict=band(1.25-.5*abs(f['prob']-f['pay']))
    core=1/(1+(a/.0016)**2)
    trust=band(.65+(.5*w['cdf']['soft']+.5*w['tails']['soft']-.5))
    if disable=='online':trust=np.ones_like(trust)
    def multi():
        for name,x in risk.items():
            yield 'online__'+name,x,0*x
        for name,y in law.items():
            yield 'density__'+name,0*y,y
        for name,x in risk.items():
            for how in ['chance','pay','deep']:
                y=law[how]
                yield 'fusion__'+name+'_'+how,.55*x,.65*y
                yield 'hedge__'+name+'_'+how,(.4+.6*rep)*.55*x,.75*y*conflict
        for name,x in [('vol',risk['vol']),('calm',risk['calm']),('tight',risk['range'])]:
            for k,other in [('lag',risk['mean']),('flow',risk['flow']),('shock',risk['jump']),('late',risk['late'])]:
                for state,high in [('heat',heat),('trust',1-rep),('stable',1-trust)]:
                    r=(1-high)*x*rep+high*other*pressure
                    yield f'switch__{name}_{k}_{state}',.75*r,.55*(pay*high+chance*(1-high))
        for name,x in [('vol',risk['vol']),('range',risk['range']),('calm',risk['calm']),('risk',risk['risk'])]:
            for mode,gate in [('rm',rep),('strong',trust),('heat',heat),('calm',1-heat)]:
                y=(x*.5+chance*.5)*gate
                yield f'shrink__{name}_{mode}',x*.5*gate,.5*chance*gate+pay*.5*(1-gate)
    for key,x,y in multi():
        if disable=='factor':x=np.zeros_like(x)
        if disable=='dist':y=np.zeros_like(y)
        yield key,x,y,core

def candidates(a,f,m):
    yield from simple(a,f,m)
    for key,x,y,core in views(a,f,m):
        for level in (200,360):
            yield key+'__'+str(level),a+level*1e-6*(x+y)
        yield key+'__center',a+.00035*core*(x+y)

def get(a,f,m,keys,disable=''):
    names=set(keys)
    if not disable:return {k:x for k,x in candidates(a,f,m) if k in names}
    result={}
    for key,x,y,core in views(a,f,m,disable):
        for level in ['200','360','center']:
            if key+'__'+level in names:
                step=.00035*core if level=='center' else int(level)*1e-6
                result[key+'__'+level]=a+step*(x+y)
    assert set(result)==names
    return result

if __name__=='__main__':
    with threadpool_limits(limits=2):scan(candidates,'search')
