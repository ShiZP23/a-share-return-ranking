"""Combine the pre-existing one-way rules with neural cross-sectional innovations."""
import sys,json
import numpy as np
from inputs17 import HERE,OUT,ROOT,KEY,PRICE,FIELDS,RULE,N,rank,z,band,cov,mu,mat,avg,sd,threadpool_limits
from net17 import CELLS,infer
sys.path.insert(0,str(HERE.parent/'sprint16'))
import lab
import filter16

def older(p,q,b):
    # Rebuild the two previously selected rules on the current anchor, not the test labels.
    s,h=lab.subset(*lab.features(p[PRICE]),q)
    stats=json.loads((OUT.parent/'sprint16/scaler.json').read_text())
    opts=json.loads((OUT.parent/'sprint16/filter_lock.json').read_text())['choice']
    ref={k:dict(filter16.signals(s,h,stats,b,key))[key] for k,key in opts.items()}
    return s,h,lab.gates(h,stats),ref

def run_networks(a,q):
    return {cell:infer(a,q-14,cell) for cell in CELLS}

def normalize(x):return z(x.clip(-.002,.002))

def split_scores(logits):
    r,g,d,y=[z(a) for a in logits.transpose(2,0,1)]
    return dict(rank=r,gap=g,day=d,cash=y,blend=z(r+.6*y+.35*g+.15*d))

def context(p,q,b,track,raw):
    s,h,g,prior=older(p,q,b)
    primary=prior[track]
    pooled=.5*(prior['fixed']+prior['rolling'])
    predictions={k:split_scores(v) for k,v in raw.items()}
    predictions['bag']=split_scores(np.mean(list(raw.values()),axis=0))
    # Graph and fast-weight contrasts under matched robust training.
    for name in ['graph','meta','dro']:
        partners=[k for k in CELLS if name in k.split('_')]
        on=np.mean([raw[k] for k in partners],axis=0)
        off=np.mean([raw[k] for k in CELLS if k not in partners],axis=0)
        predictions['plus_'+name]=split_scores(on-off)
    return dict(base=b,prior=primary,pooled=pooled,s=s,h=h,g=g,pred=predictions,track=track)

def family(c):
    if c=='plain':return 'control'
    if c.startswith('plus_'):return c[5:]
    return c if c in ('graph','meta','dro') else 'joint'

def residual(signal,anchor):
    a=normalize(anchor)
    return (signal-a*cov(a,signal)/cov(a,a).clip(.01)).clip(-3,3)

def candidates(ctx):
    b,old,pool=ctx['base'],ctx['prior'],ctx['pooled']
    yield 'ref',b
    yield 'prior',old
    yield 'pooled',pool
    yield from conditional(ctx)
    yield from allocate(ctx)
    yield from stability(ctx)
    for name,signals in ctx['pred'].items():
        prefix=family(name)+'__'+name+'__'
        for key in ['rank','cash','gap','day','blend']:
            x=signals[key]
            for size in (100,225):
                yield prefix+key+str(size),old+size*1e-6*x
        for code,anchor in [('base',b),('prior',old),('pool',pool)]:
            extra=residual(signals['blend'],anchor)
            for n in (100,200,350):
                yield f'{prefix}{code}_res{n}',anchor+n*1e-6*extra

def predictions(ctx,wanted=None):
    for key,x in candidates(ctx):
        if wanted is None or key in wanted:yield key,x

def conditional(ctx):
    base,old,g,s=ctx['base'],ctx['prior'],ctx['g'],ctx['s']
    alpha=old-base
    pool=ctx['pooled']
    beams=ctx['pred']
    # Each modifier uses only scores known on the same signal date.
    uncertainty=np.stack([beams[k]['rank'] for k in CELLS]).std(0)
    sure=band(1.15-uncertainty)
    active=band(.45+.40*g['liquid']+.15*g['reset'])
    regime=band(.5+.5*g['reset'])
    deficit=1-band(cov(rank(base),rank(s['mix']))/.5)
    names=['graph','meta','dro','graph_meta','graph_meta_dro','plus_meta','bag']
    for name in names:
        values=beams[name]
        prefix=family(name)+'__'+name+'__'
        for head in ('day','rank','gap'):
            score=values[head]
            # Low-dispersion or noisy cross sections need not use a full-strength tilt.
            masks=dict(liquid=active,thin=1-active,shock=regime,stable=1-regime,
                       sure=sure,disagree=1-sure,weak=band(1-abs(base)/.0016))
            for key,gate in masks.items():
                for size in (125,250):
                    yield f'{prefix}{key}_{head}{size}',old+size*1.e-6*gate*score
            # Explicitly compare adding an extra prediction and allowing the model to
            # select only the names exposed to short-horizon reversal.
            for r in ['mix','vwap']:
                rev=s[r]
                agreement=np.tanh(rev*score)
                permission=band((.52-cov(rank(base),rank(rev)))/.35)
                weight=permission*band(.45+.35*active+.2*regime)
                for size in (250,450):
                    yield f'{prefix}tilt_{r}_{head}{size}',old+size*1.e-6*weight*band(.5+.5*agreement)*rev
                yield f'{prefix}protect_{r}_{head}',old+alpha*.45*agreement
                yield f'{prefix}rotate_{r}_{head}',pool+.00035*weight*rev+.00012*score
                yield f'{prefix}excess_{r}_{head}',old+.000175*residual(score,rev)
        yield prefix+'adaptive_blend',old+.00020*((1-regime)*values['day']+regime*values['gap'])
        yield prefix+'confidence',old+.00015*values['cash']*sure
        yield prefix+'partial',old+.00020*deficit*values['blend']
    for key in ['rank','day','cash','blend']:
        graph=beams['graph'][key]
        fast=beams['plus_meta'][key]
        robust=beams['dro'][key]
        for level in (100,200,300):
            for regime_name,w in [('activity',active),('risk',regime),('disagreement',1-sure)]:
                yield f'joint__switch_{regime_name}_{key}_{level}',old+level*1e-6*((1-w)*graph+w*fast)
                yield f'joint__protect_{regime_name}_{key}_{level}',old+level*1e-6*((1-w)*graph+w*robust)
            yield f'joint__soft_{key}_{level}',old+level*1e-6*z(graph+fast)

def allocate(ctx):
    old,base,g,s=ctx['prior'],ctx['base'],ctx['g'],ctx['s']
    pred=ctx['pred']
    # Respond to a structural change without switching sign on the baseline factor.
    shifts={'liquid':g['liquid'],'reset':g['reset'],'crowded':g['crowded'],
            'depth':.65*g['liquid']+.35*g['reset'],'consensus':g['consensus'],
            'recover':.6*g['liquid']+.4*g['feedback'],'spread':g['open']}
    for k,u in shifts.items():
        high=band(.5+.5*u)
        for head in ('rank','day'):
            slow=residual(pred['graph'][head],s['vwap'])
            fast=pred['plus_meta']['rank']
            risk=pred['dro']['gap']
            graph=pred['graph'][head]
            for n in (175,275):
                prefix=f'joint__{k}_{head}_{n}_'
                yield prefix+'fast',old+n*1e-6*((1-high)*slow+high*fast)
                yield prefix+'hedge',old+n*1e-6*((1-high)*slow+high*residual(risk,old))
                yield prefix+'pool',old+n*1e-6*((1-high)*slow+high*.5*(fast+residual(risk,old)))
                for mode,rev in [('vwap',s['vwap']),('mix',s['mix'])]:
                    cap=band((.5-cov(rank(base),rank(rev)))/.35)
                    # In active markets grow only the unrepresented reversal tilt.
                    need=band(1-sd17(old-base)/.00055)
                    tilt=high*need*cap*rev
                    for action,a in [('rank',graph),('extra',slow)]:
                        yield prefix+mode+action,old+n*1e-6*(1-high)*a+.00045*tilt
                    yield prefix+mode+'adapt',old+n*1e-6*((1-high)*slow+high*fast)+.0003*tilt
        # Shrink the contribution on a stock on which the graph and robust fits disagree.
        soft=band(1-abs(pred['graph']['rank']-pred['graph_meta_dro']['rank'])/2)
        for v in ['graph','graph_meta_dro','meta']:
            x=residual(pred[v]['rank'],s['vwap'])
            yield f'{family(v)}__{v}_{k}_safe',old+.00025*x*soft*(1-high)

def sd17(a):return a.std(axis=1,keepdims=True)

def stability(ctx):
    g,h,s=ctx['g'],ctx['h'],ctx['s']
    b,old,p=ctx['base'],ctx['prior'],ctx['pred']
    uncertainty=sd17(p['graph']['rank']-p['graph_meta_dro']['rank'])
    # Attenuate innovations when market dispersion spikes or experts disagree.
    masks=dict(disperse=band((.024-h['disp'])/.006),
               shock=band((.045-h['peaks'])/.035),
               rotation=band(1.25-abs(g['open']-g['reset'])),
               amplitude=band((.0011-np.median(abs(b),axis=1,keepdims=True))/.00065),
               gap=band(1.25-abs(g['open'])),
               accord=band((1.05-uncertainty)/.6),
               turbulent=band((.025-h['disp'])/.007)*band(1.5-abs(g['open'])))
    for k in ['liquid','recover','crowded','depth']:
        state={'liquid':g['liquid'],'recover':.6*g['liquid']+.4*g['feedback'],
               'crowded':g['crowded'],'depth':.65*g['liquid']+.35*g['reset']}[k]
        high=band(.5+.5*state)
        for name,protect in masks.items():
            for head in ('rank','day'):
                graph=residual(p['graph'][head],s['vwap'])
                fast=p['plus_meta']['rank']
                weak=residual(p['dro']['gap'],old)
                for label,t in [('blend',.5*(fast+weak)),('adapt',fast)]:
                    x=(1-high)*graph+high*t
                    for size in (225,350):
                        yield f'joint__risk_{k}_{name}_{head}_{label}{size}',old+size*1e-6*protect*x
                # Rely on the previous one-way rule in highly active markets.
                yield f'graph__guard_{k}_{name}_{head}',old+.000275*protect*(1-high)*graph
