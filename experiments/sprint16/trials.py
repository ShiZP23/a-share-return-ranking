"""Apply bounded overlays on top of each archived reference, keeping the full trading universe."""
import numpy as np
from lab import rank,z,band,cov,gates

FAMILIES=['competition','crowding','break','combined']
STATES={
    'competition':['duel','feedback','contested','confirm'],
    'crowding':['crowded','liquid','participation','thin','hot','skew','concentration','turnover'],
    'break':['reset','breakout','calm','rotate','hedge','shock'],
    'combined':['joint','joint_hot','joint_thin','consensus']}
SIGNALS={
    'competition':['mix','intra','vwap','drift','follow','path','overnight','pullback','trend'],
    'crowding':['mix','intra','vwap','quiet','busy','cost','friction','unwind','inventory','wick'],
    'break':['mix','intra','vwap','pullback','trend','drift'],
    'combined':['mix','intra','vwap','chase','divergence','crowdtrend','balanced','inventory']}

def experiments(s,h,stats,base):
    g=gates(h,stats)
    e={k:cov(rank(base),rank(a)) for k,a in s.items()}
    def target(key,state):
        return band((.25+.32*np.tanh(state)-e[key])/.25)
    prev=target('mix',g['open'])*s['mix']
    yield from extension(s,h,stats,base)
    # Replay last round's supplemental constrained rule without relying on prior test predictions.
    yield 'prior',prev*.00055
    for fam in FAMILIES:
        for regime in STATES[fam]:
            state=g[regime]
            for key in SIGNALS[fam]:
                name=f'{fam}__{regime}_{key}'
                x=s[key]
                w=target(key,state)
                for size in (200,400,550):
                    yield name+'_target'+str(size),size*1.e-6*w*x
                if key in ('mix','intra','vwap'):
                    w=band(state+.35)*band((.55-e[key])/.35)
                    yield name+'_soft',.00045*w*x
                else:
                    # Small auxiliary signals may complement the existing constrained overlay.
                    weight=band(.5+.45*state)*band((.45-e[key])/.35)
                    for level in (.00012,.00024):
                        yield name+'_aux'+str(round(level*1.e6)),.00040*prev+level*weight*x
    # Reversal and momentum have separate nonnegative budgets. Market and stock gates differ.
    for key in ['drift','path','follow','pullback','overnight']:
        for mood in ['duel','feedback','contested','confirm']:
            day=band(.5+.5*g[mood])
            m=s[key]*band((.4-e[key])/.4)
            for r in ['mix','vwap']:
                cap=band((.55-e[r])/.35)
                yield f'competition__contest_{mood}_{key}_{r}',.0004*day*cap*s[r]+.00015*(1-day)*m
    # Pool related gates before taking the activation threshold, to reduce sensitivity.
    for fam,keys in STATES.items():
        gate=np.mean([g[k] for k in keys],axis=0)
        for key in SIGNALS[fam]:
            w=target(key,gate)
            yield f'{fam}__average_{key}',.0005*w*s[key]
    for key in ['mix','intra','vwap','balanced']:
        for level in [.00035,.00055]:
            w=np.median(np.stack([target(key,g[k]) for k in ['participation','confirm','reset','joint','hot']]),axis=0)
            yield f'combined__median_{key}_{round(level*1e6)}',level*w*s[key]

def predict(s,h,stats,base,wanted=None):
    yield 'ref',base
    for k,x in experiments(s,h,stats,base):
        if wanted is None or k in wanted:yield k,base+x

def extension(s,h,stats,base):
    g=gates(h,stats)
    anchor=rank(base)
    e={k:cov(anchor,rank(a)) for k,a in s.items()}
    # Joint strength of reversal signals; a crowded anchor leaves less room for an overlay.
    def prior(state,k='mix'):
        return s[k]*band((.25+.32*np.tanh(state)-e[k])/.25)
    previous=prior(g['open'])
    structural=prior(g['reset'],'vwap')
    liquid=g['liquid']
    evidence=g['duel']
    jump=g['open']
    change=band(.25+.32*(g['breakout']-jump+.4)+.5*abs(g['reset']-jump))
    # Five specifications react differently to a break, but the slow sleeve never flips
    # the sign of the original daily reversal score.
    candidates={
        'participation':liquid,
        'agreement':.65*liquid+.35*evidence,
        'risk':.65*liquid+.35*jump,
        'postbreak':.65*liquid+.35*g['reset'],
        'conviction':.55*liquid+.25*g['feedback']+.20*g['crowded']}
    for key,u in candidates.items():
        for long in ['drift','path','continuation']:
            for short in ['cost','mix','release']:
                slow=s[long]*band(-u)*band((.50-e[long])/.45)
                fast=s[short]*band(u)*band((.50-e[short])/.45)
                for n in (150,300,450):
                    yield f'competition__{key}_{long}_{short}_{n}',.0004*previous+n*1e-6*(slow+fast)
    pressure=[label+str(k) for label in ['total','day','late','gap'] for k in [3,8,12,'share','level']]
    for key in pressure+['flow','release']:
        for name,activation in [('always',np.ones_like(liquid)),('turn',band(.65+.4*liquid)),
                               ('skew',band(.6+.4*g['crowded'])),('reset',1-.7*change)]:
            signal=s[key]*activation
            for k in [100,225,350]:
                yield f'crowding__unwind_{key}_{name}_{k}',.0005*previous+signal*k*1e-6
    for x in ['drift','continuation','cost','flow','release','mix','intra','vwap']:
        for mode,v in [('slow',1-change),('fast',change),('jump',band(g['reset'])),
                       ('surprise',band(g['reset']-jump+.25)),('quiet',band(.35-g['reset']))]:
            for k in [.00015,.0003]:
                yield f'break__{x}_{mode}_{round(k*1e6)}',.0004*structural+v*k*s[x]
    for trend in ['drift','path','continuation']:
        for counter in ['cost','release','vwap']:
            for state in ['agreement','postbreak','conviction']:
                u=candidates[state]
                m=band(-u)*s[trend]
                r=band(u)*s[counter]
                for reset,a in [('slow',previous),('reset',structural),('switch',previous*(1-change)+structural*change)]:
                    for k in (150,300):
                        yield f'combined__{trend}_{counter}_{state}_{reset}_{k}',.00045*a+1.e-6*k*(m+r)+.00015*s['flow']
