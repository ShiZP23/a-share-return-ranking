"""Limit exposure to a style already present in the inherited forecast."""
from safety19 import *
def protect(a,f,m,wanted=None,ablate='',return_gate=False):
    original=None if wanted is None else {k for k in wanted if not k.startswith('cap_')}
    if original is None or original:yield from guarded(a,f,m,original,ablate,return_gate)
    checks=brakes(f,m)
    style=z(f['range']+f['low'])
    current=cov(rank(a),style)
    veto=checks['veto']
    light=band((.58-current)/.32)
    # Remove the part of the new forecast parallel to low-risk stocks on crowded dates.
    for name,x,y in components(a,f,m,ablate):
        if name not in ['independent','yield','trend','blend','rotate','shock','expect']:continue
        if ablate=='dist':y=np.zeros_like(y)
        if ablate=='factor':x=np.zeros_like(x)
        signal=x+y
        excess=style*(cov(style,signal)/cov(style,style).clip(.05)).clip(0)
        for how,g in [('veto',veto),('broad',checks['broad']),('recent',checks['recent'])]:
            if ablate=='fallback':g=np.ones_like(g)
            for code,penalty in [('light',1-light),('partial',1-.5*light),
                                 ('full',np.ones_like(light)),('budget',band((current-.15)/.30))]:
                if ablate=='cap':penalty=np.zeros_like(penalty)
                for n in [375,600]:
                    key=f'cap_{name}__{how}_{code}__{n}'
                    if wanted is not None and key not in wanted:continue
                    xhat=a+n*1e-6*g*(signal-penalty*excess)
                    yield key,(xhat,g) if return_gate else xhat


def two_stage(a,f,m,wanted=None,ablate='',return_gate=False):
    yield from protect(a,f,m,wanted,ablate,return_gate)
    w=brakes(f,m)
    c={k:(x,y) for k,x,y in components(a,f,m,ablate)}
    for k in ['independent','rotate','blend']:
        x,y=c[k]
        if ablate=='factor':x=np.zeros_like(x)
        if ablate=='dist':y=np.zeros_like(y)
        for first in ['resilient','veto','broad']:
            for second in ['veto','health','recent']:
                for frac in [.2,.35,.5]:
                    key=f'dual_{k}__{first}_{second}__{int(100*frac)}'
                    if wanted is not None and key not in wanted:continue
                    gate=w[first]
                    extra=w[second]
                    if ablate=='fallback':gate=extra=np.ones_like(gate)
                    main=c['expect'][1] if ablate!='dist' else np.zeros_like(y)
                    pred=a+.00065*gate*((1-frac)*main+frac*extra*(x+y))
                    yield key,(pred,gate) if return_gate else pred

if __name__=='__main__':
    if LOCK.exists():raise FileExistsError('Historical selection locked')
    with threadpool_limits(limits=2):scan(two_stage,'history')
