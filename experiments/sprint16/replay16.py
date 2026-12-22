"""Score the locked decisions, prior control, family representatives and component removals."""
import json
import numpy as np
import pandas as pd
from lab import (OUT,RULE,PRICE,N,KEY,rank,cov,band,panel,get_base,features,subset,gates,
                 evaluate,summarize,paired,threadpool_limits)
from screen import locked
from trials import predict

def sleeves(s,h,stats,base,choice):
    # Each term is the increment in log-return units. Keep the learned choice intact.
    assert choice in {'combined__continuation_cost_postbreak_reset_300','combined__path_cost_postbreak_reset_300'}
    trend=choice.split('__')[1].split('_')[0]
    g=gates(h,stats)
    t=.65*g['liquid']+.35*g['reset']
    def activate(context):
        return band((.25+.32*np.tanh(context)-cov(rank(base),rank(s['vwap'])))/.25)
    def slow(w):return .00030*(band(-w)*s[trend]+band(w)*s['cost'])
    a=.00045*activate(g['reset'])*s['vwap']
    b=slow(t)
    c=.00015*s['flow']
    no_break=base+.00045*activate(g['open'])*s['vwap']+slow(.65*g['liquid']+.35*g['open'])+c
    return dict(no_competition=base+a+c,no_flow=base+a+b,no_break=no_break,
                no_daily=base+b+c),dict(state=t[:,0],break_strength=h['breaks'][:,0],
                segment=h['length'][:,0],gap=g['open'][:,0],adjusted=g['reset'][:,0],
                activation=activate(g['reset'])[:,0],liquidity=g['liquid'][:,0]),base+a+b+c

def forecast(s,h,stats,base,choices):
    models=dict(predict(s,h,stats,base,set(choices.values())|{'prior'}))
    x={'ref':base,'prior':models['prior'],**{k:models[name] for k,name in choices.items()}}
    extras,states,total=sleeves(s,h,stats,base,choices['selected'])
    np.testing.assert_allclose(x['selected'],total,rtol=0,atol=1e-14)
    return {**x,**extras},states

def run():
    rec,stats=locked()
    p=panel(True)
    S,H=features(p[PRICE])
    pairs=[]
    for track,choices in rec['choices'].items():
        q,base=get_base(p,track,True)
        s,h=subset(S,H,q)
        candidates,states=forecast(s,h,stats,base,choices)
        keys=p.iloc[q[0]*N:][KEY].reset_index(drop=True)
        x=pd.concat([keys,pd.DataFrame({k:a.ravel() for k,a in candidates.items()})],axis=1)
        assert len(x)==56980 and np.isfinite(x.iloc[:,2:].to_numpy()).all()
        x.to_parquet(OUT/f'{track}_all.parquet',index=False)
        x[KEY+['selected']].rename(columns={'selected':'prediction'}).to_parquet(OUT/f'{track}_prediction.parquet',index=False)
        pd.DataFrame(states,index=keys.date.iloc[::N]).to_csv(OUT/f'{track}_states.csv')
        ic,err,n=evaluate(p,q,candidates.items())
        assert (len(n),n.sum())==(184,56658)
        t,m,d=summarize(ic,err,n)
        t.to_csv(OUT/f'{track}_test.csv')
        m.to_csv(OUT/f'{track}_months.csv')
        d.to_csv(OUT/f'{track}_daily.csv')
        for k in ('ref','prior','no_competition','no_flow','no_break','no_daily'):
            for length in (5,15,30):
                pairs.append(dict(track=track,**paired(d,k,'selected',block=length)))
        print(track,choices['selected'])
        print(t.to_string(float_format='%.9f'))
        print(m[['ref','selected','prior']].round(6).to_string(),flush=True)
    pd.DataFrame(pairs).to_csv(OUT/'paired.csv',index=False)
if __name__=='__main__':
    with threadpool_limits(limits=2):run()
