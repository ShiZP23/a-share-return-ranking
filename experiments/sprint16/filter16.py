"""Post-primary experiment: states set nonnegative weights only. Separate historical choice."""
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
from lab import (OUT,PRICE,KEY,N,RULE,panel,features,get_base,subset,gates,band,cov,rank,select,
                 evaluate,summarize,paired,digest,threadpool_limits)
from screen import locked,write_daily
LOCK=OUT/'filter_lock.json'

def signals(s,h,stats,base,only=None):
    g=gates(h,stats)
    e={k:cov(rank(base),rank(s[k])) for k in ['vwap','mix','intra']}
    def intensity(state,k):
        return band((.25+.32*np.tanh(state)-e[k])/.25)
    original=intensity(g['open'],'mix')
    yield 'ref',base
    yield 'prior',base+.00055*original*s['mix']
    # Momentum can veto a portion of the correction, never add a separate price target.
    momentum=band(-g['duel'])
    thin=band(-g['liquid'])
    speculative=band(g['crowded'])
    exhausted=band(.5+g['feedback']/2)
    confidence=1-.65*momentum*thin
    # The state can increase or decrease permission but each stock retains its sign.
    activity=band(g['liquid'])
    gate={
        'liquid':activity,
        'panic':band(g['reset']),
        'herd':speculative,
        'heavy':band(g['skew']),
        'broad':band(.5+.5*g['participation']),
        'turnover':band(g['turnover']),
        'liquid_or_break':np.maximum(activity,band(g['reset'])),
        'both':activity*exhausted,
        'vote':np.median(np.stack([activity,exhausted,speculative,band(g['reset']),band(g['hot'])]),axis=0),
        'dispersion':band(g['hot']),
        'later':band(g['reset']-g['open']+.25),
        'stable':band(g['calm']+.3)}
    # Test a floor on activity, a convex mixture, or a veto at the stock level.
    for key in ['mix','vwap','intra']:
        weight=band((.5-e[key])/.35)
        renewed=intensity(g['reset'],key)
        for env,permit in gate.items():
            for mode in ('floor','blend','reweight','veto','stock'):
                if mode=='floor':a=np.maximum(original,permit*weight)*confidence
                elif mode=='blend':a=((1-permit)*original+permit*weight)*confidence
                elif mode=='reweight':a=(.5*original+.5*renewed)*(.8+.5*permit)*confidence
                elif mode=='veto':a=np.maximum(renewed,original)*(1-.55*thin)*(1-.5*momentum)*(.75+.25*permit)
                else:
                    same=np.sign(s['drift']*s[key])
                    adjust=band(.80+same*.2+.15*np.sign(s['cost']*s[key]))
                    a=adjust*np.maximum(original,permit*weight)*confidence
                assert np.all(a>=0)
                for k in (350,550,750):
                    name=f'{env}__{mode}_{key}_{k}'
                    if only is None or name==only:
                        yield name,base+k*1e-6*band(a)*s[key]

def run(final):
    rec,stats=locked()
    f=Path(__file__)
    if final:
        lock=json.loads(LOCK.read_text())
        assert lock['hash']==digest(f) and lock['main']==digest(OUT/'freeze.json')
    else:
        if LOCK.exists():raise FileExistsError('Filter already frozen')
        lock=dict(hash=digest(f),main=digest(OUT/'freeze.json'),choice={})
    p=panel(final)
    S,H=features(p[PRICE])
    pairs=[]
    for track in rec['choices']:
        q,base=get_base(p,track,final)
        s,h=subset(S,H,q)
        tag='filter_'+track
        if not final:
            ic,errors,n=evaluate(p,q,signals(s,h,stats,base))
            chosen,t,m=select(track,ic,errors,n)
            write_daily(tag+'_history_daily',ic,errors,n)
            lock['choice'][track]=chosen
            print(track,chosen,len(t),t.eligible.sum(),flush=True)
            t.to_csv(OUT/f'{tag}_history.csv')
            m.to_csv(OUT/f'{tag}_history_months.csv')
            print(t[t.eligible].nlargest(4,'score').to_string(float_format='%.9f'),flush=True)
        else:
            k=lock['choice'][track]
            out=dict(signals(s,h,stats,base,k))
            pred={'ref':base,'prior':out['prior'],'selected':out[k]}
            keys=p.iloc[q[0]*N:][KEY].reset_index(drop=True)
            keys['prediction']=out[k].ravel()
            keys.to_parquet(OUT/(tag+'_prediction.parquet'),index=False)
            ic,errors,n=evaluate(p,q,pred.items())
            tab,m,d=summarize(ic,errors,n)
            print(track,k,tab.to_string(float_format='%.9f'),flush=True)
            print(m.round(5).to_string(),flush=True)
            for ref in ('ref','prior'):
                pairs.append(dict(track=track,**paired(d,ref,'selected')))
            tab.to_csv(OUT/(tag+'_test.csv'))
            m.to_csv(OUT/(tag+'_months.csv'))
            d.to_csv(OUT/(tag+'_daily.csv'))
    if not final:LOCK.write_text(json.dumps(lock,indent=2))
    else:pd.DataFrame(pairs).to_csv(OUT/'filter_paired.csv',index=False)
if __name__=='__main__':
    with threadpool_limits(limits=2):run('--test' in sys.argv)
