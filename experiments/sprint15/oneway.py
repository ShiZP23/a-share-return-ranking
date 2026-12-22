"""Post-hoc robustness experiment. Nonnegative reversal strength, with a separate historical lock."""
import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from study15 import (OUT,RULE,PRICE,KEY,N,digest,locked,panel,get_base,engineer,components,
                     evaluate,select,threadpool_limits)
from replay import paired,summarize
from regimes import band
LOCK=OUT/'oneway.json'

def candidates(parts):
    s,_,e,g,extra=parts
    fields=['cash','lots','capital','cashgap','broad','activity','health','balanced','pressure',
            'depthgap','response','jump','feedback','volatility']
    # Test activity, dispersion and recent reversal evidence independently and jointly.
    states={k:g[k] for k in fields}
    states['breadth']=.5*(g['broad']+extra['opening'])
    states['confirm']=np.minimum(g['capital'],g['feedback'])
    states['either']=np.maximum(g['capital'],g['feedback'])
    states['stable']=.5*(g['health']+g['volatility'])
    states['liquid']=.5*(g['activity']+g['volatility'])
    states['surge']=.5*(g['capital']+g['volatility'])
    states['open']=.5*(g['jump']+g['volatility'])
    for state,v in states.items():
        for shape,w in [('gradual',band(.5+.6*v)),('active',band(v)),('high',band(v-.5))]:
            for k in ('vwap','intra','mix'):
                for limit in [.40,.55]:
                    cap=band((limit-e[k])/.35)
                    for size in (250,400,550):
                        name=f'{state}_{shape}_{k}_{limit}_{size}'
                        yield name,s[k],size*1.e-6*w*cap
        for k in ('vwap','mix'):
            for threshold in (.25,.4):
                target=threshold+.32*np.tanh(v)
                w=band((target-e[k])/.25)
                for size in (250,400,550):
                    yield f'{state}_target_{k}_{threshold}_{size}',s[k],w*size*1.e-6

def generate(parts,base,key=None):
    yield 'ref',base
    for name,signal,weight in candidates(parts):
        if key is not None and name!=key:continue
        assert np.min(weight)>=0
        yield name,base+signal*weight

def run(final=False):
    locked()
    record={'hash':digest(Path(__file__)),'choices':{}}
    if final:
        record=json.loads(LOCK.read_text())
        assert record['hash']==digest(Path(__file__))
    elif LOCK.exists():raise ValueError('Supplement already locked.')
    model=json.loads((OUT/'gates.json').read_text())
    p=panel(final)
    S,H=engineer(p[PRICE])
    for track in RULE['anchors']:
        name='oneway_'+track
        q,base=get_base(p,track,final)
        parts=components(S,H,model,q,base)
        if not final:
            ic,err,n=evaluate(p,q,generate(parts,base))
            key,t,m=select(track,ic,err,n)
            print(track,len(t),key,int(t.eligible.sum()),flush=True)
            print(t[t.eligible].nlargest(6,'score').to_string(float_format='%.8f'),flush=True)
            record['choices'][track]=key
            t.to_csv(OUT/f'{name}_history.csv')
            m.to_csv(OUT/f'{name}_history_months.csv')
            pd.concat([ic.add_prefix('ic_'),err.add_prefix('mse_'),pd.Series(n,index=ic.index,name='n')],axis=1).to_parquet(OUT/f'{name}_daily_history.parquet')
        else:
            key=record['choices'][track]
            selected=dict(generate(parts,base,key))[key]
            x=p.iloc[q[0]*N:][KEY].reset_index(drop=True)
            x['prediction']=selected.ravel()
            x.to_parquet(OUT/f'{name}_prediction.parquet',index=False)
            ic,err,n=evaluate(p,q,[('ref',base),('selected',selected)])
            tab,m,d=summarize(ic,err,n)
            tab.to_csv(OUT/f'{name}_test.csv')
            m.to_csv(OUT/f'{name}_months.csv')
            d.to_csv(OUT/f'{name}_daily.csv')
            print(track,key,tab.to_string(float_format='%.10f'),paired(d,'ref','selected'),flush=True)
            print(m.to_string())
    if not final:LOCK.write_text(json.dumps(record,indent=2))
if __name__=='__main__':
    with threadpool_limits(limits=2):run('--test' in sys.argv)
