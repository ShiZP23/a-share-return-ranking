"""Evaluate only preselected hypotheses. Never choose on test."""
import sys,json
import numpy as np
import pandas as pd
from study15 import (HERE,OUT,KEY,RULE,PRICE,N,locked,panel,get_base,engineer,
                     components,forecasts,evaluate,metrics,threadpool_limits)
sys.path.insert(0,str(HERE.parent/'sprint10'))
from study import paired

def summarize(ic,errors,counts):
    tab,m=metrics(ic,errors,counts)
    months=ic.index.strftime('%Y-%m')
    tab['wins']=m.gt(m.ref,axis=0).sum()
    tab['ex_best']=[ic.loc[months!=m[k].idxmax(),k].mean() for k in ic]
    names=[]
    for j,(start,end) in enumerate(RULE['blocks'],1):
        cols=(months>=start)&(months<=end)
        key='block_'+str(j)
        tab[key]=ic.loc[cols].mean()
        names.append(key)
    tab['stable']=(tab[['ic','ex_best']+names].min(axis=1)>RULE['goal'])&(tab.sd_month<=tab.loc['ref','sd_month'])
    d=pd.concat([ic.add_prefix('ic_'),errors.add_prefix('mse_')],axis=1)
    d['n']=counts
    return tab,m,d

def run():
    rec=locked()
    model=json.loads((OUT/'gates.json').read_text())
    p=panel(True)
    S,H=engineer(p[PRICE])
    pairs=[]
    for track in RULE['anchors']:
        q,base=get_base(p,track,True)
        sel=rec['choices'][track]
        wanted=[sel]+rec['controls'][track]
        parts=components(S,H,model,q,base)
        raw=dict(forecasts(base,parts,set(wanted)))
        assert set(raw)==set(wanted+['ref'])
        # Create all 308 forecasts first. Future trading flags only appear inside evaluate().
        scores={'ref':base,'selected':raw[sel],**{k:raw[k] for k in rec['controls'][track]}}
        idx=p.iloc[q[0]*N:][KEY].reset_index(drop=True)
        x=pd.concat([idx,pd.DataFrame({k:v.ravel() for k,v in scores.items()})],axis=1)
        x.to_parquet(OUT/f'{track}_test.parquet',index=False)
        x[KEY+['selected']].rename(columns={'selected':'prediction'}).to_parquet(OUT/f'{track}_prediction.parquet',index=False)
        ic,err,n=evaluate(p,q,scores.items())
        assert n.sum()==56658 and len(n)==184
        tab,m,d=summarize(ic,err,n)
        for k in ('ref','prior_vwap_500','plain_mix__250'):
            for length in [5,15,30]:
                pairs.append(dict(track=track,**paired(d,k,'selected',block=length)))
        tab.to_csv(OUT/f'{track}_test.csv')
        m.to_csv(OUT/f'{track}_months.csv')
        d.to_csv(OUT/f'{track}_daily.csv')
        print(track,sel,flush=True)
        print(tab.to_string(float_format='%.9f'))
        print(m[['ref','selected','prior_vwap_500']].round(6).to_string(),flush=True)
    pd.DataFrame(pairs).to_csv(OUT/'paired.csv',index=False)

if __name__=='__main__':
    with threadpool_limits(limits=2):run()
