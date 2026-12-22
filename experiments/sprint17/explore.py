"""Training and historical validation analysis only."""
import numpy as np
import pandas as pd
from inputs17 import *
from combine17 import context,run_networks,predictions
from net17 import CELLS

def run():
    p=panel()
    a=prepare(p[FIELDS])
    qr,_=get_base(p,'rolling',False)
    raw=run_networks(a,qr)
    np.savez(OUT/'dev_beams.npz',**raw)
    for track in RULE['anchors']:
        q,b=get_base(p,track,False)
        ctx=context(p,q,b,track,{k:x[-len(q):] for k,x in raw.items()})
        ic,err,n=evaluate(p,q,predictions(ctx))
        choice,t,m=select(track,ic,err,n)
        print(track,choice,len(t),int(t.eligible.sum()),flush=True)
        print(t.loc[['ref','prior','pooled']].to_string(float_format='%.9f'))
        print(t[t.eligible].nlargest(10,'score').to_string(float_format='%.9f'))
        print('original top',t.nlargest(3,'ic').to_string(float_format='%.9f'))
        t.to_csv(OUT/(track+'_dev.csv'))
        # Compare neural signals on a common amplitude, without an anchor.
        it=((k+'_'+key,x*.0006) for k,values in ctx['pred'].items() for key,x in values.items())
        solo=select(track,*evaluate(p,q,iter([('ref',b),*it])))[1]
        solo.to_csv(OUT/(track+'_solo_dev.csv'))
        print(solo.loc[[k+'_blend' for k in CELLS]].round(6).to_string(),flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=2,user_api='blas'):run()
