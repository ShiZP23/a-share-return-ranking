import numpy as np
from inputs17 import *
from combine17 import context,predictions
from scale17 import calibrate

def dev():
    p=panel()
    with np.load(OUT/'dev_beams.npz') as f:
        raw=dict(f)
    for track in RULE['anchors']:
        q,b=get_base(p,track,False)
        ctx=context(p,q,b,track,{k:x[-len(q):] for k,x in raw.items()})
        ic,err,n=evaluate(p,q,predictions(ctx))
        chosen,t,m=select(track,ic,err,n)
        print(track,len(t),chosen,t.eligible.sum(),flush=True)
        print(t[t.eligible].nlargest(12,'score').to_string(float_format='%.9f'))
        t.to_csv(OUT/f'{track}_extended.csv')
        m.to_csv(OUT/f'{track}_extended_months.csv')
        choice=dict(predictions(ctx,{chosen}))[chosen]
        style,tab=calibrate(p,q,choice)
        print(style,tab[tab.eligible].nlargest(6,'score').round(5),flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=2,user_api='blas'):dev()
