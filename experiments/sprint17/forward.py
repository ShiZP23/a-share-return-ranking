"""Development-only diagnostic. Fit small residual ensembles on expanding historical blocks."""
import pandas as pd
import numpy as np
from inputs17 import (OUT,FIELDS,mat,panel,get_base,evaluate,prepare,threadpool_limits)
from combine17 import context,residual,run_networks
from scale17 import maps,calibrate
from net17 import CELLS

def forward():
    p=panel()
    q,b=get_base(p,'rolling',False)
    raw=run_networks(prepare(p[FIELDS]),q)
    ctx=context(p[FIELDS],q,b,'rolling',raw)
    anchor=ctx['prior']
    valid=mat(p.is_valid_target)[q].astype(bool)
    y=mat(p.target_log_ret)[q]
    labels=valid.sum(1)>0
    # Only earlier calendar months inform each fit. Remove the last signal to purge its label.
    dates=pd.DatetimeIndex(p.date.drop_duplicates().iloc[q])
    months=dates.strftime('%Y-%m')
    calendar=months.unique()
    assert len(calendar)==16
    x=np.stack([residual(ctx['pred'][k]['blend'],anchor) for k in CELLS],axis=2)
    out={k:anchor.copy() for k in ['prior','calibrate','uniform','ridge','ridge_cal']}
    for start in (4,8,12):
        past=np.flatnonzero(months<calendar[start])[:-1]
        nxt=np.flatnonzero(months.isin(calendar[start:start+4]))
        assert past[-1]+1<nxt[0]
        xx=x[past][valid[past]]
        target=(y-anchor)[past][valid[past]]
        # Scale shrinkage relative to one feature with variance one.
        w=np.linalg.solve(xx.T@xx+len(xx)*np.eye(len(CELLS)),xx.T@target)
        w*=min(1.,.0002/max(1e-12,(xx@w).std()))
        current=anchor+x@w
        out['uniform'][nxt]=anchor[nxt]+.000125*x[nxt].mean(2)
        out['ridge'][nxt]=current[nxt]
        for key,base in [('calibrate',anchor),('ridge_cal',current)]:
            style,_=calibrate(p,q[past],base[past])
            out[key][nxt]=.5*(maps(base[nxt],style)+base[nxt])
    ix=np.flatnonzero((months>=calendar[4])&labels)
    ic,err,n=evaluate(p,q[ix],((k,a[ix]) for k,a in out.items()))
    m=ic.groupby(ic.index.strftime('%Y-%m')).mean()
    records=[]
    for i in (0,4,8,12):
        keep=ic.index.strftime('%Y-%m').isin(m.index[i:i+4]) if i<12 else np.ones(len(ic),bool)
        for k in ic:
            records.append(dict(fold=m.index[i] if i<12 else 'all',model=k,days=int(keep.sum()),
                ic=ic[k][keep].mean(),delta_ic=(ic[k]-ic.prior)[keep].mean(),
                gain_e6=np.average((err.prior-err[k])[keep],weights=n[keep])*1e6,
                sd=m[k].iloc[i:i+4].std() if i<12 else m[k].std()))
    table=pd.DataFrame(records)
    table['win']=(table.delta_ic>0)&(table.gain_e6>0)
    table.to_csv(OUT/'forward.csv',index=False)
    totals=table[table.fold=='all'].set_index('model').copy()
    totals['wins']=table[table.fold!='all'].groupby('model').win.sum()
    totals['pass']=(totals.wins>=2)&(totals.ic>.09)&totals.win&(totals.sd<=totals.at['prior','sd'])
    totals.to_csv(OUT/'forward_summary.csv')
    print(totals.to_string(float_format='%.8f'))
if __name__=='__main__':
    with threadpool_limits(limits=2,user_api='blas'):forward()
