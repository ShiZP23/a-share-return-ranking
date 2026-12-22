"""Choose an order-preserving return calibration on historical samples only."""
import numpy as np
import pandas as pd
from inputs17 import N,mat,RULE

def maps(pred,style):
    mid,tail,scale=style
    # positive inner and outer slopes guarantee a strictly increasing map
    core=pred.clip(-scale,scale)
    return core*mid+(pred-core)*tail

def calibrate(p,q,pred):
    valid=mat(p.is_valid_target)[q].astype(bool)
    y=mat(p.target_log_ret)[q]
    dates=pd.DatetimeIndex(p.date.iloc[q*N])
    d=valid.sum(1)>2
    dates=dates[d]
    y,valid,pred=y[d],valid[d],pred[d]
    shapes=[(1.,1.,.002)]
    for mid in [.65,.80,.9,1.,1.1]:
        for tail in [.9,1.,1.1,1.2]:
            for scale in [.001,.002,.004]:
                if mid==tail and (mid==1 or scale!=.002):continue
                shapes.append((mid,tail,scale))
    errors=np.column_stack([np.where(valid,(maps(pred,s)-y)**2,0).sum(1) for s in shapes])
    days=valid.sum(1)
    gain=pd.DataFrame((errors[:,[0]]-errors)*1e6,index=dates)
    months=gain.groupby(dates.strftime('%Y-%m')).sum()
    result=pd.DataFrame(shapes,columns=['core','tail','knot'])
    result['gain']=gain.sum()/days.sum()
    result['wins']=(months>0).sum()
    result['worst']=months.div(pd.Series(days,index=dates).groupby(dates.strftime('%Y-%m')).sum(),axis=0).min()
    result['eligible']=(result.wins>len(months)/2)&(result.gain>0)
    for year in dates.year.unique():
        ok=dates.year==year
        result[str(year)]=gain[ok].sum()/days[ok].sum()
        result['eligible']&=result[str(year)]>0
    # Favor broad improvements rather than profiles carried by a single extreme day.
    result['without_best']=(gain.sum()-gain.max())/days.sum()
    result['eligible']&=result.without_best>0
    result.loc[0,'eligible']=True
    result['score']=result.without_best+.10*result.worst
    idx=result.loc[result.eligible,'score'].idxmax()
    return shapes[idx],result
