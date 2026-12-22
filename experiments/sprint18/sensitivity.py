"""Historical sensitivity only. Remove a month simultaneously in both data sources."""
import numpy as np
import pandas as pd
from run18 import OUT,TRACKS,locked,threadpool_limits
from history18 import metrics

def sensitivity():
    rec=locked()
    d={k:pd.read_parquet(OUT/f'{k}_history.parquet') for k in TRACKS}
    result=[]
    for date in d['rolling'].index.strftime('%Y-%m').unique():
        candidates=None
        for track in TRACKS:
            sub=d[track].loc[d[track].index.strftime('%Y-%m')!=date]
            ic=sub.filter(regex='^ic_').rename(columns=lambda k:k[3:])
            err=sub.filter(regex='^mse_').rename(columns=lambda k:k[4:])
            t,m=metrics(track,ic,err,sub.n.to_numpy(),sub.regime.to_numpy())
            ok=(t.ic>.09)&(t.change>0)&(t.gain_prior>0)&(t.wins_prior>len(m)/2)&(t.state_wins==4)&(t.worst>=t.at['ref','worst'])
            ok&=(t.wins>len(m)/2)&(t.gain>=0)
            for year in sub.index.year.unique():ok&=t[str(year)]>t.at['ref',str(year)]
            if track=='rolling':
                # Keep the four chronological blocks fixed when deleting a month.
                for block in np.array_split(d[track].index.strftime('%Y-%m').unique(),4):
                    x=ic.loc[ic.index.strftime('%Y-%m').isin(block)]
                    ok&=x.mean()>x.prior.mean()
            candidates=ok if candidates is None else candidates&ok
        keep=set(candidates.index[candidates])
        result.append(dict(removed=date,n=len(keep),same=keep==set(rec['keys']),
                           retained=len(keep.intersection(rec['keys'])),choices=' '.join(sorted(keep))))
    a=pd.DataFrame(result)
    a.to_csv(OUT/'sensitivity.csv',index=False)
    print(a.iloc[:,:4].to_string(index=False))
    print('same',a.same.sum(),'empty',a.n.eq(0).sum(),'both',a.retained.eq(2).sum())
if __name__=='__main__':
    with threadpool_limits(limits=2):sensitivity()
