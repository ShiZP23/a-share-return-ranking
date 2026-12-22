"""Post-hoc amplitude-only check. Never replaces the frozen primary selection."""
import json,sys
import pandas as pd
import numpy as np
from inputs17 import OUT,HERE,KEY,N,panel,get_base,evaluate,summarize,paired,digest,threadpool_limits,PRICE
from combine17 import older
from experiment import LOCK,locked
from scale17 import maps,calibrate
EXTRA=OUT/'amplitude_lock_v1.json'

def fit():
    rec=locked()
    s={'parent':digest(LOCK),'code':digest(HERE/'extra.py'),'fraction':rec['fraction'],'style':{}}
    p=panel()
    for track in rec['choices']:
        q,b=get_base(p,track,False)
        old=older(p[PRICE],q,b)[-1][track]
        style,table=calibrate(p,q,old)
        s['style'][track]=list(style)
        table.to_csv(OUT/f'amplitude_{track}_history.csv')
    return s

def run(mode):
    s=fit()
    if mode=='--freeze':
        with EXTRA.open('x') as f:json.dump(s,f,indent=2)
        print(s)
        return
    assert mode in ('--check','--test') and json.loads(EXTRA.read_text())==s
    p=panel(True)
    pairs=[];summary=[]
    for track,style in s['style'].items():
        q,b=get_base(p,track,True)
        old=older(p[PRICE],q,b)[-1][track]
        x=old+s['fraction']*(maps(old,style)-old)
        frame=p.iloc[q[0]*N:][KEY].reset_index(drop=True)
        frame['prediction']=x.ravel()
        file=OUT/f'amplitude_{track}_prediction.parquet'
        if mode=='--test':frame.to_parquet(file,index=False)
        assert pd.read_parquet(file).equals(frame)
        prev=pd.read_parquet(OUT.parent/f'sprint16/filter_{track}_prediction.parquet')
        np.testing.assert_allclose(prev.prediction,old.ravel(),atol=1.e-12,rtol=0)
        assert np.array_equal(x.argsort(axis=1,kind='stable'),old.argsort(axis=1,kind='stable'))
        ic,err,n=evaluate(p,q,[('ref',old),('scaled',x)])
        assert ic.ref.equals(ic.scaled) and len(n)==184 and n.sum()==56658
        tab,m,d=summarize(ic,err,n)
        pair=paired(d,'ref','scaled',block=15)
        pairs.append(dict(track=track,**pair))
        summary.append(dict(track=track,ic=tab.at['scaled','ic'],before=tab.at['ref','mse'],
                            after=tab.at['scaled','mse'],gain_e6=pair['gain_e6'],
                            wins=int(((err.ref-err.scaled).mul(n).groupby(err.index.strftime('%Y-%m')).sum()>0).sum())))
    for name,values in [('pair',pairs),('scores',summary)]:
        table=pd.DataFrame(values)
        file=OUT/f'amplitude_{name}.csv'
        if mode=='--test':table.to_csv(file,index=False)
        pd.testing.assert_frame_equal(table,pd.read_csv(file),atol=1e-13,rtol=1e-12)
        print(table.to_string(float_format='%.12f'))
if __name__=='__main__':
    with threadpool_limits(limits=2,user_api='blas'):run(sys.argv[1])
