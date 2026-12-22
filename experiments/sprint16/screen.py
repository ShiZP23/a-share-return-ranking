"""Lock the historical winner and each family's best eligible comparator before testing."""
import json,sys
import numpy as np
import pandas as pd
from lab import (N,PRICE,ROOT,HERE,OUT,RULE,KEY,digest,select,evaluate,panel,get_base,features,
                 fit_states,subset,threadpool_limits)
from trials import FAMILIES,predict
LOCK=OUT/'freeze.json'
def hashes():
    paths=[HERE/k for k in ('lab.py','trials.py','screen.py','replay16.py')]
    paths+=[HERE.parent/'sprint15'/k for k in ['regimes.py','rules.json','study15.py','replay.py']]
    paths+=[ROOT/'src/data.py',ROOT.parent/'splits/train/prices.csv',ROOT.parent/'splits/val/prices.csv',
            OUT.parent/'sprint11/dev_predictions.parquet',OUT.parent/'sprint14/compact_val.parquet',
            OUT/'scaler.json']
    return {str(p.relative_to(ROOT.parent)):digest(p) for p in paths}

def choose(track,ic,err,n):
    key,t,m=select(track,ic,err,n)
    pool={}
    for fam in FAMILIES:
        sub=t[t.index.str.startswith(fam+'__')&t.eligible]
        pool[fam]=sub.score.idxmax() if len(sub) else 'ref'
    return {'selected':key,**pool},t,m

def write_daily(name,ic,err,n):
    d=pd.concat([ic.add_prefix('ic_'),err.add_prefix('mse_')],axis=1)
    d['n']=n
    d.to_parquet(OUT/(name+'.parquet'))
    return d

def run(freeze):
    if LOCK.exists():raise FileExistsError('Existing rules already locked. Use replay16.py.')
    p=panel()
    S,H=features(p[PRICE])
    stats=fit_states(p,H)
    record=dict(protocol=RULE,choices={},historical={})
    if freeze:(OUT/'scaler.json').write_text(json.dumps(stats,indent=2))
    for track in RULE['anchors']:
        q,base=get_base(p,track,False)
        s,h=subset(S,H,q)
        ic,err,n=evaluate(p,q,predict(s,h,stats,base))
        choices,t,m=choose(track,ic,err,n)
        tag=track+('_history' if freeze else '_dev')
        record['choices'][track]=choices
        t.to_csv(OUT/(tag+'.csv'))
        m.to_csv(OUT/(tag+'_months.csv'))
        if freeze:
            write_daily(tag+'_daily',ic,err,n)
            record['historical'][track]=digest(OUT/(tag+'_daily.parquet'))
        print(track,len(t),int(t.eligible.sum()),choices,len(ic),n.sum(),flush=True)
        print(t.loc[list(dict.fromkeys(['ref','prior',*choices.values()]))].to_string(float_format='%.8f'),flush=True)
        print(t.loc[t.eligible].nlargest(8,'score').to_string(float_format='%.8f'),flush=True)
    if freeze:
        record['hashes']=hashes()
        LOCK.write_text(json.dumps(record,indent=2))

def locked():
    record=json.loads(LOCK.read_text())
    assert record['hashes']==hashes() and record['protocol']==RULE
    for t,h in record['historical'].items():assert digest(OUT/(t+'_history_daily.parquet'))==h
    return record,json.loads((OUT/'scaler.json').read_text())

if __name__=='__main__':
    with threadpool_limits(limits=2):run('--freeze' in sys.argv)
