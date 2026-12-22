"""Lock decisions on history, then replay a fixed set of comparisons."""
from inputs17 import (HERE,ROOT,OUT,FIELDS,N,KEY,RULE,prepare,panel,get_base,evaluate,
                      select,digest,summarize,paired,threadpool_limits)
from combine17 import context,predictions,run_networks,residual
from net17 import CELLS,infer
from scale17 import maps,calibrate
import json,sys
import pandas as pd
import numpy as np

LOCK=OUT/'freeze.json'
MODES=['rotate','edges','adapt','dro']
def sources():
    paths=[HERE/k for k in ['experiment.py','net17.py','inputs17.py','combine17.py','scale17.py']]
    paths+=sorted((OUT/'weights').glob('*.pt'))
    paths+=[OUT/'training_source.json',OUT/'train.json',ROOT/'src/data.py']
    paths+=[HERE.parent/f for f in ['sprint16/lab.py','sprint16/filter16.py','sprint15/regimes.py',
            'sprint15/rules.json','sprint15/study15.py','sprint15/replay.py','sprint10/study.py']]
    paths+=[OUT.parent/f for f in ['sprint16/scaler.json','sprint16/filter_lock.json',
                                    'sprint11/dev_predictions.parquet','sprint14/compact_val.parquet']]
    paths+=[ROOT.parent/'splits'/s/'prices.csv' for s in ['train','val']]
    return {str(f.relative_to(ROOT.parent)):digest(f) for f in paths}

def locked():
    rec=json.loads(LOCK.read_text())
    assert rec['hash']==sources()
    return rec

def choices(t,winner):
    c={'uncal':winner}
    def best(ok,fallback):
        keep=t.eligible & ok
        return t.loc[keep,'score'].idxmax() if keep.any() else fallback
    for name in ('control','graph','meta','dro','joint'):
        c['fam_'+name]=best(t.index.str.startswith(name+'__'),'ref')
    c['defensive']=best((t.ic>t.at['prior','ic'])&(t.worst>=t.at['ref','worst'])&
                         (t.sd_month<=t.at['ref','sd_month'])&(t.mse<=t.at['prior','mse']),'prior')
    return c

def freeze():
    if LOCK.exists():raise FileExistsError('Use --test with the existing lock')
    for name,h in json.loads((OUT/'training_source.json').read_text()).items():
        assert digest(HERE/name)==h
    rec={'rules':RULE,'choices':{},'style':{},'fraction':.5,'controls':MODES,
         'equal_tilt':.000125,'hash':sources()}
    p=panel()
    qr,_=get_base(p,'rolling',False)
    raw=run_networks(prepare(p[FIELDS]),qr)
    for track in RULE['anchors']:
        q,b=get_base(p,track,False)
        assert np.array_equal(q,qr[-len(q):])
        ctx=context(p,q,b,track,{k:x[-len(q):] for k,x in raw.items()})
        ic,err,n=evaluate(p,q,predictions(ctx))
        chosen,t,m=select(track,ic,err,n)
        rec['choices'][track]=choices(t,chosen)
        x=dict(predictions(ctx,{chosen}))[chosen]
        style,tab=calibrate(p,q,x)
        rec['style'][track]=style
        print(track,len(t),int(t.eligible.sum()),len(n),n.sum(),style,rec['choices'][track],flush=True)
        print(t.loc[['ref','prior',chosen]].to_string(float_format='%.10f'))
        t.to_csv(OUT/f'{track}_selection.csv')
        m.to_csv(OUT/f'{track}_history_months.csv')
        tab.to_csv(OUT/f'{track}_calibration.csv')
        d=pd.concat([ic.add_prefix('ic_'),err.add_prefix('mse_')],axis=1)
        d['n']=n
        d.to_parquet(OUT/f'{track}_history_daily.parquet')
    assert rec['hash']==sources()
    with LOCK.open('x') as f:json.dump(rec,f,indent=2)

def off(k,feature):
    return '_'.join(s for s in k.split('_') if s!=feature) or 'plain'

def contrasts(a,q,raw,mode):
    if mode=='dro':return {k:raw[off(k,'dro')] for k in CELLS}
    feature='meta' if mode=='adapt' else 'graph'
    return {k:infer(a,q-14,k,mode) if feature in k else raw[k] for k in CELLS}

def predict(p,q,b,track,raw,checks,rec):
    keys=rec['choices'][track]
    style=rec['style'][track]
    def adjust(x):return x+rec['fraction']*(maps(x,style)-x)
    ctx=context(p,q,b,track,raw)
    res=dict(predictions(ctx,set(keys.values())|{'ref','prior'}))
    scores={k:res[k] for k in ['ref','prior']}
    scores.update({k:res[v] for k,v in keys.items()})
    scores['selected']=adjust(scores['uncal'])
    scores['full_scale']=maps(scores['uncal'],style)
    for cell in CELLS:
        extra=residual(ctx['pred'][cell]['rank'],ctx['s']['vwap'])
        scores['equal_'+cell]=scores['prior']+rec['equal_tilt']*extra
    for mode,data in checks.items():
        alternate=context(p,q,b,track,data)
        target=keys['uncal']
        scores['ablate_'+mode]=adjust(dict(predictions(alternate,{target}))[target])
    return scores

def test():
    rec=locked()
    p=panel(True)
    q,_=get_base(p,'fixed',True)
    a=prepare(p[FIELDS])
    raw=run_networks(a,q)
    checks={mode:contrasts(a,q,raw,mode) for mode in rec['controls']}
    pairs=[]; effects=[]
    for track in RULE['anchors']:
        ids,b=get_base(p,track,True)
        assert np.array_equal(q,ids)
        scores=predict(p[FIELDS],q,b,track,raw,checks,rec)
        idx=p.iloc[q[0]*N:][KEY].reset_index(drop=True)
        frame=pd.concat([idx,pd.DataFrame({k:v.ravel() for k,v in scores.items()})],axis=1)
        frame.to_parquet(OUT/f'{track}_all.parquet',index=False)
        frame[KEY+['selected']].rename(columns={'selected':'prediction'}).to_parquet(OUT/f'{track}_prediction.parquet',index=False)
        ic,err,n=evaluate(p,q,scores.items())
        assert n.sum()==56658 and len(n)==184
        t,m,d=summarize(ic,err,n)
        assert ic.selected.equals(ic.uncal) and ic.full_scale.equals(ic.uncal)
        d['group']=pd.Series(a['group'][q-14].numpy(),index=idx.date.iloc[::N]).loc[d.index]
        t.to_csv(OUT/f'{track}_test.csv')
        m.to_csv(OUT/f'{track}_months.csv')
        d.to_csv(OUT/f'{track}_daily.csv')
        for k in ['ref','prior','uncal']:
            for length in [5,15,30]:
                pairs.append(dict(track=track,**paired(d,k,'selected',block=length)))
        for factor in ['graph','meta','dro']:
            for tag in CELLS:
                if factor not in tag:continue
                on,other='equal_'+tag,'equal_'+off(tag,factor)
                for group in [-1,*range(8)]:
                    keep=np.ones(len(n),bool) if group==-1 else d.group.to_numpy()==group
                    if not keep.any():continue
                    effects.append(dict(track=track,factor=factor,on=tag,group=group,days=int(keep.sum()),
                        delta_ic=(ic[on]-ic[other])[keep].mean(),
                        gain_e6=np.average((err[other]-err[on])[keep],weights=n[keep])*1e6))
        print(track,t.loc[['prior','selected','uncal','defensive']].to_string(float_format='%.9f'),flush=True)
    pd.DataFrame(pairs).to_csv(OUT/'paired.csv',index=False)
    pd.DataFrame(effects).to_csv(OUT/'effects.csv',index=False)

if __name__=='__main__':
    with threadpool_limits(limits=2,user_api='blas'):
        {'--freeze':freeze,'--test':test}[sys.argv[1]]()
