"""Choose a ranking model and a monotone return calibration on past months only."""
import hashlib
import json
import sys

import numpy as np
import pandas as pd

from setup_data import HERE, OUT, KEYS, N, DEV, TEST, old, panel, threadpool_limits
from regime import make, change
from level import market, scale

LOCK=OUT/'freeze.json'
OPTIONS=['RM','V','G','S','GS','P','B','T','L','Mix']
SCALES=['identity','compressed','tails','linear','quiet']
OFFSETS=['zero','constant','short','ridge','cautious']


def signature():
    return {k:hashlib.sha256((HERE/k).read_bytes()).hexdigest() for k in
            ['setup_data.py','peers.py','regime.py','level.py','blend.py']}


def check_lock():
    spec=json.loads(LOCK.read_text())
    if spec['code']!=signature():
        raise ValueError('Code changed since development')
    return spec


def reorder(values,score):
    # All 308 names included before applying eligibility for scoring.
    out=np.empty_like(values)
    np.put_along_axis(out,np.argsort(score,axis=1,kind='stable'),np.sort(values,axis=1),axis=1)
    return out


def forecast(frame,state,drift):
    assert set(old.LABELS).isdisjoint(frame)
    def m(key):
        return frame[key].to_numpy().reshape(-1,N)
    a=m('RM')
    v=m('risk')
    gate=m('M')-m('E3')
    rest=state['style_rest']*.0005
    low=state['low']*.00005
    peer=-m('preturn')*.00005
    gap=m('ov')*.00008
    v2=v*v
    # Test the main transformations and their economic ablations, not a test-period grid.
    scores={'V':a/v2,'G':(a+.6*gate)/v2,'S':(a+rest)/v2,
            'GS':(a+rest+.6*gate)/v2,'P':(a+rest+.6*gate+peer)/v2,
            'B':(a+rest+gate+peer+gap)/v2,
            'T':(a+rest+gate+peer+low)/v2,
            'L':(a+rest+gate+peer+low)/(v2*v)}
    scores['Mix']=np.mean([np.clip(x/.001,-5,5) for x in
                           [scores['P'],scores['B'],scores['T'],scores['L']]],axis=0)
    result=frame[KEYS+['fold','RM']].copy()
    for k,score in scores.items():
        result[k]=reorder(a,score).ravel()
    for k,s in drift.items():
        result['offset_'+k]=np.repeat(s,N)
    assert np.isfinite(result.select_dtypes('number')).all().all()
    return result


def predict(x,info,folds):
    results=[]
    for f in folds:
        q=x[x.fold.eq(f['name'])].drop(columns=old.LABELS)
        results.append(forecast(q,change(info,f),market(info,f)))
    return pd.concat(results,ignore_index=True)


def scored(pred,x):
    return pred.merge(x.loc[x.valid,KEYS+['y','gap','day']],on=KEYS,validate='1:1')


def table(d,cols):
    b=old.summary(d,cols)
    ms=d[['ic_'+c for c in cols]].groupby(d.index.strftime('%Y-%m')).mean()
    ms.columns=cols
    b['monthly_mean']=ms.mean()
    b['monthly_sd']=ms.std(ddof=1)
    b['worst']=ms.min()
    b['bottom_quarter']=ms.apply(lambda z:z.nsmallest(int(np.ceil(len(z)/4))).mean())
    b['without_best']=[(d['ic_'+c].sum()-d.loc[d.index.strftime('%Y-%m')==ms[c].idxmax(),'ic_'+c].sum())/
                      (len(d)-(d.index.strftime('%Y-%m')==ms[c].idxmax()).sum()) for c in cols]
    b['better_months']=(ms.sub(ms.RM,axis=0)>0).sum()
    return b,ms


def select(d):
    tab,ms=table(d,OPTIONS)
    # Require improved dispersion and lower-tail IC; emphasize daily IC, then weak months.
    tab['valid']=(tab.monthly_sd<=tab.loc['RM','monthly_sd']) & (tab.bottom_quarter>=tab.loc['RM','bottom_quarter']) & (tab.mse<=tab.loc['RM','mse'])
    tab['score']=.70*tab.ic+.15*tab.bottom_quarter+.15*tab.without_best-.10*tab.monthly_sd
    return tab,tab.loc[tab.valid,'score'].idxmax()


def calibrate(q,choice):
    return scale(q[choice['model']].to_numpy(),choice['scale'])+q['offset_'+choice['offset']].to_numpy()


def tune(q,model):
    rows=[]
    for offset in OFFSETS:
        for factor in SCALES:
            config=dict(model=model,scale=factor,offset=offset)
            error=(calibrate(q,config)-q.y)**2
            gain=(q.RM-q.y)**2-error
            monthly=gain.groupby(q.date.dt.strftime('%Y-%m')).mean()*1e6
            rows.append(dict(**config,mse=error.mean(),gain=gain.mean()*1e6,
                       gain_2024=gain[q.date.dt.year==2024].mean()*1e6,
                       gain_2025=gain[q.date.dt.year==2025].mean()*1e6,
                       positive=(monthly>0).sum(),median=monthly.median(),
                       score=.5*gain.mean()*1e6+.5*monthly.median()))
    table=pd.DataFrame(rows)
    good=table[(table.gain_2024>=0)&(table.gain_2025>=0)]
    top=(good if len(good) else table).sort_values('score',ascending=False).iloc[0]
    return table,{k:top[k] for k in ['model','scale','offset']}


def run(final):
    if final:
        choice=check_lock()
    x=panel(final)
    info=make(final)
    with threadpool_limits(limits=2,user_api='blas'):
        pred=predict(x,info,TEST if final else DEV)
    q=scored(pred,x)
    if not final:
        d=old.daily_scores(q,OPTIONS)
        tab,leader=select(d)
        cal,rule=tune(q,leader)
        choice={**rule,'code':signature(),'validation':tab.to_dict('index'),
                'rank_objective':'0.70 daily IC + 0.15 bottom quarter + 0.15 excluding best month - 0.10 monthly SD; SD, lower quartile and MSE no worse than RM',
                'targets_relative_to_RM':{'ic':2.,'mse':.5}}
        if LOCK.exists():
            assert choice==check_lock()
        else:
            LOCK.write_text(json.dumps(choice,indent=2))
        tab.to_csv(OUT/'selection.csv')
        cal.to_csv(OUT/'calibration.csv',index=False)
        print(tab[['ic','monthly_sd','bottom_quarter','worst','better_months','valid','score']].round(6))
    print('Selected',choice['model'],choice['scale'],choice['offset'])
    pred['selected']=calibrate(pred,choice)
    q=scored(pred,x)
    cols=OPTIONS+['selected']
    d=old.daily_scores(q,cols)
    b,m=table(d,cols)
    prefix='test' if final else 'dev'
    b.to_csv(OUT/(prefix+'.csv'))
    m.to_csv(OUT/(prefix+'_months.csv'))
    d.to_csv(OUT/(prefix+'_daily.csv'))
    pred.to_parquet(OUT/(prefix+'_predictions.parquet'),index=False)
    pd.concat({f:old.summary(g,cols) for f,g in d.groupby('fold')},names=['fold']).to_csv(OUT/(prefix+'_folds.csv'))
    print(b.to_string(float_format='%.9f'))


if __name__=='__main__':
    run('--test' in sys.argv)
