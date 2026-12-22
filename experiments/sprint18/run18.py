"""Single joint rule for two anchors, locked before reading the test split."""
import json,sys
import pandas as pd
import numpy as np
from features18 import (HERE,ROOT,OUT,PRICE,N,KEY,mat,load,panel,get_base,build,prior,digest,evaluate,
                        RULE,threadpool_limits,summarize,paired)
from learn18 import sources,WEIGHTS,infer
from blend18 import historical,dispersion,asymmetric,candidates
from history18 import history,metrics
LOCK=OUT/'freeze.json'
TRACKS=['fixed','rolling']
def hashes():
    files=[HERE/f for f in ['run18.py','history18.py','blend18.py']]+sorted(WEIGHTS.iterdir())
    files+=[OUT/f for f in ['train_hash.json','oof.npz','gates.npz','fixed_history.parquet','rolling_history.parquet']]
    files+=[HERE.parent/f for f in ['sprint15/regimes.py','sprint15/rules.json','sprint15/study15.py','sprint15/replay.py',
            'sprint16/lab.py','sprint16/filter16.py','sprint10/study.py']]
    files+=[OUT.parent/f for f in ['sprint11/dev_predictions.parquet','sprint14/compact_val.parquet',
            'sprint16/scaler.json','sprint16/filter_lock.json']]
    train=sources()
    assert json.loads((OUT/'train_hash.json').read_text())==train
    return {**train,**{str(f.relative_to(ROOT.parent)):digest(f) for f in files}}

def locked():
    record=json.loads(LOCK.read_text())
    assert record['hash']==hashes()
    return record

def historical_table(track):
    d=pd.read_parquet(OUT/f'{track}_history.parquet')
    ic=d.filter(regex='^ic_').rename(columns=lambda s:s[3:])
    err=d.filter(regex='^mse_').rename(columns=lambda s:s[4:])
    return metrics(track,ic,err,d.n.to_numpy(),d.regime.to_numpy())[0]

def screen(tables):
    joint=pd.DataFrame(index=tables['rolling'].index)
    controls={}
    for track,t in tables.items():
        controls[track]={'old_score':t.loc[t.eligible,'score'].idxmax()}
        for name in ['news','stock','time']:
            mask=t.eligible&t.index.str.startswith(name+'__')
            controls[track][name]=t.loc[mask,'score'].idxmax() if mask.any() else 'prior'
        joint[track]=(t.eligible & (t.ic>RULE['goal']) & (t.change>0) & (t.gain_prior>0) &
                      (t.wins_prior>=RULE['min_wins'][track]) & (t.state_wins==4) &
                      (t.worst>=t.loc['ref','worst']))
    joint['temporal']=tables['rolling'].period_wins==4
    joint['keep']=joint.all(axis=1)
    return joint,controls

def transform(x,s):
    core,outer,knot=s
    center=x.clip(-knot,knot)
    return center*core+(x-center)*outer

def calibrate(data):
    # Small common, strictly increasing maps. Do not choose a scale by test performance.
    styles=[(1.,1.,.002)]+[(x,y,k) for x in [.92,.96,1.,1.04] for y in [.96,1.,1.04,1.08]
                            for k in [.001,.002,.004] if x!=y]
    table=pd.DataFrame(styles,columns=['core','outer','knot'])
    ok=np.ones(len(styles),bool)
    for track,(p,q,x) in data.items():
        truth=mat(p.target_log_ret)[q]
        valid=mat(p.is_valid_target)[q].astype(bool)
        keep=valid.sum(1)>0
        months=pd.DatetimeIndex(p.date.iloc[q[keep]*N]).strftime('%Y-%m')
        old=(x-truth)**2
        g=np.array([np.where(valid,old-(transform(x,s)-truth)**2,0.).sum(1)[keep] for s in styles]).T*1e6
        m=pd.DataFrame(g).groupby(months).sum()
        periods=np.stack([part.sum(0) for part in np.array_split(m.to_numpy(),4)])
        wins=(periods>0).sum(0)
        table[track+'_gain']=g.sum(0)/valid.sum()
        table[track+'_wins']=wins
        table[track+'_ex_best']=(g.sum(0)-g.max(0))/valid.sum()
        ok&=(wins>=3)&((m>0).sum(0).to_numpy()>len(m)/2)&(g.sum(0)>g.max(0))
    ok[0]=True
    table['eligible']=ok
    table['score']=table[['fixed_ex_best','rolling_ex_best']].min(axis=1)
    return styles[table.loc[ok,'score'].idxmax()],table

def choose(b,a,raw,g,keys):
    wanted=set(keys)
    result={k:x for k,x in candidates(b,a,raw,g) if k in wanted}
    assert set(result)==wanted
    return result

def average(scores,keys):
    return np.mean([scores[k] for k in keys],axis=0)

def verify(t,track):
    row=t.loc['selected']
    assert row.eligible and row.ic>.09 and row.change>0 and row.gain_prior>0
    assert row.state_wins==4 and row.wins_prior>=RULE['min_wins'][track] and row.worst>=t.at['ref','worst']
    if track=='rolling':assert row.period_wins==4

def freeze():
    if LOCK.exists():raise FileExistsError('Use --test to replay existing choices')
    p=panel()
    tables={k:historical_table(k) for k in TRACKS}
    pool,controls=screen(tables)
    pool.to_csv(OUT/'screen.csv')
    keys=list(pool.index[pool.keep])
    print('equal weights',keys,flush=True)
    assert keys and all(k.startswith('asym__') for k in keys)
    data={};scratch={}
    for track in TRACKS:
        q,b,a,raw,g=historical(p,track)
        merged=average(choose(b,a,raw,g,keys),keys)
        data[track]=(p,q,merged)
        scratch[track]=(b,a,g['regime'][:,0])
    style,table=calibrate(data)
    table.to_csv(OUT/'calibration.csv',index=False)
    print('calibration',style)
    for track,(_,q,x) in data.items():
        b,a,reg=scratch[track]
        ic,err,n=evaluate(p,q,dict(ref=b,prior=a,raw=x,selected=transform(x,style)).items())
        keep=mat(p.is_valid_target)[q].sum(1)>0
        t,m=metrics(track,ic,err,n,reg[keep])
        print(track,t[['ic','mse','sd_month','worst','state_wins','period_wins','gain_prior','wins_prior']].to_string(float_format='%.9f'))
        t.to_csv(OUT/f'{track}_merged.csv')
        m.to_csv(OUT/f'{track}_merged_months.csv')
        verify(t,track)
    rec=dict(keys=keys,controls=controls,style=style,rules=RULE,hash=hashes(),
             drops=['news','stock','time'],weight='equal',placebo_shift=97)
    with LOCK.open('x') as f:json.dump(rec,f,indent=2)

def forecast(b,a,raw,g,rec,track,shuffled):
    keys=rec['keys']
    ctrl=rec['controls'][track]
    models=choose(b,a,raw,g,keys+list(ctrl.values()))
    style=rec['style']
    scores={'ref':b,'prior':a,'raw':average(models,keys)}
    scores['selected']=transform(scores['raw'],style)
    scores.update({k:models[v] for k,v in ctrl.items()})
    for j,k in enumerate(keys):scores['member'+str(j)]=models[k]
    for drop in rec['drops']+['placebo']:
        src=shuffled if drop=='placebo' else raw
        views={k:x for k,x in asymmetric(a,src,g,drop) if k in keys}
        scores[drop if drop=='placebo' else 'no_'+drop]=transform(average(views,keys),style)
    return scores

def test():
    rec=locked()
    p,articles=load(True)
    q,_=get_base(p,'fixed',True)
    inputs,g=build(p[PRICE],articles)
    raw=infer(inputs,q)
    gates={**{k:v[q] for k,v in g.items()},**dispersion(p[PRICE],q)}
    shuffled=infer({**inputs,'news':np.roll(inputs['news'],rec['placebo_shift'],axis=1)},q)
    pairs=[];groups=[]
    for track in TRACKS:
        ids,b=get_base(p,track,True)
        assert np.array_equal(ids,q)
        a=prior(p[PRICE],q,b,track)
        scores=forecast(b,a,raw,gates,rec,track,shuffled)
        x=pd.concat([p.iloc[q[0]*N:][KEY].reset_index(drop=True),
                     pd.DataFrame({k:v.ravel() for k,v in scores.items()})],axis=1)
        x.to_parquet(OUT/f'{track}_all.parquet',index=False)
        x[KEY+['selected']].rename(columns={'selected':'prediction'}).to_parquet(OUT/f'{track}_prediction.parquet',index=False)
        ic,err,n=evaluate(p,q,scores.items())
        assert len(n)==184 and n.sum()==56658 and ic.raw.equals(ic.selected)
        t,m,d=summarize(ic,err,n)
        d['state']=pd.Series(gates['regime'][:,0],index=x.date.iloc[::N]).loc[d.index]
        for state in range(4):
            keep=(d.state==state).to_numpy()
            for k in scores:
                groups.append(dict(track=track,state=state,model=k,days=int(keep.sum()),ic=ic.loc[keep,k].mean(),
                    mse=np.average(err.loc[keep,k],weights=n[keep]),change=(ic[k]-ic.prior)[keep].mean(),
                    gain_prior=np.average((err.prior-err[k])[keep],weights=n[keep])*1e6))
        for k in ['ref','prior','raw','no_news','no_time','no_stock','placebo']:
            for length in (5,15,30):pairs.append(dict(track=track,**paired(d,k,'selected',block=length)))
        print(track,t.loc[['ref','prior','selected']].to_string(float_format='%.10f'),flush=True)
        t.to_csv(OUT/f'{track}_test.csv')
        m.to_csv(OUT/f'{track}_months.csv')
        d.to_csv(OUT/f'{track}_daily.csv')
    pd.DataFrame(groups).to_csv(OUT/'states.csv',index=False)
    pd.DataFrame(pairs).to_csv(OUT/'paired.csv',index=False)

if __name__=='__main__':
    with threadpool_limits(limits=2):{'--freeze':freeze,'--test':test}[sys.argv[1]]()
