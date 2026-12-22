"""Select additions to frozen baselines on validation only. Replay the full menu on test."""
import json, sys
import numpy as np
import pandas as pd
from articles import HERE, KEY, OUT, N, rule, manifest
from signals import inputs, mat, px, mean, Ridge, StandardScaler, threadpool_limits
sys.path.insert(0,str(HERE.parent/'sprint10'))
from study import daily_scores, summary, paired

REFS=['F_mixed','RM']
SCALES=(50,125,250)
def market(p,n,part):
    P=px(p)
    h=p[p.split.eq('train')]
    ok=mat(h.is_valid_target)
    y=mat(h.target_log_ret)
    ids=np.flatnonzero((ok.sum(1)>280)&(np.arange(len(ok))>=14))
    q=np.flatnonzero(mat(p.split.eq(part))[:,0])
    assert ids.max()<len(ok)-1
    target=(np.where(ok,y,0).sum(1)/ok.sum(1).clip(1))[ids]
    def signals(a):
        m=mat(a)
        t=m.mean(1)
        # Rolling history is of raw daily aggregates, not of past 15-day statistics.
        hist=pd.Series(t).rolling(15,min_periods=1)
        return [t,m.std(1),t-hist.mean().to_numpy(),pd.Series(t).rolling(3,min_periods=1).mean().to_numpy()]
    a=sum([signals(P[k]) for k in ('r','day','gap','vw','range')],[])
    b=sum([signals(n[k]) for k in 'count late tone bsent bchange revision conflict bflow bfuture bissue bearn'.split()],[])
    out={}
    for group,features in [('prices',a),('news',b),('both',a+b)]:
        X=np.column_stack(features)
        X=StandardScaler().fit(X[ids]).transform(X).clip(-4,4)
        for strength in (3,15):
            reg=Ridge(alpha=strength*len(ids)).fit(X[ids],target.clip(-.035,.035))
            bias=reg.predict(X[q])-reg.intercept_
            out[group+str(strength)]=np.repeat(bias.clip(-.002,.002),N)
    return out

def scores(p,x,part,tag):
    cols=list(x.columns[2:])
    assert np.isfinite(x[cols].to_numpy()).all()
    y=p.loc[p.is_valid_target & p.split.eq(part),KEY+['target_log_ret']].rename(columns={'target_log_ret':'y'})
    assert len(y)=={'val':23712,'test':56658}[part]
    daily=[]
    for i in range(0,len(cols),40):
        keys=cols[i:i+40]
        t=x[KEY+keys].merge(y,on=KEY,validate='1:1')
        assert len(t)==len(y)
        t['fold']=t.date.dt.strftime('%Y-%m')
        d=daily_scores(t,keys)
        daily.append(d.drop(columns=['n','fold']) if i else d)
    d=pd.concat(daily,axis=1)
    table=summary(d,cols)
    monthly=d[['ic_'+k for k in cols]].groupby(d.fold).mean()
    monthly.columns=cols
    table['sd_month']=monthly.std()
    table['worst']=monthly.min()
    table['exclude_best']=(monthly.sum()-monthly.max())/(len(monthly)-1)
    table.to_csv(OUT/f'{tag}_{part}.csv')
    return d,table,monthly

def choose(tab,months,ref):
    t=tab.loc[[k for k in tab.index if k==ref or k.startswith(ref+'__')]].copy()
    t['wins']=(months[t.index].sub(months[ref],axis=0)>0).sum()
    t['gain_e6']=(t.at[ref,'mse']-t.mse)*1e6
    t['robust']=.5*t.ic+.5*t.exclude_best-.15*t.sd_month+.003*t.gain_e6
    real=~t.index.str.contains('rotate_|__bias_')
    t['eligible']=real & (t.wins>=3) & (t.ic>t.at[ref,'ic']) & (t.gain_e6>=0)
    t.at[ref,'eligible']=True
    key=t.loc[t.eligible,'robust'].idxmax()
    # Market shifts have identical ordering. Require 3/4 months of lower MSE separately.
    return key,t

def run(final):
    part='test' if final else 'val'
    if final: frozen=rule()
    p,news=inputs(final)
    anchors=pd.read_parquet(OUT.parent/'sprint13'/f'predictions_{part}.parquet',columns=KEY+REFS)
    beams=pd.read_parquet(OUT/f'signals_{part}.parquet')
    assert anchors[KEY].equals(beams[KEY]) and beams[KEY].equals(p.loc[p.split.eq(part),KEY].reset_index(drop=True))
    moves=market(p,news,part)
    del news
    pred={}
    for ref in REFS:
        base=anchors[ref].to_numpy()
        for k in beams.columns[2:]:
            for s in SCALES: pred[f'{ref}__{k}__{s}']=base+s*1e-6*beams[k].to_numpy()
        for k,v in moves.items(): pred[ref+'__bias_'+k]=base+v
    x=pd.concat([anchors,pd.DataFrame(pred)],axis=1)
    del pred
    x.to_parquet(OUT/f'predictions_{part}.parquet',index=False)
    _,solo,_=scores(p,pd.concat([beams[KEY],beams.iloc[:,2:]*.0005],axis=1),part,'solo')
    d,tab,m=scores(p,x,part,'menu')
    d.to_csv(OUT/f'daily_{part}.csv')
    m.to_csv(OUT/f'months_{part}.csv')
    if not final:
        frozen={'source':manifest(),'models':list(tab.index),'selected':{},'bias':{}}
        tables=[]
        for ref in REFS:
            key,t=choose(tab,m,ref)
            tables.append(t)
            frozen['selected'][ref]=key
            bias=[ref]+[ref+'__bias_'+k for k in moves]
            errors=d[['mse_'+k for k in bias]].mul(d.n,axis=0).groupby(d.fold).sum()
            wins=errors.lt(errors.iloc[:,0],axis=0).sum()
            viable=[ref]+[k for k in bias[1:] if wins['mse_'+k]>=3]
            frozen['bias'][ref]=tab.loc[viable,'mse'].idxmin()
        pd.concat(tables).to_csv(OUT/'selection.csv')
        (OUT/'freeze.json').write_text(json.dumps(frozen,indent=2))
    assert list(tab.index)==frozen['models']
    both=anchors.copy()
    for ref in REFS:
        both[ref+'_joint']=x[frozen['selected'][ref]]+(x[frozen['bias'][ref]]-x[ref])
        both[ref+'_selected']=x[frozen['selected'][ref]]
    both.to_parquet(OUT/f'compact_{part}.parquet',index=False)
    joint,stats,_=scores(p,both,part,'compact')
    print(stats.to_string(float_format='%.10f'))
    pairs=[paired(joint,ref,ref+'_joint') for ref in REFS]
    for ref in REFS:
        chosen=frozen['selected'][ref]
        market_choice=frozen['bias'][ref]
        subset=tab.loc[[k for k in tab.index if k.startswith(ref+'__')]]
        print(ref,chosen,market_choice,flush=True)
        print(tab.loc[list(dict.fromkeys([ref,chosen,market_choice,subset.ic.idxmax(),subset.mse.idxmin()]))].to_string(float_format='%.10f'))
        for k in set([chosen,market_choice,ref+'__ensemble__125',ref+'__passages_neutral__125']):
            pairs.append(paired(d,ref,k))
        print('monthly',m[[ref,chosen]].round(6))
    pd.DataFrame(pairs).sort_values(['reference','model']).to_csv(OUT/f'paired_{part}.csv',index=False)
    print(solo.nlargest(6,'ic').to_string(),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=2): run('--test' in sys.argv)
