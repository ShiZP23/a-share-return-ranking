"""Follow-up to the rotated news control. Choose without using any test label."""
import hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from articles import N,OUT,KEY,prices,rule
from signals import mat,z,px,threadpool_limits
from contest import daily_scores,summary,paired
SAVE=OUT/'placebo'
SAVE.mkdir(exist_ok=True)

def construction(p,q):
    P=px(p)
    days=np.flatnonzero(mat(q)[:,0])
    assert days.min()>=14
    r=mat(P['r'])
    day=mat(P['day'])
    vw=mat(P['vw'])
    cur=r[days]
    scale=mat(P['risk'])[days].clip(.007,.055)
    groups={k:[] for k in ['similar','random','shared','style']}
    def norm(x): return mat(z(x))
    def match(scores,s=18):
        np.fill_diagonal(scores,-np.inf)
        return np.argpartition(-scores,s,axis=1)[:,:s]
    def cos(a):
        a=a-a.mean(1,keepdims=True)
        a=a/np.sqrt((a**2).sum(1,keepdims=True)+1e-9)
        return a@a.T
    for i in days:
        look=slice(i-14,i)
        a=cos(r[look].T)
        b=cos(day[look].T)
        c=cos((r-day)[look].T)
        rng=np.random.default_rng(401+int(p.date.iloc[i*N].strftime('%Y%m%d')))
        # Random ranks contain no text or stock returns.
        groups['random'].append(match(rng.random((N,N))))
        groups['similar'].append(match(a))
        groups['shared'].append(match((a+b+c)/3))
        desc=np.stack([mat(P[k])[i] for k in ('risk','size','cost','beta','trend')],axis=1)
        u=rankdata(desc,axis=0)/N
        groups['style'].append(match(2*(u@u.T)-(u*u).sum(1)[None,:]))
    groups={k:np.asarray(v) for k,v in groups.items()}
    signals={}
    def add(k,v): signals[k]=z(v)
    for name,a in dict(close=cur,intraday=day[days],gap=(r-day)[days],vwap=vw[days],
                       settled=cur-vw[days],early=day[days]-vw[days]).items():
        centered=a-np.median(a,axis=1,keepdims=True)
        add(name,-centered)
        add(name+'_robust',-np.tanh(norm(centered)))
        add(name+'_risk',-np.tanh(centered/scale))
        add(name+'_rank',-rankdata(a,axis=1))
        for group,ind in groups.items():
            peers=a[np.arange(len(a))[:,None,None],ind]
            drift=peers.mean(2)-a
            add(group+'_'+name,np.tanh(norm(drift)))
            add(group+'_'+name+'_risk',np.tanh(drift/scale))
            if name=='close':
                add(group+'_peer_only',peers.mean(2))
                add(group+'_tight',np.tanh(norm(peers[:,:,:5].mean(2)-a)))
    # Preserve large discontinuities, adapt to volume or dispersion, and isolate common styles.
    mask=(abs(cur)<.068)
    dispersion=cur.std(1,keepdims=True)
    high=mat(P['vol'])[days]>.2
    for name in ['close_robust','close_risk','similar_close','shared_close','random_close','style_close']:
        v=mat(signals[name])
        add(name+'_quiet',v*mask*~high)
        add(name+'_active',v*mask*high)
        add(name+'_middle',v*mask)
        add(name+'_unit',v*mask/(.5+scale/.02))
        signals[name+'_calm']=(v*np.clip(.016/(dispersion+.0001),.4,1.4)).ravel()
        signals[name+'_turbulent']=(v*np.clip(dispersion/.016,.4,1.4)).ravel()
        risk=np.stack([norm(mat(P[k])[days]) for k in ['size','cost','risk','beta','trend']],axis=2)
        add(name+'_neutral',v-(risk@(np.linalg.pinv(risk)@v[:,:,None]))[:,:,0])
    return pd.DataFrame(signals)

def pick(stats,monthly,d):
    t=stats.copy()
    t['wins']=monthly.gt(monthly.RM,axis=0).sum()
    t['gain']=(t.loc['RM','mse']-t.mse)*1e6
    for year in (2024,2025):
        t[str(year)]=d.loc[d.index.year==year,['ic_'+c for c in stats.index]].mean().to_numpy()
    t['score']=t.ic-.15*t.sd_month+.003*t.gain
    ok=(t['2024']>t.loc['RM','2024'])&(t['2025']>t.loc['RM','2025'])&(t.wins>=9)&(t.gain>=0)
    ok.loc['RM']=True
    t['eligible']=ok
    return t.loc[ok,'score'].idxmax(),t

def run(final):
    rule()
    tag='test' if final else 'history'
    digest=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if final:
        lock=json.loads((SAVE/'choice.json').read_text())
        assert lock['hash']==digest
    p=prices(final)
    if final:
        base=pd.read_parquet(OUT/'compact_test.parquet',columns=KEY+['RM'])
        q=p.split.eq('test')
    else:
        base=pd.read_parquet(OUT.parent/'sprint11/dev_predictions.parquet',columns=KEY+['RM'])
        q=p.date.ge(base.date.min())
    assert p.loc[q,KEY].reset_index(drop=True).equals(base[KEY])
    drivers=construction(p,q)
    columns={k+'_'+str(s):base.RM.to_numpy()+s*1e-6*drivers[k].to_numpy()
             for k in drivers for s in (75,150,250)}
    predictions=pd.concat([base,pd.DataFrame(columns)],axis=1)
    del columns
    predictions.to_parquet(SAVE/f'{tag}.parquet',index=False)
    dates=p[q].reset_index(drop=True)
    mask=dates.is_valid_target
    true=dates.loc[mask,'target_log_ret'].to_numpy()
    cols=list(predictions.columns[2:])
    chunks=[]
    for j in range(0,len(cols),32):
        fields=cols[j:j+32]
        x=predictions.loc[mask,KEY+fields].copy()
        x['y']=true
        x['fold']=x.date.dt.strftime('%Y-%m')
        d=daily_scores(x,fields)
        chunks.append(d if j==0 else d.drop(columns=['fold','n']))
    d=pd.concat(chunks,axis=1)
    t=summary(d,cols)
    monthly=d[['ic_'+k for k in cols]].groupby(d.fold).mean()
    monthly.columns=cols
    t['sd_month']=monthly.std()
    t['worst']=monthly.min()
    if not final:
        key,t=pick(t,monthly,d)
        lock=dict(hash=digest,chosen=key,models=cols)
        (SAVE/'choice.json').write_text(json.dumps(lock,indent=2))
    assert cols==lock['models']
    key=lock['chosen']
    t.to_csv(SAVE/f'{tag}.csv')
    monthly.to_csv(SAVE/f'months_{tag}.csv')
    d.to_csv(SAVE/f'daily_{tag}.csv')
    print('selected',key,flush=True)
    print(t.loc[list(dict.fromkeys(['RM',key,t.ic.idxmax(),t.mse.idxmin()]))].to_string(float_format='%.9f'))
    if final:
        checks=['close_robust_150','similar_close_150','random_close_150','shared_close_150','style_close_150']
        pd.DataFrame([paired(d,'RM',k) for k in dict.fromkeys([key,*checks,t.ic.idxmax()])]).to_csv(SAVE/'paired.csv',index=False)
        print(t.loc[checks].to_string(float_format='%.9f'))
        # Reconstruct directly from raw split fields for an independent second calculation.
        c=mat(dates.close)
        traded=mat(dates.istrade)==1
        ok=traded[1:]&traded[:-1]
        y=np.log(c[1:]/c[:-1])
        vals=predictions[cols].to_numpy().reshape(len(c),N,-1)[:-1]
        np.testing.assert_allclose(t.mse,((vals[ok]-y[ok,None])**2).mean(0),atol=1e-14,rtol=0)
        rho=[]
        for a,b,v in zip(vals,y,ok):
            r=rankdata(np.column_stack([a[v],b[v]]),axis=0)
            rho.append(np.corrcoef(r.T)[-1,:-1])
        np.testing.assert_allclose(t.ic,np.mean(rho,axis=0),atol=1e-12,rtol=0)
        print('verified',len(t),int(ok.sum()),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=2): run('--test' in sys.argv)
