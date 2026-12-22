"""Select by the weakest historical month and seal the choice before test replay."""
from defend19 import *

def hashes():
    train=json.loads((OUT/'train_hash.json').read_text())
    assert all(digest(ROOT.parent/k)==h for k,h in train.items())
    paths=[HERE/x for x in ['monitor.py','policies.py','mix.py','safety19.py','defend19.py','run19.py']]
    paths+=[HERE.parent/x for x in ['sprint18/features18.py','sprint16/lab.py','sprint16/filter16.py',
           'sprint15/study15.py','sprint15/rules.json','sprint15/replay.py','sprint10/study.py']]
    paths+=[OUT.parent/x for x in ['sprint11/dev_predictions.parquet','sprint14/compact_val.parquet',
           'sprint16/scaler.json','sprint16/filter_lock.json']]
    paths+=[OUT/x for x in ['signals.npz','memory.npz','train_hash.json']]+sorted(OUT.glob('fold*.npz'))
    paths+=[OUT/f'{track}_{name}_daily.parquet' for track in TRACKS for name in ['history','search']]
    return {**train,**{str(x.relative_to(ROOT.parent)):digest(x) for x in paths}}

def locked():
    rec=json.loads(LOCK.read_text())
    assert rec['hash']==hashes()
    return rec

def history(track,group='history'):
    d=pd.read_parquet(OUT/f'{track}_{group}_daily.parquet')
    ic=d.filter(regex='^ic_').rename(columns=lambda k:k[3:])
    err=d.filter(regex='^mse_').rename(columns=lambda k:k[4:])
    return tables(track,ic,err,d.n.to_numpy(),d.state.to_numpy())[0]

def choose(tables):
    f,r=tables['fixed'],tables['rolling']
    s=pd.DataFrame(index=r.index)
    for k,t in tables.items():
        s[k]=t.eligible&(t.ic>.09)&(t.delta>0)&(t.mse_gain>0)&(t.wins_old>=RULE['min_wins'][k])
        s[k+'_states']=t[['s0','s1','s2','s3']].min(axis=1)>0
    s['periods']=r[['d0','d1','d2','d3']].min(axis=1)>0
    s['keep']=s.all(axis=1)
    s['floor']=np.minimum(f.worst,r.worst)
    s['score']=(f.score+r.score)*.5
    s['mean']=(f.ic+r.ic)*.5
    keys=s[s.keep].sort_values(['floor','score'],ascending=False)
    if not len(keys):return 'prior',s
    return keys.index[0],s

def controls(tables,s):
    out={}
    for k,t in tables.items():
        early=history(k,'search')
        selection={'best_mean':s.loc[s.keep,'mean'].idxmax(),'old_rule':t.loc[t.eligible,'score'].idxmax()}
        for name in ['factor','dist','switch']:
            ix=early.index.str.startswith(name+'__')&early.eligible
            selection[name]=early.loc[ix,'score'].idxmax()
        for name,prefix in [('double','dual_'),('capped','cap_'),('distribution','expect__')]:
            ix=t.index.str.startswith(prefix)&t.eligible
            selection[name]=t.loc[ix,'score'].idxmax()
        out[k]=selection
    return out

def predict_one(a,f,m,key,ablate=''):
    name, (pred,g) = next(two_stage(a,f,m,{key},ablate,True))
    assert name==key
    return pred,g

def calibrated(x,g,style):
    mid,tail,k=style
    core=x.clip(-k,k)
    return x+g*((mid-1)*core+(tail-1)*(x-core))

def calibration(dev):
    styles=[(1.,1.,.002)]+[(mid,tail,k) for mid in [.9,.95,1.,1.05] for tail in [.95,1.,1.05,1.1]
                            for k in [.001,.002,.004] if mid!=tail]
    tab=pd.DataFrame(styles,columns=['mid','tail','knot'])
    accepted=np.ones(len(tab),bool)
    for track,(p,q,x,g) in dev.items():
        y=mat(p.target_log_ret)[q]
        ok=mat(p.is_valid_target)[q].astype(bool)
        days=ok.sum(1)>0
        month=p.date.iloc[q[days]*N].dt.strftime('%Y-%m').to_numpy()
        v=np.stack([np.where(ok,(y-x)**2-(y-calibrated(x,g,style))**2,0).sum(1)[days]
                    for style in styles],axis=1)*1e6
        monthly=pd.DataFrame(v).groupby(month).sum().to_numpy()
        tab[track]=(v.sum(0)-v.max(0))/ok.sum()
        tab[track+'_wins']=(monthly>0).sum(0)
        blocks=np.stack([part.sum(0) for part in np.array_split(monthly,4)])
        accepted&=((blocks>0).sum(0)>=3)&((monthly>0).sum(0)>len(monthly)/2)&(tab[track].to_numpy()>0)
    accepted[0]=True
    tab['ok']=accepted
    tab['floor']=tab[list(TRACKS)].min(axis=1)
    return styles[tab.loc[accepted,'floor'].idxmax()],tab

def freeze():
    if LOCK.exists():raise FileExistsError('Selection already locked.')
    book={k:history(k) for k in TRACKS}
    key,s=choose(book)
    assert key!='prior'
    ctrl=controls(book,s)
    s.to_csv(OUT/'screen.csv')
    print('pool',len(s),'eligible',s.keep.sum(),'choice',key,'controls',ctrl)
    p=panel()
    sig,h=read_dev()
    dev={}
    for track in TRACKS:
        q,b,a,f,m=context(p,track,False,sig,h)
        x,g=predict_one(a,f,m,key)
        dev[track]=(p,q,x,g)
    style,tab=calibration(dev)
    tab.to_csv(OUT/'calibration.csv',index=False)
    print('style',style)
    for track,(_,q,x,g) in dev.items():
        ic,err,n=evaluate(p,q,[('one',calibrated(x,g,style))])
        t=book[track].loc[key]
        assert abs(t.ic-ic.one.mean())<1e-12 and np.average(err.one,weights=n)<=t.mse+1e-14
        print(track,'IC',t.ic,'MSE',np.average(err.one,weights=n),'floor',t.worst,'off',int((g==0).sum()))
    rec=dict(key=key,style=style,controls=ctrl,rule=RULE,hash=hashes(),
        tests=['fallback','online','dist','factor'],selection='development gates then max worst month in both histories')
    with LOCK.open('x') as file:json.dump(rec,file,indent=2)

def predict(a,b,f,m,track,rec):
    key=rec['key'];style=rec['style']
    raw,g=predict_one(a,f,m,key)
    scores=dict(ref=b,prior=a,raw=raw,selected=calibrated(raw,g,style))
    for tag in rec['tests']:
        x,w=predict_one(a,f,m,key,tag)
        scores['no_'+tag]=calibrated(x,w,style)
    assert np.array_equal(scores['selected'][g[:,0]==0],a[g[:,0]==0])
    ctrl=rec['controls'][track]
    keys=set(ctrl.values())
    results={k:v for k,v in candidates(a,f,m) if k in keys}
    results.update(dict(two_stage(a,f,m,keys)))
    scores.update({name:results[k] for name,k in ctrl.items()})
    return scores,g

def replay():
    rec=locked()
    p=panel(True)
    ids,sig,h=pack(p,True)
    pairs=[];rows=[]
    for track in TRACKS:
        q,b,a,f,m=context(p,track,True,sig,h)
        assert np.array_equal(ids,q)
        scores,g=predict(a,b,f,m,track,rec)
        x=pd.concat([p.iloc[q[0]*N:][KEY].reset_index(drop=True),pd.DataFrame({k:y.ravel() for k,y in scores.items()})],axis=1)
        x.to_parquet(OUT/f'{track}_all.parquet',index=False)
        x[KEY+['selected']].rename(columns={'selected':'prediction'}).to_parquet(OUT/f'{track}_prediction.parquet',index=False)
        ic,err,n=evaluate(p,q,scores.items())
        assert len(n)==184 and n.sum()==56658 and ic.raw.equals(ic.selected)
        t,months,d=summarize(ic,err,n)
        d['gate']=g[:-1,0];d['regime']=f['state'][:-1,0]
        for name,keep in [('on',d.gate>0),('off',d.gate==0)]+[(str(j),d.regime==j) for j in range(4)]:
            for k in ['selected','prior','no_fallback','no_online','no_dist','no_factor']:
                rows.append(dict(track=track,group=name,days=int(keep.sum()),model=k,ic=ic[k][keep].mean(),
                    mse=np.average(err[k][keep],weights=n[keep]),delta=(ic[k]-ic.prior)[keep].mean(),
                    gain=np.average((err.prior-err[k])[keep],weights=n[keep])*1e6))
        for k in ['ref','prior','raw','no_fallback','no_online','no_dist','no_factor']:
            for length in (5,15,30):pairs.append(dict(track=track,**paired(d,k,'selected',block=length)))
        t.to_csv(OUT/f'{track}_test.csv')
        months.to_csv(OUT/f'{track}_months.csv')
        d.to_csv(OUT/f'{track}_daily.csv')
        print(track,t.loc[['prior','selected','no_fallback']].to_string(float_format='%.10f'),flush=True)
    pd.DataFrame(rows).to_csv(OUT/'groups.csv',index=False)
    pd.DataFrame(pairs).to_csv(OUT/'paired.csv',index=False)

if __name__=='__main__':
    with threadpool_limits(limits=2):{'--freeze':freeze,'--test':replay}[sys.argv[1]]()
