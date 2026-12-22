"""Post-hoc transfer of the price control. Use deterministic cross-sectional medians."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from articles import N,OUT,KEY,prices,rule
from signals import mat,z,px,threadpool_limits
from contest import daily_scores,summary,paired
from placebo import pick
SAVE=OUT/'transfer'
SAVE.mkdir(exist_ok=True)
def candidates(p,base):
    P=px(p)
    q=p.date.ge(base.date.min())
    assert p.loc[q,KEY].reset_index(drop=True).equals(base[KEY])
    val=mat(base.ref)
    scale=mat(P['risk'][q]).clip(.007,.055)
    def ranked(u):return mat(z(rankdata(u,axis=1)))
    def robust(u):return mat(z(np.tanh((np.median(u,axis=1,keepdims=True)-u)/scale)))
    a=robust(mat(P['day'][q]))
    b=robust(mat(P['vw'][q]))
    ds={'intraday':a,'vwap':b,'blend':mat(z(a+b))}
    output={}
    for key,signal in ds.items():
        exposure=(ranked(val)*ranked(signal)).mean(1,keepdims=True)
        low=np.clip((.5-exposure)/.35,0,1)
        high=np.clip((exposure-.05)/.35,0,1)
        raw=mat(P['day'] if key=='intraday' else P['vw'])
        if key=='blend':raw=raw+mat(P['day'])
        # At t use 14 pairs ending at t. Only raw day-specific returns enter the history.
        perf=(-ranked(raw)[:-1]*ranked(mat(P['r']))[1:]).mean(1)
        recent=pd.Series(np.r_[0,perf]).rolling(14,min_periods=1).mean().to_numpy()[mat(q)[:,0],None]
        regime=np.clip(.5+recent/.12,0,1)
        for gate,mult in [('level',1.),('missing',low),('confirm',high),('recent',regime),('both',low*regime)]:
            for s in [150,250,350,500]:
                output[f'{key}_{gate}_{s}']=(val+s*1e-6*mult*signal).ravel()
    return pd.concat([base,pd.DataFrame(output)],axis=1)
def run(final,ref):
    label='test' if final else 'history'
    tag=ref+'_'+label
    lock=SAVE/(ref+'.json')
    signature=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if final:
        entry=json.loads(lock.read_text())
        assert entry['hash']==signature
    p=prices(final)
    if final or ref!='RM':
        path=OUT/('compact_test.parquet' if final else 'compact_val.parquet')
    else: path=OUT.parent/'sprint11/dev_predictions.parquet'
    base=pd.read_parquet(path,columns=KEY+[ref]).rename(columns={ref:'ref'})
    result=candidates(p,base).rename(columns={'ref':ref})
    result.to_parquet(SAVE/f'{tag}.parquet',index=False)
    cols=list(result.columns[2:])
    x=result.merge(p.loc[p.is_valid_target,KEY+['target_log_ret']],on=KEY,validate='1:1').rename(columns={'target_log_ret':'y'})
    x['fold']=x.date.dt.strftime('%Y-%m')
    d=daily_scores(x,cols)
    t=summary(d,cols)
    m=d[['ic_'+k for k in cols]].groupby(d.fold).mean()
    m.columns=cols
    t['sd_month']=m.std()
    t['worst']=m.min()
    if not final:
        if ref=='RM': key,t=pick(t,m,d)
        else:
            t['wins']=m.gt(m[ref],axis=0).sum()
            t['gain']=(t.at[ref,'mse']-t.mse)*1e6
            t['score']=t.ic-.15*t.sd_month+.003*t.gain
            ok=(t.wins>=3)&(t.ic>t.at[ref,'ic'])&(t.gain>=0)
            ok.at[ref]=True
            t['eligible']=ok
            key=t.loc[ok,'score'].idxmax()
        entry={'hash':signature,'models':cols,'candidate':key}
        lock.write_text(json.dumps(entry,indent=2))
    assert entry['models']==cols
    key=entry['candidate']
    t.to_csv(SAVE/f'{tag}.csv')
    m.to_csv(SAVE/f'{tag}_months.csv')
    d.to_csv(SAVE/f'{tag}_daily.csv')
    print(tag,'selected',key,'IC>.085',int((t.ic>.085).sum()))
    checks=list(dict.fromkeys([ref,key,'intraday_level_250','vwap_level_250','blend_level_250',t.ic.idxmax(),t.mse.idxmin()]))
    print(t.loc[checks].to_string(float_format='%.9f'))
    pd.DataFrame([paired(d,ref,k) for k in checks if k!=ref]).to_csv(SAVE/f'{tag}_paired.csv',index=False)
    if final:
        # Repeat every query with only 15 sessions for selected examples.
        for i in [0,30,80,125,184]:
            h=len(p)-len(base)+N*i
            raw=p.iloc[h-14*N:h+N].reset_index(drop=True)
            piece=base.iloc[N*i:N*(i+1)].reset_index(drop=True)
            short=candidates(raw,piece)
            np.testing.assert_allclose(short.iloc[:,2:],result.iloc[N*i:N*(i+1),2:],atol=1e-11,rtol=0)
        # Independently reconstruct labels and daily correlations.
        cut=p.iloc[-len(base):]
        trade=mat(cut.istrade)==1
        c=mat(cut.close)
        mask=trade[:-1]&trade[1:]
        y=np.log(c[1:]/c[:-1])
        assert mask.sum()==56658
        vals=result[cols].to_numpy().reshape(len(c),N,-1)[:-1]
        rho=[np.corrcoef(rankdata(np.column_stack([f[v],r[v]]),axis=0).T)[-1,:-1] for f,r,v in zip(vals,y,mask)]
        np.testing.assert_allclose(t.ic,np.mean(rho,axis=0),atol=1e-12,rtol=0)
        np.testing.assert_allclose(t.mse,((vals[mask]-y[mask,None])**2).mean(0),atol=1e-14,rtol=0)
        print('verified',tag,flush=True)
if __name__=='__main__':
    rule()
    with threadpool_limits(limits=2):
        for ref in ['F_mixed','RM']: run('--test' in sys.argv,ref)
