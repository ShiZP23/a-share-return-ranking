"""Raw-price scoring, candidate diagnostics and point-in-time invariance checks."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
import json
from setup_data import OUT, KEYS, N, DEV, TEST, panel, prev, old, prices, threadpool_limits
import peers
import regime
import stable
import blend
import text_model


def audit():
    x=panel(True)
    info=regime.make(True)
    p=info[0]
    baseline=pd.read_parquet(prev.OUT/'test_predictions.parquet')
    all_preds=baseline[KEYS+['RM','fold']].copy()
    results=[]
    for path in [OUT,OUT/'stable',OUT/'text']:
        pred=pd.read_parquet(path/'test_predictions.parquet')
        assert pred[KEYS].equals(baseline[KEYS])
        np.testing.assert_array_equal(pred.RM,baseline.RM)
        summary=pd.read_csv(path/'test.csv',index_col='model')
        for k in summary.index:
            if k in all_preds.columns:
                np.testing.assert_array_equal(pred[k],all_preds[k])
            else:
                all_preds[k]=pred[k]
            results.append((k,summary.loc[k]))
    assert not all_preds.duplicated(KEYS).any()
    test=p[p.split.eq('test')].reset_index(drop=True)
    assert test[KEYS].equals(all_preds[KEYS])
    g=test.groupby('clean_ticker')
    y=np.log(g.close.shift(-1)/test.close)
    ok=test.istrade.eq(1)&g.istrade.shift(-1).eq(1)&np.isfinite(y)
    rows=all_preds.loc[ok].copy()
    rows['actual']=y[ok]
    names=list(dict(results))
    assert (len(rows),len(test),rows.date.nunique())==(56658,56980,184)
    ic=[]
    for _,day in rows.groupby('date'):
        r=rankdata(day[names+['actual']].to_numpy(),axis=0)
        ic.append(np.corrcoef(r.T)[:-1,-1])
    actual_ic=dict(zip(names,np.mean(ic,axis=0)))
    for k,stats in results:
        mse=np.mean((rows[k]-rows.actual)**2)
        np.testing.assert_allclose([actual_ic[k],mse], stats[['ic','mse']].to_numpy(float),atol=1e-12,rtol=0)
    print('PASS raw-price reconstruction:',len(names),'unique models; 184 days / 56658 pairs')
    rows['y']=rows.actual
    d=old.daily_scores(rows,names)
    overall,mm=blend.table(d,names)
    overall['ic_target']=overall.ic>=2*overall.loc['RM','ic']
    overall['mse_target']=overall.mse<=.5*overall.loc['RM','mse']
    overall.to_csv(OUT/'comparison.csv')
    mm.to_csv(OUT/'months.csv')
    pairs=pd.DataFrame([old.paired(d,'RM',m) for m in names if m!='RM'])
    pairs.to_csv(OUT/'paired.csv',index=False)
    all_preds.to_parquet(OUT/'all_predictions.parquet',index=False)
    err=rows.actual-rows.RM
    mean_error=err.groupby(rows.date).transform('mean')
    loss=np.mean(err**2)
    common=np.mean(mean_error**2)
    individual=np.mean((err-mean_error)**2)
    np.testing.assert_allclose(common+individual,loss,rtol=1e-13)
    report=dict(rm_ic=actual_ic['RM'],rm_mse=loss,goal_ic=2*actual_ic['RM'],goal_mse=loss*.5,
                common_error=common,remaining_if_perfect_daily_offset=individual,
                required_remaining_reduction=1-loss*.5/individual,
                zero_mse=np.mean(rows.actual**2),goal_r2_vs_zero=1-loss*.5/np.mean(rows.actual**2))
    print(report)
    (OUT/'gap.json').write_text(json.dumps(report,indent=2))
    rule=blend.check_lock()
    text_model.validate_rule()
    for f in TEST:
        sub=x[x.fold.eq(f['name'])]
        start=sub.date.min()
        cutoff=x.loc[x.date<start,'date'].max()
        copy=x.copy()
        copy.loc[copy.date>=cutoff,old.LABELS]=[False,.15,.1,.05]
        changed=p.copy()
        changed.loc[changed.date>=cutoff,['target_log_ret','is_valid_target']]=[.15,False]
        raw=blend.predict(copy,(changed,info[1],info[2]),[f])
        raw['selected']=blend.calibrate(raw,rule)
        stable_p,_=stable.predict(copy,[f])
        ref=all_preds.loc[all_preds.fold.eq(f['name'])].reset_index(drop=True)
        for df,cols in [(raw,blend.OPTIONS+['selected']),(stable_p,stable.METHODS)]:
            np.testing.assert_allclose(df[cols],ref[cols],atol=1e-13,rtol=0)
        print('PASS modified future labels and last excluded date',f['name'])
    features=peers.inputs(p)
    i=np.flatnonzero(p.date.unique()==test.date.min())[0]
    changed=p.copy()
    changed.loc[changed.date>=p.date.unique()[i-1],['target_log_ret','is_valid_target']]=[.15,False]
    altered=peers.train(changed,features,TEST[0])
    pd.testing.assert_frame_equal(altered,pd.read_parquet(OUT/(TEST[0]['name']+'.parquet')),check_exact=True)
    print('PASS retrained first peer fold with modified outcomes')
    for start in range(i,len(p)//N,12):
        ends=np.arange(start,min(start+12,len(p)//N))
        ids=(ends[:,None]+np.arange(-14,1)).ravel()
        window=p.iloc[(ids[:,None]*N+np.arange(N)).ravel()]
        short=peers.inputs(window)
        state=regime.states(window)
        for a,b in zip(features[:3]+info[1:],short[:3]+state):
            np.testing.assert_allclose(a[ends],b[14::15],atol=1e-9,rtol=0)
    print('PASS 15-day windows on every test date for new numeric features and states')


if __name__=='__main__':
    with threadpool_limits(limits=2,user_api='blas'):
        audit()
