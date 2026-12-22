"""Freeze candidates and choose a separate winner for fixed vs. rolling tests."""
import sys
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scores import (OUT, ROOT, HERE, KEYS, N, TRIALS, norm, daily_scores, summary,
                    paired, eligible, panel)
from experts import EXPERTS
from multitask import AUX
from engine import tensorize

LOCK=OUT/'freeze.json'
TREES=['tree_mean','tree_tail','tree_cdf','tree_rank','tree_win']
RANK_GOAL=.08194483038929815*2
MSE_GOAL=.000450373449673606*.5


def digest():
    files=[HERE/k for k in ['engine.py','experts.py','distribution.py','multitask.py','scores.py','evaluation.py','build.py']]
    files+=sorted(OUT.glob('*.pt'))+[OUT/(k+'.txt') for k in ['mean','var','central','rank','up','down','win']]
    return {f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


def lock():
    rule=json.loads(LOCK.read_text())
    if rule['hashes']!=digest():
        raise ValueError('Code or fitted weights differ from validation run')
    return rule


def assemble(x):
    # No use of validity, future trading flags or targets in any decision at inference.
    assert not set(['y','target_log_ret','is_valid_target','next_istrade']).intersection(x.columns)
    res=x[KEYS+['static','RM']].copy()
    static=['static']
    rolling=['RM']
    def put(k,values,mode='fixed'):
        res[k]=np.asarray(values).ravel()
        (static if mode=='fixed' else rolling).append(k)
    def av(keys):
        return norm(np.mean([norm(x[k]) for k in keys],axis=0))
    core=TRIALS+EXPERTS+AUX+TREES
    for k in core:
        put('net_'+k,.00065*norm(x[k])+.95*x.event)
    put('raw_mean',x.tree_mean)
    put('raw_tail',x.tree_tail)
    # Families chosen after development checks. Keep early checkpoints for overfit models.
    branches={
      'smooth':av(['soft4','soft_dual','ordinal_dual']),
      'match':av(['matched4','pair_dual','pair4']),
      'distribution':av(['gaussian4','tree_cdf','tree_win']),
      'masked':av(['masked4','joint8']),
      'news':av(['news4','news_dual','joint8']),
      'gap':av(['gap_dual6','gap_dual']),
      'neutral':norm(x.neutral_dual2),
      'multitask':av(['split','robust','within']),
      'overnight':av(['split_gap','robust_gap','within_gap','gap_dual']),
      'defensive':av(['neutral_dual2','within_style','robust_style']),
      'tail':norm(x.tree_tail),
      'tree':av(['tree_mean','tree_cdf','tree_tail','tree_rank']),
    }
    branches['focus']=norm(branches['gap']+branches['neutral']+branches['overnight'])
    branches['all']=norm(sum(branches.values()))
    for anchor,mode,prefix in [('static','fixed','F_'),('RM','rolling','R_')]:
        base=x[anchor].to_numpy()
        a=norm(np.clip(base,-.0018,.0018)).reshape(-1,N)
        for k,s in branches.items():
            # Direct residual corrections. The event prediction stays anchored in return units.
            put(prefix+k,base+.00016*s,mode)
        for k in ['overnight','defensive','focus','multitask','tree']:
            s=branches[k].reshape(-1,N)
            coef=(a*s).sum(1,keepdims=True)/(a*a).sum(1,keepdims=True).clip(1e-8)
            innovation=(s-coef*a).clip(-2.5,2.5).ravel()
            put(prefix+'extra_'+k,base+.00025*innovation,mode)
        # Alternative return calibration retains full-scale tails and trims quiet days.
        core_signal=np.clip(base,-.0016,.0016)
        put(prefix+'shrink',base-.25*core_signal,mode)
        put(prefix+'robust',base-.20*core_signal+.00012*branches['focus'],mode)
        put(prefix+'mixed',base-.30*core_signal+.00008*(branches['overnight']+branches['defensive']),mode)
    assert res.columns.is_unique and np.isfinite(res[static+rolling]).all().all()
    return res,{'fixed':static,'rolling':rolling}


def metrics(d,cols):
    result=summary(d,cols)
    monthly=d[['ic_'+k for k in cols]].groupby(d.fold).mean()
    monthly.columns=cols
    result['sd_month']=monthly.std()
    result['min_month']=monthly.min()
    result['ic_month']=monthly.mean()
    result['ic_ex_best']=[d.loc[d.fold!=monthly[k].idxmax(),'ic_'+k].mean() for k in cols]
    return result,monthly


def select(d,groups):
    tables=[]
    winners={}
    for track,cols in groups.items():
        b,months=metrics(d,cols)
        base=cols[0]
        b['track']=track
        # Rank quality, stability and log-return error. MSE differences in 1e-6 units.
        b['gain_e6']=(b.loc[base,'mse']-b.mse)*1e6
        b['score']=.6*b.ic+.25*b.ic_ex_best+.15*b.min_month-.08*b.sd_month+.003*b.gain_e6
        b['beats_months']=(months.sub(months[base],axis=0)>0).sum()
        # A new model must improve IC without sacrificing over 0.1% in validation MSE.
        b['eligible']=(b.ic>=b.loc[base,'ic']) & (b.mse<=b.loc[base,'mse']*1.001)
        leader=b.loc[b.eligible,'score'].idxmax()
        winners[track]={'baseline':base,'chosen':leader,'new_only':b.drop(base).score.idxmax()}
        tables.append(b)
    return pd.concat(tables),winners


def compute(split):
    if split=='test':
        lock()
    from multitask import predict
    p=panel(split=='test')
    raw=pd.read_parquet(OUT/f'features_{split}.parquet')
    dual=predict(tensorize(p),split)
    x=pd.concat([raw,dual],axis=1)
    x.to_parquet(OUT/f'complete_{split}.parquet',index=False)
    pred,groups=assemble(x)
    cols=sum(groups.values(),[])
    s=eligible(p,pred)
    d=daily_scores(s,cols)
    tab,months=metrics(d,cols)
    if split=='val':
        selection,choice=select(d,groups)
        config={'choice':choice,'hashes':digest(),'n_models':len(cols),
                'goal_ic':RANK_GOAL,'goal_mse':MSE_GOAL}
        if LOCK.exists():
            assert config==lock()
        else:
            LOCK.write_text(json.dumps(config,indent=2))
        selection.to_csv(OUT/'selection.csv')
        for key in groups:
            print(key,selection.loc[groups[key]].nlargest(5,'score').to_string(float_format='%.8f'))
        print('Chosen before test',choice)
    else:
        assert (len(pred),len(s),len(d))==(56980,56658,184)
        cfg=lock()
        assert cfg['n_models']==len(cols)
        np.testing.assert_allclose(tab.loc['RM',['ic','mse']].to_numpy(float),
                                   [RANK_GOAL/2,MSE_GOAL*2],atol=1e-13,rtol=0)
        pairs=[]
        for key,models in groups.items():
            base=models[0]
            tab.loc[models,'track']=key
            tab.loc[models,'selected']=False
            winner=cfg['choice'][key]['chosen']
            tab.loc[winner,'selected']=True
            print(key,cfg['choice'][key])
            print(tab.loc[models].nlargest(6,'ic').to_string(float_format='%.9f'))
            for candidate in models[1:]:
                pairs.append(paired(d,base,candidate))
        tab['pass_ic']=tab.ic>=RANK_GOAL
        tab['pass_mse']=tab.mse<=MSE_GOAL
        pd.DataFrame(pairs).to_csv(OUT/'paired.csv',index=False)
    pred.to_parquet(OUT/f'predictions_{split}.parquet',index=False)
    d.to_csv(OUT/f'daily_{split}.csv')
    months.to_csv(OUT/f'months_{split}.csv')
    tab.to_csv(OUT/f'{split}.csv')


if __name__=='__main__':
    compute('test' if '--test' in sys.argv else 'val')
