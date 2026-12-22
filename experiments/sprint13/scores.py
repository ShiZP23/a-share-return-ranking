"""Read static and rolling comparators, generate full cross-sections before evaluation."""
from types import SimpleNamespace
from engine import *
from src.retrieval import calibrate_and_fuse_retrieval
sys.path.insert(0,str(HERE.parent/'sprint10'))
from study import daily_scores, summary, paired

OLD=ROOT/'outputs'/'revised'
EPOCHS=(4,8,12)

def get_anchors(p,split):
    f=pd.read_parquet(OLD/'s4_03/scores_full.parquet').iloc[:len(p)].reset_index(drop=True)
    assert f[KEYS].equals(p[KEYS])
    with np.load(OLD/'banks/static_42.npz') as a:
        fit=a['fit'][:len(p)]
        assert not fit[p.split.ne('train')].any()
        sig=SimpleNamespace(ev_cs_gated=a['event'][:len(p)],vol_rel=a['vol'][:len(p)])
    target=np.where(fit,p.target_log_ret.to_numpy(),0.)
    values=calibrate_and_fuse_retrieval(f.pred.to_numpy(),sig,p.date.to_numpy(),fit,target,
                  len(p)//N,N,use_peer=False,use_event=True,use_vol_risk=True)
    q=p.split.eq(split)
    keys=p.loc[q,KEYS].reset_index(drop=True)
    keys['static']=values[q]
    keys['vol']=sig.vol_rel[q]
    keys['event']=sig.ev_cs_gated[q]
    keys['transformer']=f.loc[q,'pred'].to_numpy()
    archived=pd.read_parquet(OLD/('validation.parquet' if split=='val' else 'predictions_full.parquet'))
    cmp=keys.merge(archived[KEYS+['static_event']],on=KEYS,validate='1:1')
    assert len(cmp)==len(archived)
    np.testing.assert_allclose(cmp['static'],cmp.static_event,atol=1e-13,rtol=0)
    past='dev' if split=='val' else 'test'
    rolling=pd.read_parquet(ROOT/'outputs/sprint11'/f'{past}_predictions.parquet')
    joined=keys.merge(rolling[KEYS+['RM','E3','R','M']],on=KEYS,validate='1:1')
    assert joined[KEYS].equals(keys[KEYS])
    return joined


def norm(v):
    x=np.asarray(v).reshape(-1,N)
    return ((x-x.mean(1,keepdims=True))/(x.std(1,keepdims=True)+1e-10)).clip(-5.,5.).ravel()


def neural(data,split,epochs=EPOCHS):
    result={}
    for kind in TRIALS:
        individual={e:[] for e in epochs}
        model=Patch(kind in ['news','joint'])
        for seed in SEEDS:
            for e in epochs:
                model.load_state_dict(torch.load(OUT/f'{kind}_{seed}_{e}.pt',map_location='cpu',weights_only=True))
                a=infer(model,data,data['days'][split],kind)
                individual[e].append(a.ravel())
        for e in epochs:
            result[kind+str(e)]=norm(np.mean(individual[e],0))
        result[kind]=norm(np.mean([result[kind+str(e)] for e in epochs],0))
    return pd.DataFrame(result)


def eligible(p,q):
    sub=p.loc[p.is_valid_target,KEYS+['target_log_ret']].rename(columns={'target_log_ret':'y'})
    scored=q.merge(sub,on=KEYS,validate='1:1')
    scored['fold']=scored.date.dt.strftime('%Y-%m')
    return scored


def dev():
    p=panel()
    data=tensorize(p)
    scores=neural(data,'val')
    anchors=get_anchors(p,'val')
    raw=pd.concat([anchors[KEYS],.0007*scores],axis=1)
    applied=raw.copy()
    cols=list(scores)
    for k in cols:
        applied[k]=.0006*raw[k]/.0007+.95*anchors.event
    for obj,name in [(raw,'raw'),(applied,'retrieval')]:
        d=daily_scores(eligible(p,obj),cols)
        stats=summary(d,cols)
        stats.to_csv(OUT/f'val_{name}.csv')
        print(name,stats.loc[TRIALS].to_string(float_format='%.8f'))
    scores.to_parquet(OUT/'neural_val.parquet',index=False)


if __name__=='__main__':
    dev()
