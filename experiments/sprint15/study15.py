"""Historical screening, hash lock and out-of-sample replay of locked decisions only."""
import json,sys,hashlib
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from regimes import HERE,ROOT,OUT,RULE,KEY,N,PRICE,mat,panel,get_base,engineer,train,threadpool_limits
from menu import components,specs
LOCK=OUT/'freeze.json'

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def hashes():
    files=[HERE/k for k in ['regimes.py','menu.py','study15.py','rules.json']]+[
        OUT/'gates.json',OUT.parent/'sprint11/dev_predictions.parquet',OUT.parent/'sprint14/compact_val.parquet',
        ROOT/'src/data.py',ROOT.parent/'splits/train/prices.csv',ROOT.parent/'splits/val/prices.csv']
    return {str(f.relative_to(ROOT.parent)):digest(f) for f in files}

def evaluate(p,q,iterator):
    y=mat(p.target_log_ret)[q]
    valid=mat(p.is_valid_target)[q].astype(bool)
    keep=valid.sum(1)>2
    valid,y=valid[keep],y[keep]
    dates=pd.DatetimeIndex(p.date.iloc[q[keep]*N])
    counts=valid.sum(1)
    def ranks(a):
        r=rankdata(np.where(valid,a,np.nan),axis=-1,nan_policy='omit')
        r=np.nan_to_num(r-(counts[:,None]+1)/2)
        return r/np.sqrt((r*r).sum(-1,keepdims=True)).clip(1.e-12)
    truth=ranks(y)
    names=[]; ic=[]; mse=[]; block=[]
    def score(xs):
        full=np.stack(xs)
        assert np.isfinite(full).all()
        a=full[:,keep]
        ic.append(np.sum(ranks(a)*truth,axis=-1))
        mse.append(np.sum(np.where(valid,(a-y)**2,0.),axis=-1)/counts)
    for name,val in iterator:
        names.append(name);block.append(val)
        if len(block)==20:score(block);block=[]
    if block:score(block)
    assert len(names)==len(set(names))
    daily=pd.DataFrame(np.vstack(ic).T,index=dates,columns=names)
    errors=pd.DataFrame(np.vstack(mse).T,index=dates,columns=names)
    return daily,errors,counts

def metrics(ic,err,n):
    m=ic.groupby(ic.index.strftime('%Y-%m')).mean()
    tab=pd.DataFrame(dict(ic=ic.mean(),mse=np.average(err,axis=0,weights=n),sd_month=m.std(),
                          worst=m.min(),above=(m>RULE['goal']).sum()))
    tab.index.name='model'
    return tab,m

def select(track,ic,err,n):
    tab,m=metrics(ic,err,n)
    tab['wins']=m.gt(m.ref,axis=0).sum()
    tab['gain']=(tab.at['ref','mse']-tab.mse)*1.e6
    tab['score']=tab.ic-.15*tab.sd_month+.003*tab.gain
    ok=(tab.wins>=RULE['min_wins'][track])&(tab.gain>=0)
    for y in RULE['periods'][track]:
        tab[str(y)]=ic.loc[ic.index.year==y].mean()
        ok &= tab[str(y)]>tab.at['ref',str(y)]
    ok.loc['ref']=True
    tab['eligible']=ok
    key=tab.loc[ok,'score'].idxmax()
    return key,tab,m

def forecasts(base,parts,wanted=None):
    yield 'ref',base
    for k,x,w in specs(parts,wanted):yield k,base+x*w

def screening(freeze):
    if freeze and LOCK.exists():raise FileExistsError('Existing selection is locked. Use replay.py.')
    p=panel()
    S,H=engineer(p[PRICE])
    model=train(p,S,H)
    record={'choices':{},'controls':{},'count':{}}
    if freeze:(OUT/'gates.json').write_text(json.dumps(model,indent=1))
    for track in RULE['anchors']:
        q,base=get_base(p,track,False)
        parts=components(S,H,model,q,base)
        daily,err,n=evaluate(p,q,forecasts(base,parts))
        key,t,m=select(track,daily,err,n)
        print(track,len(t),int(t.eligible.sum()),key,len(daily),n.sum(),flush=True)
        print(t.loc[t.eligible].nlargest(12,'score').to_string(float_format='%.8f'),flush=True)
        print('ref',t.loc['ref'].to_dict(),flush=True)
        print('best IC without constraints',t.ic.idxmax(),t.ic.max(),flush=True)
        tag='history' if freeze else 'dev'
        t.to_csv(OUT/f'{track}_{tag}.csv')
        m.to_csv(OUT/f'{track}_{tag}_months.csv')
        record['choices'][track]=key
        record['count'][track]=len(t)
        record['controls'][track]=['prior_vwap_500','plain_mix__250']
        if key!='ref':
            # Sensitivity checks at neighboring sizes, not additional choices.
            family=key.split('__')[0]
            record['controls'][track]+=[family+'__'+str(k) for k in (125,250,400,550) if family+'__'+str(k)!=key and family+'__'+str(k) in t.index]
        if freeze:
            pd.concat([daily.add_prefix('ic_'),err.add_prefix('mse_'),pd.Series(n,index=daily.index,name='n')],axis=1).to_parquet(OUT/f'{track}_daily_history.parquet')
    if freeze:
        record['hash']=hashes()
        LOCK.write_text(json.dumps(record,indent=2))

def locked():
    record=json.loads(LOCK.read_text())
    assert record['hash']==hashes()
    return record

if __name__=='__main__':
    with threadpool_limits(limits=2):screening('--freeze' in sys.argv)
