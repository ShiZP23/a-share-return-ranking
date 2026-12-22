from blend18 import *
def metrics(track,ic,err,n,regime):
    key,t,m=select(track,ic,err,n)
    delta=ic.subtract(ic.prior,axis=0)
    t['change']=delta.mean()
    t['wins_prior']=m.gt(m.prior,axis=0).sum()
    t['gain_prior']=(t.at['prior','mse']-t.mse)*1e6
    t['worst_gain']=m.min()-m.prior.min()
    t['sd_gain']=m.prior.std()-m.std()
    for i,block in enumerate(np.array_split(m.index,4)):
        keep=ic.index.strftime('%Y-%m').isin(block)
        t['period'+str(i)]=delta[keep].mean()
    for i in range(4):t['state'+str(i)]=delta[regime==i].mean()
    for k in ['period','state']:
        arr=t[[k+str(i) for i in range(4)]]
        t[k+'_wins']=(arr>0).sum(axis=1)
        t[k+'_min']=arr.min(axis=1)
    return t,m

def history():
    p=panel()
    for track in ['rolling','fixed']:
        q,b,a,raw,g=historical(p,track)
        ic,err,n=evaluate(p,q,candidates(b,a,raw,g))
        days=mat(p.is_valid_target)[q].sum(1)>0
        reg=g['regime'][days,0]
        t,m=metrics(track,ic,err,n,reg)
        d=pd.concat([ic.add_prefix('ic_'),err.add_prefix('mse_')],axis=1)
        d['n']=n
        d['regime']=reg
        d.to_parquet(OUT/f'{track}_history.parquet')
        m.to_csv(OUT/f'{track}_history_months.csv')
        t.to_csv(OUT/f'{track}_history.csv')
        print(track,len(t),t.eligible.sum(),np.bincount(reg),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=2):history()
