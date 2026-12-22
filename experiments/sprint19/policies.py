"""Adaptive sleeves and full fallback to the existing one-way reversal model."""
from monitor import *
FACTOR=['rev','close','dry','low','range','liq','shock','trend','lag','gap','cost','quality','micro','price','active','depth']
DISTR=['prob','pay','middle','cdf','risk','tails','ord','cash','blend','skew','odds','upside']
def health(s):
    hist=s.clip(-np.array([.35,.35,.12,1.5])[None,:,None],np.array([.35,.35,.12,1.5])[None,:,None])
    def tstat(x):
        return (x.mean(-1)/(x.std(-1)+np.array([.06,.05,.016,.25])[None])*np.sqrt(x.shape[-1]))
    stat=tstat(hist)
    ic,net,gain,loss=[x[:,None] for x in stat.T]
    short=tstat(hist[:,:,-4:])[:,1:2]
    long=.35*ic+.35*net+.15*gain+.15*loss
    good=band(.5+long*.45)
    strict=(net>0)&(gain>0)&(loss>0)
    return dict(all=np.ones_like(net),confirm=(ic>0).astype(float),hard=strict.astype(float),
                soft=good,restart=band(.55+.6*short)*(long>-.15),
                fade=band(.45-.45*long),edge=band(.5+.4*net),cash=band(.5+.4*loss),
                trust=np.where(strict,1.,np.where((long>.12)&(short>-.25),.5,0.)),
                swing=np.tanh(.6*long),doubt=band(.5-.55*short),
                double=band(.5+.45*short)*band(.5+.5*long))
def gates(m):return {k:health(v) for k,v in m.items()}

def simple(a,f,m):
    w=gates(m)
    for k in FACTOR+DISTR:
        family='dist' if k in DISTR else 'factor'
        for mode,gate in w[k].items():
            yield f'{family}__{k}__{mode}',a+.0002*gate*f[k]

def tables(track,ic,err,n,state):
    _,t,m=select(track,ic,err,n)
    t['delta']=t.ic-t.at['prior','ic']
    t['mse_gain']=(t.at['prior','mse']-t.mse)*1.e6
    t['wins_old']=m.gt(m.prior,axis=0).sum()
    t['worst_delta']=m.sub(m.prior,axis=0).min()
    for j,months in enumerate(np.array_split(m.index,4)):
        rows=ic[ic.index.strftime('%Y-%m').isin(months)]
        t['d'+str(j)]=rows.mean()-rows.prior.mean()
    for j in range(4):
        rows=ic[state==j]
        t['s'+str(j)]=rows.mean()-rows.prior.mean()
    return t,m

def scan(iterator,tag):
    p=panel()
    f,m=read_dev()
    for track in TRACKS:
        q,b,a,g,h=context(p,track,False,f,m)
        keep=mat(p.is_valid_target)[q].sum(1)>0
        def it():
            yield 'ref',b
            yield 'prior',a
            yield from iterator(a,g,h)
        ic,err,n=evaluate(p,q,it())
        t,months=tables(track,ic,err,n,g['state'][keep,0])
        t.to_csv(OUT/f'{track}_{tag}.csv')
        months.to_csv(OUT/f'{track}_{tag}_months.csv')
        d=pd.concat([ic.add_prefix('ic_'),err.add_prefix('mse_')],axis=1)
        d['n']=n;d['state']=g['state'][keep,0]
        d.to_parquet(OUT/f'{track}_{tag}_daily.parquet')
        print(track,len(t),flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=2):scan(simple,'simple')
