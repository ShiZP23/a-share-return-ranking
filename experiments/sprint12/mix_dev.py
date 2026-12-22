from setup_data import *
from regime import make,change
def order(a,b):
    y=np.empty_like(a)
    np.put_along_axis(y,np.argsort(b,axis=1),np.sort(a,axis=1),axis=1)
    return y
x=panel()
x=x[x.RM.notna()]
info=make()
adj=[change(info,f) for f in DEV]
dyn={k:np.vstack([a[k] for a in adj]) for k in adj[0]}
def m(k):
    return x[k].to_numpy().reshape(-1,N)
a=m('RM')
v=m('risk')
gate=m('M')-m('E3')
mod=dyn['style_rest']*.0005
tim=dyn['style_timing']*.0005
low=dyn['low']*.00005
pre=-m('preturn')*.00005
tests={'RM':a}
for k,extra in [('vol',0),('gate',.6*gate),('reg',mod),('pair',mod+.6*gate),('full',mod+.6*gate+pre),('risk',mod+.6*gate+low),('guard',mod+.6*gate+.5*tim),('rev',mod+gate+pre+low),('def',mod+gate+pre+low+.5*tim),('market',mod+gate),('react',mod+gate+tim),('blend',mod+gate+pre+.00008*m('ov'))]:
    for degree in [2,3]:
        tests[k+str(degree)]=order(a,(a+extra)/v**degree)
q=pd.DataFrame({k:b.ravel() for k,b in tests.items()},index=x.index)
q=pd.concat([x[['date','y','fold']],q],axis=1)[x.valid]
cols=list(tests)
d=old.daily_scores(q,cols)
by=d[['ic_'+k for k in cols]].groupby(d.index.strftime('%Y-%m')).mean()
by.columns=cols
t=pd.DataFrame(dict(ic=d[['ic_'+k for k in cols]].mean().values,sd=by.std(),minimum=by.min(),bottom4=by.apply(lambda y:y.nsmallest(4).mean()),positive=(by.sub(by.RM,axis=0)>0).sum(),mse_gain=(np.average(d.mse_RM,weights=d.n)-np.average(d[['mse_'+k for k in cols]],axis=0,weights=d.n))*1e6,hold=by.iloc[-4:].mean()))
print(t.round(5).to_string())
