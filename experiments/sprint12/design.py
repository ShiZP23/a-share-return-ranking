"""Development-only checks. Compare scale adjustment against alternatives on old validation months."""
from setup_data import *
from regime import change,make
def tail(a,v,degree):
    return a/(1+(v**degree-1)*np.exp(-(a/.002)**2))
def reorder(a,score):
    y=np.empty_like(a)
    np.put_along_axis(y, np.argsort(score,axis=1),np.sort(a,axis=1),axis=1)
    return y
x=panel(False)
x=x.loc[x.RM.notna()].copy()
info=make(False)
adj=[change(info,f) for f in DEV]
dyn={k:np.vstack([a[k] for a in adj]) for k in adj[0]}
def m(k):
    return x[k].to_numpy().reshape(-1,N)
a=m('RM')
v=m('risk')
vol=m('s_volatility')
gate=m('M')-m('E3')
style=m('R')-m('E3')
proposals={'RM':a}
for k in [1,2,3]:
    proposals['power'+str(k)]=tail(a,v,k)
    proposals['remap'+str(k)]=reorder(a,a/v**k)
for name,score in dict(gate=gate,style=style,simple=-style,vol=-vol*.0001,pre=-m('preturn')*.0001,
                       short=m('ov')*.00012,green=m('mixed')*.0001,peer=m('peer_diff')*.0001,
                       spec=m('neutral_lin')*.0001,nd=m('neutral_day')*.0001,
                       **{k:b*.0005 for k,b in dyn.items()}).items():
    proposals[name]=tail(a+score,v,2)
    proposals[name+'_half']=tail(a+.5*score,v,2)
    proposals[name+'_neg']=tail(a-score,v,2)
q=pd.DataFrame({k:b.ravel() for k,b in proposals.items()},index=x.index)
q=pd.concat([x[['date','y','fold']],q],axis=1)[x.valid]
cols=list(proposals)
d=old.daily_scores(q,cols)
by=d[['ic_'+k for k in cols]].groupby(d.index.strftime('%Y-%m')).mean()
by.columns=cols
t=pd.DataFrame(dict(ic=d[['ic_'+k for k in cols]].mean().values,sd=by.std(),minimum=by.min(),bottom4=by.apply(lambda y:y.nsmallest(4).mean()),positive=(by.sub(by.RM,axis=0)>0).sum(),mse_gain=(np.average(d.mse_RM,weights=d.n)-np.average(d[['mse_'+k for k in cols]],axis=0,weights=d.n))*1e6,hold=by.iloc[-4:].mean()))
print(t.round(5).to_string())
