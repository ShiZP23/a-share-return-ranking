"""Diagnostics limited to the 16 historical months. No official test data."""
from setup_data import *
x=panel()
x=x.loc[x.RM.notna()].copy()
a=x.RM
v=x.risk
def n(a):
    return zscore(a).ravel()
cols=['RM']
def add(key,col):
    x[key]=col
    cols.append(key)
for k in [1.,2.,3.]:
    add('vol'+str(k),a/v**k)
for k in ['peer_raw','peer_neutral','peer_diff','mixed','specific','news','shock','preturn',
          's_price','s_amount','s_volatility','s_beta','ov','neutral','neutral_lin','neutral_day','gap_lin','tf']:
    col=x[k]
    if k in ['shock','preturn','s_price','s_volatility','s_beta']:
        col=-col
    add('u'+k,a/v+.00015*n(col))
add('gate2',(a+x.M-x.E3)/v)
add('nogate',x.R/v)
add('nomix',x.M/v)
add('rm2',(a+x.R-x.E3)/v)
add('ratio',a/(.5+x.vol))
add('ratio2',a/(.1+x.vol))
add('level',a/np.maximum(v,1))
x=x[x.valid]
d=old.daily_scores(x,cols)
by=d[['ic_'+k for k in cols]].groupby(d.index.strftime('%Y-%m')).mean()
by.columns=cols
t=pd.DataFrame(dict(ic=d[['ic_'+k for k in cols]].mean().values,sd=by.std(),minimum=by.min(),bottom4=by.apply(lambda y:y.nsmallest(4).mean()),positive=(by.sub(by.RM,axis=0)>0).sum(),mse_gain=(np.average(d.mse_RM,weights=d.n)-np.average(d[['mse_'+k for k in cols]],axis=0,weights=d.n))*1e6,hold=by.iloc[-4:].mean()))
print(t.round(5).to_string())
