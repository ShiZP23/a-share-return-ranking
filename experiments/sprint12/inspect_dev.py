from setup_data import *
x=read()
x=x[x.RM.notna()].copy()
a=prev.blocks(x)
for k in a:
    x['b_'+k]=a[k]
x['gate']=x.M-x.E3
x['risk_delta']=x.R-x.E3
x['unvol']=x.base/x.risk
x['firm']=a.base-a['style']-a.peer
x['rm_scaled']=x.RM/x.risk
cols='RM M E3 R gate risk_delta unvol base firm b_style b_peer rm_scaled gap_lin gap_tree neutral neutral_lin neutral_day ov intr ridge tf s_price s_volatility s_amount s_beta s_trend'.split()
x=x[x.valid]
d=old.day_ic(x,cols)
p=old.day_ic(x,cols[1:],'RM'); p['RM']=1.
by=d.groupby(d.index.strftime('%Y-%m')).mean()
print(pd.DataFrame(dict(ic=d.mean(),sd_month=by.std(),corr=p.mean(),partial=d.mean()-p.mean()*d.RM.mean(),co=by.corr().RM)).round(4))
print(by[['RM','M','firm','b_style','gate','s_price','s_volatility','s_trend']].round(3))
