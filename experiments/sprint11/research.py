"""Diagnostic rank correlations on historical folds only."""
from signals import *
p=old.read_panel(False)
extra=pd.concat([pd.read_parquet(OUT/(f['name']+'.parquet')) for f in HIST],ignore_index=True)
x=p.merge(extra,on=KEYS,validate='1:1')
cols=['base','tf','ov','intr','event','gap_event','day_event','neutral']+list(extra.columns[2:15])
x=x[x.valid]
for k in ('y','day','gap'):
 d=old.day_ic(x,cols,k)
 print(k,d.groupby(d.index.year).mean().T.assign(full=d.mean()).round(4))
