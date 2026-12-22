"""Selection sensitivity and concentration of the benefit of daily fallback."""
from run19 import *

def sensitivity(rec):
    data={k:pd.read_parquet(OUT/f'{k}_history_daily.parquet') for k in TRACKS}
    rows=[]
    for month in data['rolling'].index.strftime('%Y-%m').unique():
        book={}
        for track,d in data.items():
            dates=d.index.strftime('%Y-%m')
            sub=d[dates!=month]
            ic=sub.filter(regex='^ic_').rename(columns=lambda k:k[3:])
            err=sub.filter(regex='^mse_').rename(columns=lambda k:k[4:])
            t,monthly=tables(track,ic,err,sub.n.to_numpy(),sub.state.to_numpy())
            for i,block in enumerate(np.array_split(dates.unique(),4)):
                reduced=ic[ic.index.strftime('%Y-%m').isin(block)]
                t['d'+str(i)]=reduced.mean()-reduced.prior.mean()
            # Adapt only the strict-majority threshold for a 3- or 15-month history.
            t['eligible']=(t.gain>=0)&(t.wins>len(monthly)/2)
            for year in ic.index.year.unique():
                t['eligible']&=t[str(year)]>t.at['ref',str(year)]
            t['wins_old']=(t.wins_old>len(monthly)/2).astype(int)*RULE['min_wins'][track]
            book[track]=t
        k,s=choose(book)
        rows.append(dict(removed=month,key=k,same=k==rec['key'],eligible=int(s.keep.sum()),
                         retained=s.at[rec['key'],'keep']))
    tab=pd.DataFrame(rows)
    tab.to_csv(OUT/'sensitivity.csv',index=False)
    print('same',tab.same.sum(),'retained',tab.retained.sum(),'empty',tab.eligible.eq(0).sum())

def concentration():
    rows=[];profiles=[]
    for track in TRACKS:
        d=pd.read_csv(OUT/f'{track}_daily.csv')
        change=d.ic_selected-d.ic_no_fallback
        mse=(d.mse_no_fallback-d.mse_selected)*1e6
        off=d.gate==0
        months=d.date.str[:7]
        best=change.idxmax()
        by_month=change.groupby(months).mean()
        for month in months.unique():
            ix=months==month
            profiles.append(dict(track=track,month=month,n=int(ix.sum()),stops=int(off[ix].sum()),
                                 gain=change[ix].mean(),mse_gain=np.average(mse[ix],weights=d.n[ix]),
                                 selected=d.ic_selected[ix].mean(),prior=d.ic_prior[ix].mean()))
        rows.append(dict(track=track,stops=int(off.sum()),wins=int((change>0).sum()),months=int((by_month>0).sum()),
                 mse_days=int((mse>0).sum()),best=d.date.iloc[best][:10],share=change.max()/change.sum(),
                 excl_best=change.drop(best).mean(),excl_month=change[months!=by_month.idxmax()].mean(),
                 excl_best_mse=np.average(mse[months!=by_month.idxmax()],weights=d.n[months!=by_month.idxmax()])))
    pd.DataFrame(profiles).to_csv(OUT/'impact.csv',index=False)
    tab=pd.DataFrame(rows)
    tab.to_csv(OUT/'concentration.csv',index=False)
    print(tab.round(7).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(limits=2):
        sensitivity(locked())
        concentration()
