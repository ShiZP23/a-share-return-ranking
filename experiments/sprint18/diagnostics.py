"""Attribute the difference in incremental IC to state frequencies and within-state changes."""
from run18 import OUT,TRACKS,locked,load,PRICE,mat,threadpool_limits,pd,np,N
from features18 import rank,cov,avg
from blend18 import dispersion

def shift():
    rec=locked()
    p,news=load(True)
    reports=[];panels=[];factors=[]
    test=pd.read_csv(OUT/'states.csv')
    test=test[test.model=='selected']
    for track in TRACKS:
        merged=pd.read_csv(OUT/f'{track}_merged.csv',index_col=0).loc['selected']
        dev=pd.read_parquet(OUT/f'{track}_history.parquet')
        train_count=dev.regime.value_counts().reindex(range(4)).to_numpy()
        hist=merged[['state'+str(k) for k in range(4)]].to_numpy(float)
        t=test[test.track==track].set_index('state').loc[list(range(4))]
        old=train_count/train_count.sum()
        new=t.days.to_numpy()/t.days.sum()
        observed=t.change.to_numpy()
        frequency=(new-old)*hist
        within=new*(observed-hist)
        for i in range(4):
            panels.append(dict(track=track,state=i,dev_n=train_count[i],test_n=t.days.iloc[i],dev=hist[i],
                               test=observed[i],composition=frequency[i],within=within[i]))
        assert np.isclose(old@hist,merged.change)
        assert np.isclose(old@hist+frequency.sum()+within.sum(),new@observed)
        reports.append(dict(track=track,dev=old@hist,changed_mix=new@hist,test=new@observed,
                            frequency=frequency.sum(),within=within.sum()))
    for start,end in [('2024-01','2024-05'),('2024-05','2024-09'),('2024-09','2025-01'),
                      ('2025-01','2025-05'),('2025-05','2025-08'),('2025-08','2025-11'),('2025-11','2026-02')]:
        months=p.date.iloc[::N].dt.strftime('%Y-%m')
        q=np.flatnonzero((months>=start)&(months<end))
        a=dispersion(p[PRICE],q)
        m=mat(p.is_valid_target)[q].astype(bool)
        y=mat(p.target_log_ret)[q]
        lot=np.log1p(mat(p.vol))
        f={'downside':-a['trough'],'idio':-a['idio'],'dry':-rank(lot-avg(lot))[q]}
        row=dict(start=start,days=int((m.sum(1)>0).sum()),news=np.mean(mat(news.all_cnt)[q]>0),
                 snapshots=int((mat(news['quote'])[q]>0).sum()))
        from scipy.stats import spearmanr
        for k,x in f.items():
            row[k]=np.mean([spearmanr(u[j],v[j]).statistic for u,v,j in zip(x,y,m) if j.sum()>2])
        factors.append(row)
    for k,rows in [('shift',reports),('decomposition',panels),('drift',factors)]:
        tab=pd.DataFrame(rows)
        tab.to_csv(OUT/(k+'.csv'),index=False)
        print(tab.round(6).to_string(index=False))

if __name__=='__main__':
    with threadpool_limits(limits=2):shift()
