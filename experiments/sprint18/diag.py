from blend18 import *
def summary():
    p=panel()
    for track in ['rolling','fixed']:
        q,b,a,raw,g=historical(p,track)
        ok=mat(p.is_valid_target)[q]
        y=mat(p.target_log_ret)[q]
        hot=z(np.where(ok,y,0).clip(-.12,.12))
        truth=rank(np.where(ok,y,0))
        rec={}
        for k in ['sigma','noise','phase','stable','ret','rv','echo','headline','depth','strength']:
            factor=z(g[k])
            raw=cov(rank(a),factor)
            t=cov(truth,factor)
            cash=cov(hot,factor)
            rec[k]=[np.mean(r) for r in [raw,t,cash]]+[np.mean(u) for u in np.array_split(t,4)]+[np.mean(t[raw<-.2]),np.mean(t[raw>.2])]
        print(track,pd.DataFrame(rec,index=['pred','truth','cash','p1','p2','p3','p4','low','high']).T.round(4))
if __name__=='__main__':
    with threadpool_limits(limits=2):summary()
