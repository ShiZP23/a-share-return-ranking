"""Independent raw-price replay of the four chosen rules, selection and score checks."""
import json
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from study15 import ROOT,OUT,RULE,KEY,N,locked,select,threadpool_limits,digest
from oneway import LOCK
from replay import paired

def ranks(a):
    r=rankdata(a,axis=1)
    return (r-r.mean(1,keepdims=True))/(r.std(1,keepdims=True)+1.e-8)
def standard(a):
    return ((a-a.mean(1,keepdims=True))/(a.std(1,keepdims=True)+1.e-8)).clip(-4,4)

def raw_replay(frame,base,track):
    # Frozen formulas for this run only. The last 15 rows of each ticker are the entire input.
    def a(k):return frame[k].to_numpy().reshape(-1,N)
    r=np.log1p(a('close_return').clip(-.23,.24))
    v=np.log(a('close')/a('vwap')).clip(-.2,.2)
    d=np.log(a('close')/a('open')).clip(-.23,.23)
    sigma=np.std(r,axis=0).clip(.007,.055)
    def reverse(x):
        return standard(np.tanh((np.median(x[-1])-x[-1])/sigma)[None,:])
    intra=reverse(d)
    vw=reverse(v)
    mix=standard(intra+vw)
    def exposure(x):return (ranks(x)*ranks(base)).mean()
    jump=(np.mean(np.std(r-d,axis=1)/(np.std(d,axis=1)+.001))-.395)/.085
    cash=(np.mean(np.log1p(a('vol'))+np.log(a('close_nr').clip(.1)))-13.72)/.25
    disp=(np.std(r,axis=1).mean()-.018)/.006
    if track=='fixed':
        w=.00055*np.clip(jump+.3,0,1)*np.clip((.50-exposure(intra))/.35,0,1)
        w2=.00055*np.clip(jump,0,1)*np.clip((.55-exposure(intra))/.35,0,1)
        signal=signal2=intra
    else:
        target=.30+.32*np.tanh(.75*jump+.25*cash)
        w=.0004*np.clip((target-exposure(vw))/.25,-.75,1)
        signal=vw if w<0 else mix
        signal2=mix
        w2=.00055*np.clip((.25+.32*np.tanh((jump+disp)/2)-exposure(mix))/.25,0,1)
    return base+signal*w,base+signal2*w2,[jump,cash,disp,w,w2]

def history(tag,track,model):
    data=pd.read_parquet(OUT/f'{tag}_daily_history.parquet')
    ic=data.filter(regex='^ic_').rename(columns=lambda k:k[3:])
    err=data.filter(regex='^mse_').rename(columns=lambda k:k[4:])
    n=data.n.to_numpy()
    choice,t,m=select(track,ic,err,n)
    assert choice==model
    np.testing.assert_allclose(t.ic,pd.read_csv(OUT/f'{tag}_history.csv',index_col=0).loc[t.index,'ic'],atol=1e-12,rtol=0)
    # Leave-one-month-out sensitivity, reducing minimum wins to a majority of remaining months.
    month=ic.index.strftime('%Y-%m')
    rows=[]
    for left in m.index:
        mask=month!=left
        tab=ic[mask]
        error=np.average(err[mask],axis=0,weights=n[mask])
        monthly=m.drop(left)
        score=tab.mean()-.15*monthly.std()+.003*(error[0]-error)*1.e6
        eligible=(monthly.gt(monthly.ref,axis=0).sum()>len(monthly)/2)&(error<=error[0])
        for year in RULE['periods'][track]:
            mean=tab[tab.index.year==year].mean()
            eligible&=mean>mean['ref']
        eligible['ref']=True
        winner=score[eligible].idxmax()
        rows.append(dict(track=tag,excluded=left,choice=winner,same=winner==choice,
                         held_gain=m.loc[left,winner]-m.loc[left,'ref']))
    print(tag,'selection checked',len(t),'same without one month',sum(r['same'] for r in rows),'/',len(rows))
    return rows

def verify():
    rec=locked()
    supp=json.loads(LOCK.read_text())
    assert supp['hash']==digest(LOCK.parents[2]/'experiments/sprint15/oneway.py')
    assert rec['choices']==dict(fixed='allow_jump_intra__550',rolling='cross_cash25_mix__400')
    assert supp['choices']==dict(fixed='jump_active_intra_0.55_550',rolling='open_target_mix_0.25_550')
    def read(k):
        frame=pd.read_csv(ROOT.parent/f'splits/{k}/prices.csv',dtype={'clean_ticker':str}).sort_values(KEY)
        frame.date=pd.to_datetime(frame.date).dt.as_unit('ns').dt.tz_localize('Asia/Shanghai')
        return frame.reset_index(drop=True)
    test=read('test')
    panel=pd.concat([read('val').tail(14*N),test],ignore_index=True)
    c=test.close.to_numpy().reshape(-1,N)
    traded=test.istrade.to_numpy().reshape(-1,N)==1
    ok=traded[1:]&traded[:-1]
    y=np.log(c[1:]/c[:-1])
    assert ok.sum()==56658
    pairs=[];loo=[];diagnostics=[]
    for track in RULE['anchors']:
        loo+=history(track,track,rec['choices'][track])
        loo+=history('oneway_'+track,track,supp['choices'][track])
        data=pd.read_parquet(OUT/f'{track}_test.parquet')
        assert data[KEY].equals(test[KEY])
        for label,tag in [('selected',track),('oneway','oneway_'+track)]:
            df=pd.read_parquet(OUT/f'{tag}_prediction.parquet')
            assert df[KEY].equals(test[KEY])
            if label=='selected':np.testing.assert_array_equal(data.selected,df.prediction)
            else:data['oneway']=df.prediction
        prior=pd.read_parquet(OUT.parent/f"sprint14/exploratory_{RULE['anchors'][track]}.parquet")
        assert prior[KEY].equals(test[KEY])
        np.testing.assert_allclose(prior.prediction,data.prior_vwap_500,rtol=0,atol=1.e-12)
        states=[]
        for i in range(185):
            f=panel.iloc[i*N:(i+15)*N].drop(columns=['istrade'])
            q=data.iloc[i*N:(i+1)*N]
            assert f.date.max()==q.date.iloc[0]
            u,v,states_i=raw_replay(f,q.ref.to_numpy()[None,:],track)
            np.testing.assert_allclose(u.ravel(),q.selected,atol=1.e-12,rtol=0)
            np.testing.assert_allclose(v.ravel(),q.oneway,atol=1.e-12,rtol=0)
            states.append(states_i)
        cols=list(data.columns[2:])
        a=data[cols].to_numpy().reshape(-1,N,len(cols))[:-1]
        rho=[];err=[]
        for predictions,truth,valid in zip(a,y,ok):
            joined=np.column_stack([predictions[valid],truth[valid]])
            rho.append(np.corrcoef(rankdata(joined,axis=0).T)[-1,:-1])
            err.append(((joined[:,:-1]-joined[:,[-1]])**2).mean(axis=0))
        ic=pd.DataFrame(rho,columns=cols)
        errors=pd.DataFrame(err,columns=cols)
        old=pd.read_csv(OUT/f'{track}_test.csv',index_col=0)
        old.loc['oneway']=pd.read_csv(OUT/f'oneway_{track}_test.csv',index_col=0).loc['selected']
        np.testing.assert_allclose(ic.mean(),old.loc[cols,'ic'],rtol=0,atol=1e-12)
        np.testing.assert_allclose(np.average(errors,weights=ok.sum(1),axis=0),old.loc[cols,'mse'],rtol=0,atol=1e-14)
        d=pd.concat([ic.add_prefix('ic_'),errors.add_prefix('mse_')],axis=1)
        d['n']=ok.sum(1)
        dates=test.date.iloc[::N].dt.strftime('%Y-%m-%d').to_numpy()
        d['date']=dates[:-1]
        daily=pd.DataFrame(states,columns=['jump','cash','dispersion','weight','weight_oneway'])
        daily['date']=dates
        daily.to_csv(OUT/f'{track}_states.csv',index=False)
        for col,w in [('selected','weight'),('oneway','weight_oneway')]:
            pairs.append(dict(track=track,**paired(d,'ref',col)))
            gain=ic[col]-ic.ref
            action=np.sign(daily[w].to_numpy()[:-1])
            for val in np.unique(action):
                sel=action==val
                diagnostics.append(dict(track=track,model=col,sign=val,days=int(sel.sum()),ic=ic.loc[sel,col].mean(),
                                        delta=gain[sel].mean(),contribution=gain[sel].sum()/len(gain)))
        print(track,'185 direct 15-day replays, 184 day ICs and 56658 errors verified')
    pd.DataFrame(loo).to_csv(OUT/'leave_month_out.csv',index=False)
    pd.DataFrame(pairs).to_csv(OUT/'comparisons.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(OUT/'actions.csv',index=False)
    print(pd.DataFrame(diagnostics).round(6).to_string(index=False))
if __name__=='__main__':
    with threadpool_limits(limits=2):verify()
