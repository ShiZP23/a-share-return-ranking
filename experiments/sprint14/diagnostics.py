"""Export exploratory candidates, check the 15-session formula and quantify selection risk."""
import json
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
from articles import OUT, KEY, N, prices, rule

NAME='vwap_missing_500'
def apply_vwap(window,forecast):
    """One cross-section, sorted by day then ticker, 15 x 308 rows. No target inputs."""
    assert len(window)==15*N and window.date.nunique()==15 and len(forecast)==N
    assert np.all(window.clean_ticker.to_numpy().reshape(15,N)==window.clean_ticker.to_numpy()[-N:])
    r=np.log1p(window.close_return.fillna(0).to_numpy().clip(-.23,.24)).reshape(15,N)
    sigma=np.std(r,axis=0).clip(.007,.055)
    now=window.iloc[-N:]
    u=np.nan_to_num(np.log(now.close/now.vwap)).clip(-.2,.2)
    def z(x):return np.clip((x-x.mean())/(x.std()+1e-8),-4,4)
    s=z(np.tanh((np.median(u)-u)/sigma))
    exposure=(z(rankdata(forecast))*z(rankdata(s))).mean()
    return forecast+.0005*np.clip((.5-exposure)/.35,0,1)*s

def write():
    p=prices(True)
    count=185*N
    summary=[]
    matrices=[]
    def read(path):return pd.read_csv(OUT/path,index_col=0)
    core=read('daily_test.csv')
    control=read('placebo/daily_test.csv')
    for ref in ['F_mixed','RM']:
        table=read(f'transfer/{ref}_test_daily.csv')
        pred=pd.read_parquet(OUT/f'transfer/{ref}_test.parquet')
        assert pred[KEY].equals(p.iloc[-count:][KEY].reset_index(drop=True))
        for day in range(185):
            k=day*N
            start=len(p)-count+k
            val=apply_vwap(p.iloc[start-14*N:start+N],pred[ref].to_numpy()[k:k+N])
            np.testing.assert_allclose(val,pred[NAME].to_numpy()[k:k+N],atol=1e-12,rtol=0)
        pred[KEY+[NAME]].rename(columns={NAME:'prediction'}).to_parquet(OUT/f'exploratory_{ref}.parquet',index=False)
        for src,prefix in [(table,'ic_'),(core,'ic_'+ref+'__')]+([(control,'ic_')] if ref=='RM' else []):
            assert src.index.equals(core.index)
            cols=[c for c in src if c.startswith(prefix) and c!='ic_'+ref]
            matrices.append(src[cols].to_numpy()-src[['ic_'+ref]].to_numpy())
        for period in ('history','test'):
            m=read(f'transfer/{ref}_{period}_months.csv')
            for name,a,b in zip(m.index,m[ref],m[NAME]):
                summary.append([ref,period,name,a,b,b-a])
    result=pd.DataFrame(summary,columns=['reference','sample','month','original','vwap','delta'])
    result.to_csv(OUT/'reversal.csv',index=False)
    # Simple one-sided family test under centered null. Preserve cross-model dependence.
    all_diff=np.column_stack(matrices)
    assert all_diff.shape==(184,1308)
    delta=all_diff.mean(0)
    rng=np.random.default_rng(42)
    draws=rng.integers(170,size=(10000,13,1))
    ix=(draws+np.arange(15)).reshape(10000,-1)[:,:184]
    weights=np.stack([np.bincount(x,minlength=184) for x in ix])/184
    mx=np.full(len(ix),-np.inf)
    for i in range(0,len(delta),100):
        chunk=all_diff[:,i:i+100]
        sample=weights@chunk
        mx=np.maximum(mx,(sample-sample.mean(0)).max(1))
    checks={'contrasts':len(delta),'max_delta':float(delta.max()),'max_null_95':float(np.quantile(mx,.95))}
    for ref in ['F_mixed','RM']:
        src=read(f'transfer/{ref}_test_daily.csv')
        diff=src['ic_'+NAME]-src['ic_'+ref]
        no_month=[diff[src.fold!=k].mean() for k in src.fold.unique()]
        checks[ref]=dict(delta=float(diff.mean()),adjusted_p=float((1+(mx>=diff.mean()).sum())/10001),
                         drop_month_low=float(min(no_month)),drop_month_high=float(max(no_month)))
    (OUT/'selection_risk.json').write_text(json.dumps(checks,indent=2))
    print('Verified daily formula for 185 days on both baselines',checks,flush=True)
    return result

def plot(data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    from pathlib import Path
    font=Path('/System/Library/Fonts/Hiragino Sans GB.ttc')
    if not font.exists():return
    prop=FontProperties(fname=str(font))
    fig,axes=plt.subplots(2,1,figsize=(11,5.6),gridspec_kw={'height_ratios':[1,1.12]})
    fig.subplots_adjust(left=.078,right=.97,bottom=.115,top=.835,hspace=.52)
    fig.text(.04,.924,'成交均价反转修正的月度表现',fontproperties=prop,fontsize=18,color='#142e46')
    fig.text(.04,.867,'上图为测试期月均 Rank-IC，下图为滚动模型修正前后的差值。正值表示改善。',fontproperties=prop,fontsize=11,color='#456074')
    for ax in axes:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,labelsize=9,colors='#475f75',pad=5)
        ax.grid(axis='y',color='#dbe5eb',lw=.75)
        ax.set_axisbelow(True)
    rm=data[data.reference.eq('RM')]
    t=rm[rm['sample'].eq('test')]
    ax=axes[0]
    ax.plot(t.month,t.original,'o-',color='#73849a',label='原 RM')
    ax.plot(t.month,t.vwap,'o-',color='#047e75',lw=2.3,label='RM 加反转修正')
    ax.legend(prop=prop,frameon=False,ncol=2,loc='upper right')
    ax.set_yticks([0,.05,.1,.15,.2])
    ax=axes[1]
    ax.axvspan(15.5,24.6,color='#e8f4f2',zorder=-2)
    ax.bar(np.arange(25),rm.delta,color=np.where(rm.delta>0,'#047e75','#c76b43'),width=.72)
    ax.axhline(0,color='#637c8d',lw=.8)
    ax.set_xlim(-.7,24.6)
    ax.set_ylim(-.036,.051)
    ax.set_yticks([-.03,-.015,0,.015,.03])
    ax.set_xticks(np.arange(0,25,2),rm.month.iloc[::2],rotation=22,ha='right')
    ax.text(0,.041,'历史筛选期   5 / 16 个月改善',fontproperties=prop,fontsize=10,color='#526378')
    ax.text(16,.041,'测试期   6 / 9 个月改善',fontproperties=prop,fontsize=10,color='#047e75')
    fig.savefig(OUT/'reversal.png',dpi=145)
    plt.close(fig)
if __name__=='__main__':
    rule()
    with threadpool_limits(limits=2):plot(write())
