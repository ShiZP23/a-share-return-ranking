"""Rank experts and out-of-sample residuals."""
import pandas as pd
import numpy as np
from features18 import (OUT,HERE,N,KEY,PRICE,load,panel,get_base,prior,z,rank,sd,mu,cov,band,
                        evaluate,select,RULE,threadpool_limits,mat)

def historical(p,track):
    q,b=get_base(p,track,False)
    def read(k):
        with np.load(OUT/(k+'.npz')) as f:return {key:x[-len(q):] for key,x in f.items()}
    return q,b,prior(p,q,b,track),read('oof'),{**read('gates'),**dispersion(p[PRICE],q)}

def residual(a,b):
    h=z(b.clip(-.002,.002))
    return (a-h*cov(a,h)/cov(h,h).clip(.01)).clip(-3,3)

def outputs(raw):
    def columns(d):
        a,b,c,e=[z(x) for x in d.transpose(2,0,1)]
        return dict(rank=a,cash=b,gap=c,day=e,mix=z(a+.6*b+.25*c+.15*e))
    all_heads={}
    for mode in ['base','news','stock','both']:
        for key in ['full','stable','ensemble']:
            arr=raw[mode+'_'+key]
            vals=columns(arr)
            for k,v in vals.items():all_heads[f'{mode}_{key}_{k}']=v
            if mode!='base':
                vals=columns(arr-raw['base_'+key])
                for k,v in vals.items():all_heads[f'{mode}_{key}_extra_{k}']=v
        tree=(raw[mode+'_tree0']+raw[mode+'_tree1'])/2
        all_heads[mode+'_tree']=z(tree)
        if mode!='base':
            all_heads[mode+'_tree_extra']=z(tree-(raw['base_tree0']+raw['base_tree1'])/2)
    return all_heads

def quick():
    p=panel()
    for track in ['rolling','fixed']:
        q,b,a,raw,g=historical(p,track)
        sig=outputs(raw)
        for k,x in g.items():
            if x.shape[1]==N:sig[k]=z(x)
        def it():
            yield 'ref',a
            for k,x in sig.items():yield k,a+.00018*x
        ic,err,n=evaluate(p,q,it())
        diff=ic.subtract(ic.ref,axis=0)
        t=pd.DataFrame(dict(gain=diff.mean(),mse=np.average(err.to_numpy()[:,[0]]-err,axis=0,weights=n)*1e6))
        t['wins']=(diff.groupby(diff.index.strftime('%Y-%m')).mean()>0).sum()
        for j,ix in enumerate(np.array_split(diff.index.strftime('%Y-%m').unique(),4)):
            t['fold'+str(j)]=diff.loc[diff.index.strftime('%Y-%m').isin(ix)].mean()
        t.to_csv(OUT/(track+'_probe.csv'))
        print(track,t.nlargest(12,'gain').round(5).to_string())
if __name__=='__main__':
    with threadpool_limits(limits=2):quick()

def experts(a,raw,g):
    h=outputs(raw)
    sig=g['sigma']
    phase=g['phase']
    # Two components of unusual trading are price risk and volume innovation.
    # Avoid increasing exposure if the inherited prediction already has a strong tilt.
    adjusted=band((.64+cov(rank(a),sig))/.42)
    shift=band((.35+cov(rank(a),phase))/.30)
    safe=-(.65*sig+.35*phase)
    quiet=band(1-abs(a)/.002)
    prior=rank(a)
    tape=band(g['strength'])
    # Robust mean of views, with less emphasis on differences between close substitutes.
    text=.5*h['news_full_extra_rank']+.25*h['news_ensemble_extra_rank']+.25*h['news_tree_extra']
    innovation=.5*h['both_stable_extra_mix']+.5*h['stock_full_extra_cash']
    news_adjustment=z(g['headline']-.65*g['story']-.30*tape*g['ret'])
    trend=h['both_ensemble_day']
    slow=h['both_stable_rank']
    cross=.5*slow+.25*trend+.25*h['both_tree']
    calm=band((.024-g['spread'])/.012)
    heat=band((g['spread']-.012)/.014)
    aligned=band(.5+.35*prior*g['rv'])
    signals={
        'stock__risk':-sig,'stock__activity':-phase,'stock__balanced':safe,
        'stock__limit':-adjusted*sig,'stock__flow':-shift*phase,
        'stock__match':-.65*adjusted*sig-.35*shift*phase,
        'stock__turn':-phase*(.35+.65*heat),
        'stock__interaction':h['stock_full_extra_mix'],
        'stock__tree':h['stock_tree_extra'],
        'stock__conviction':g['stable']*g['rv'],
        'stock__vega':-sig*calm,'stock__high':-sig*heat,
        'stock__micro':-.5*g['noise']-.5*phase,
        'stock__pressure':-phase*band(.8-.25*sig),
        'stock__liquid':-phase*band(.55+.25*g['depth']),
        'stock__spread':g['stable']*prior,'stock__reliability':g['own']*g['rv'],
        'news__trees':h['news_tree_extra'],'news__linear':h['news_full_extra_rank'],
        'news__residual':text,'news__fade':-g['echo'],'news__story':g['headline'],
        'news__overreaction':-g['headline'],'news__mismatch':news_adjustment,
        'news__story_only':tape*text,'news__quiet':(1-tape)*g['rv'],
        'news__reaction':tape*g['rv'],'news__agreement':g['rv']*band(.5+.5*g['story']*g['ret']),
        'time__slow':slow,'time__day':trend,'time__ensemble':cross,'time__difference':innovation,
        'time__pooled':h['both_full_mix'],'time__residual':residual(cross,a),
        'time__median':np.median([slow,h['both_ensemble_rank'],h['both_tree']],axis=0),
        'time__cash':h['both_stable_cash'],'time__volatility':heat*cross,
        'time__calm':calm*cross,'time__conditional':calm*trend+heat*h['both_stable_gap'],
        'joint__switch':calm*cross-.6*heat*phase+.3*text,
        'joint__safe':.60*safe+.20*cross+.20*text,
        'joint__reversal':-.5*phase+.25*text+.25*innovation,
        'joint__spread':-.5*sig*calm-.5*phase*heat+.30*text+.2*cross,
        'joint__balanced':-.45*sig*adjusted-.3*phase*shift+.20*text+.2*cross,
        'joint__thin':(.3*text+.35*cross-.35*phase)*(1-aligned)}
    return signals

def candidates(b,a,raw,g):
    yield 'ref',b
    yield 'prior',a
    yield from switches(a,raw,g)
    yield from protect(a,raw,g)
    yield from asymmetric(a,raw,g)
    for key,sig in experts(a,raw,g).items():
        for gain in [90,180,300]:
            yield key+'__'+str(gain),a+gain*1e-6*sig
        for w in [.0007,.0015]:
            gate=1/(1+(a/w)**2)
            yield key+'__center'+str(round(w*1e6)),a+.00022*gate*sig

def dev():
    p=panel()
    for track in ['rolling','fixed']:
        q,b,a,raw,g=historical(p,track)
        ic,err,n=evaluate(p,q,candidates(b,a,raw,g))
        key,t,m=select(track,ic,err,n)
        for j,ix in enumerate(np.array_split(ic.index.strftime('%Y-%m').unique(),4)):
            days=ic.index.strftime('%Y-%m').isin(ix)
            t['fold'+str(j)]=ic[days].mean()-ic.prior[days].mean()
        t['mse_gain']=(t.loc['prior','mse']-t.mse)*1e6
        t['win_prior']=m.gt(m.prior,axis=0).sum()
        t.to_csv(OUT/(track+'_dev.csv'))
        cols=['ic','sd_month','mse_gain','fold0','fold1','fold2','fold3','win_prior']
        print(track,len(t),'selected',key)
        print(t.nlargest(8,'ic')[cols].round(5))
        print(t[t.mse_gain>=0].nlargest(7,'ic')[cols].round(5))

def switch_parts(a,raw,g):
    sig,phase,spread=g['sigma'],g['phase'],g['spread']
    h=outputs(raw)
    # At higher dispersion let attention and abnormal volume modulate the tilt.
    press=-phase*band((.35+cov(rank(a),phase))/.30)
    center=1/(1+(a/.0015)**2)
    low=-sig
    heat=band((spread-.012)/.012)
    mild=band((spread-.014)/.006)
    calm=1-heat
    lagged=(h['news_full_extra_rank']+h['news_tree_extra'])*.5
    confidence=band(1-.45*abs(h['news_tree_extra']-h['news_full_extra_rank']))
    chrono=.5*h['both_stable_rank']+.5*h['both_ensemble_day']
    align=band(.5+.35*low*chrono)
    focus=band(.5+.35*press*lagged)
    visible=band(g['strength'])
    controls=dict(
        split=(low,press*center),hard=(low*(1-mild),press*center*mild),
        liquid=(low,-phase*band(.55+.25*g['depth'])*center),
        news=(low,press*center*(.4+.6*focus)+.35*lagged*confidence),
        attention=(low,press*center*(.4+.6*visible)),
        quiet=(low,press*center*(1-visible)),
        calm=(low*center,press*center),
        time=(low*(.35+.65*align),press*center),
        vote=(.7*low+.3*chrono,press*center*(.4+.6*focus)),
        consensus=(low*(.5+.5*align),press*center*(.4+.6*focus)+.2*lagged*confidence),
        sparse=(low*(.4+.6*align),press*center*visible),
        price=(low*band(.6-.22*g['depth']),press*center),
        flow=(low*(.5+.5*band(.6-.24*phase)),press*center),
        story=(low*(1-.5*visible),press*center),
        selective=(low*(.5+.5*align),press*center*(.5+.5*focus)),
        rebound=(low*band(.55-.35*g['ret']),press*center),
        lead=(low*band(.55+.35*g['ret']),press*center))
    for name,(x,y) in controls.items():
        if name=='hard':yield name,x,y
        else:yield name,calm*x,heat*y

def switches(a,raw,g):
    for name,quiet,busy in switch_parts(a,raw,g):
        for x,y in [(180,180),(300,150),(300,300),(450,225),(450,450),(225,450)]:
            yield f'blend__{name}__{x}_{y}',a+1.e-6*(x*quiet+y*busy)

def robust_parts(a,raw,g,drop=''):
    sig,phase,spread=g['sigma'],g['phase'],g['spread']
    center=1/(1+(a/.0015)**2)
    heat=band((spread-.012)/.012)
    low=-sig
    shift=band((.35+cov(rank(a),phase))/.30)
    pressure=-phase*shift*center
    h=outputs(raw)
    story=.5*h['news_full_extra_rank']+.5*h['news_tree_extra']
    agree=band(1-.45*abs(h['news_tree_extra']-h['news_full_extra_rank']))
    chrono=.5*h['both_stable_rank']+.5*h['both_ensemble_day']
    if drop=='news':
        story=np.zeros_like(story)
        chrono=.5*h['stock_stable_rank']+.5*h['stock_ensemble_day']
    if drop=='time':
        chrono=np.zeros_like(chrono)
    if drop=='stock':
        low=np.zeros_like(low)
        pressure=np.zeros_like(pressure)
    align=band(.5+.35*low*chrono)
    focus=band(.5+.35*pressure*story)
    # Guard risk tilts when risk and the current return move together.
    reversal=band(.5-1.4*cov(sig,g['ret']))
    quiet=band(1.25-abs(g['market'])/.012)
    avoid=band((.67+cov(rank(a),sig))/.32)
    guards=dict(equal=np.ones_like(heat),quiet=quiet,defend=reversal,rally=1-reversal,
        moderate=avoid,shock=1-quiet,ceiling=band((.021-spread)/.008),
        decline=band(.5-g['market']/.014),advance=band(.5+g['market']/.014))
    for name,guard in guards.items():
        first=low*(1-heat)*guard
        second=pressure*heat
        yield name+'_risk',first,second
        yield name+'_agree',first*(.45+.55*align),second*(.45+.55*focus)+.3*heat*story*agree
        yield name+'_blend',first*(.65+.35*align)*center,second+.45*heat*story*agree
        yield name+'_trees',first*(.45+.55*align),second*.75+.35*heat*(0 if drop=='news' else h['news_tree_extra'])
        yield name+'_cross',first*(.45+.55*align),second*(.45+.55*focus)
        yield name+'_soft',first*(.45+.55*align),second*center+.35*heat*story*agree

def protect(a,raw,g,drop=''):
    for name,x,y in robust_parts(a,raw,g,drop):
        for left,right in [(200,250),(300,350),(450,350),(350,500)]:
            yield f'robust__{name}__{left}_{right}',a+1e-6*(left*x+right*y)

def dispersion(frame,q):
    from regimes import avg
    r=np.log1p(mat(frame.close_return.fillna(0)).clip(-.23,.24))
    m=mu(r)
    beta=(avg(r*m)-avg(r)*avg(m))/(avg(m*m)-avg(m)**2+.000065)
    variance=avg(r*r)-avg(r)**2
    idio=variance-beta*(avg(r*m)-avg(r)*avg(m))
    excess=r-m
    peak=rank(avg(np.maximum(excess,0)**2))
    trough=rank(avg(np.minimum(excess,0)**2))
    robust=rank(avg(abs(excess)))
    direction=rank(avg(excess))
    move=rank(avg(np.maximum(r,0)**2))
    return {k:v[q] for k,v in dict(peak=peak,trough=trough,absolute=robust,
            idio=rank(idio),bias=direction,up=move,beta=rank(beta)).items()}

def asymmetric(a,raw,g,drop=''):
    h=outputs(raw)
    # Combine upward and downward volatility, optionally controlling for broad-market beta.
    risk=g['sigma']
    views={'positive':g['peak'],'negative':g['trough'],'up':g['up'],'absolute':g['absolute'],
           'idio':g['idio'],'neutral':risk-.45*g['beta'],'momentum':risk-.4*g['bias'],
           'runup':risk+.4*g['bias'],'skew':g['peak']-.5*g['trough']}
    press=-g['phase']*band((.35+cov(rank(a),g['phase']))/.30)/(1+(a/.0015)**2)
    tree=h['news_tree_extra']
    chrono=.5*h['both_stable_rank']+.5*h['both_ensemble_day']
    if drop=='news':
        tree=np.zeros_like(tree)
        chrono=.5*h['stock_stable_rank']+.5*h['stock_ensemble_day']
    if drop=='time':chrono=np.zeros_like(chrono)
    if drop=='stock':press=np.zeros_like(press)
    heat=band((g['spread']-.012)/.012)
    for name,view in views.items():
        low=-.35*risk-.65*view
        if drop=='stock':low=np.zeros_like(low)
        agree=band(.5+.35*low*chrono)
        for mode,guard in [('equal',1.),('rally',band(.5+1.4*cov(risk,g['ret']))),
                           ('quiet',band((.67+cov(rank(a),risk))/.32))]:
            mild=low*(1-heat)*guard*(.45+.55*agree)
            wild=(.75*press+.35*tree)*heat
            for left,right in [(225,250),(350,350),(450,250),(325,450)]:
                yield f'asym__{name}_{mode}__{left}_{right}',a+1e-6*(left*mild+right*wild)
