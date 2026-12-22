"""All forecast functions consume current scores and price-only features. No date rule."""
import numpy as np
from regimes import band,z,rank,cov,predict_gate

def components(S,H,model,q,base):
    signals={k:x[q] for k,x in S.items()}
    forecasts=predict_gate(model,H,q)
    h={k:x[q] for k,x in H.items()}
    exposure={k:cov(rank(base),rank(x)) for k,x in signals.items()}
    # Values of log-volume and log-turnover use the original course units.
    turnover=(h['cash15']-13.72)/.25
    lots=(h['volume15']-10.78)/.24
    gap=(h['gapshare15']-.395)/.085
    reaction=(h['dayIC14']+h['vwIC14']-.045)/.108
    short=(h['dayIC5']+h['vwIC5']-.045)/.19
    stress=(h['wide5']-.025)/.04+(h['range5']-.033)/.016
    dispersion=(h['spread15']-.018)/.006
    agree=(h['cohesion5']-.6)/.18
    participation=.5*(turnover+lots)
    flow=.55*turnover+.45*gap
    adaptive=.5*flow+.5*reaction
    health=.55*participation+.3*gap+.15*reaction-.2*stress
    tone=.4*reaction+.2*short+.4*gap
    gates=dict(cash=turnover,lots=lots,jump=gap,feedback=reaction,fast=short,
               pressure=flow,activity=participation,adapt=adaptive,health=health,
               volatility=dispersion,stress=-stress,persistence=tone,divergence=-agree)
    capital=(h['total']-2.5)/.85
    depth=(h['impact']-72)/19
    cashgap=.6*capital+.4*gap
    broad=(h['block']-1.48)/.33
    liquidity=(h['density']-55)/16
    efficient=.5*(depth+capital)-.15*stress
    gates.update(capital=capital,depth=depth,cashgap=cashgap,broad=broad,liquidity=liquidity,
                 efficient=efficient,depthgap=.55*depth+.45*gap,
                 response=.55*capital+.3*reaction+.15*short,
                 balanced=.35*capital+.25*gap+.25*depth+.15*reaction)
    # Distinct measures of how broad overnight price discovery is.
    extra=dict(robustgap=(h['fastgap']-.25)/.07,opening=(.148-h['flat'])/.035,
               concentration=(.7-h['share'])/.12,surprise=(h['gapshare5']-h['gapshare15'])/.08,
               rush=(h['gapshare5']-.395)/.09)
    return signals,forecasts,exposure,gates,extra

def variants(parts):
    signals,fits,exposure,gates,extra=parts
    core=['vwap','intra','mix']
    for key,x in signals.items():
        e=exposure[key]
        missing=band((.5-e)/.35)
        for k,w in [('plain',np.ones_like(e)),('missing',missing)]:
            yield k+'_'+key,x,w
        # Fit factor premia from 2022-23 and subtract exposure already embedded in the anchor.
        for fit,est in fits.items():
            if key not in core and fit not in ['all1','all10']:continue
            yield 'learn_'+fit+'_'+key,x,np.tanh((est[key]-.085*e)/.065)
        for name,v in gates.items():
            if key not in core and name not in ['cash','jump','pressure','health','feedback']:continue
            w=np.tanh(v)
            yield 'switch_'+name+'_'+key,x,w
            if key in core:
                yield 'allow_'+name+'_'+key,x,band(v+.3)*missing
                yield 'shift_'+name+'_'+key,x,band(.55+.6*v)-band((e-.15)/.45)
                yield 'hybrid_'+name+'_'+key,x,np.tanh(.85*v+(fits['all10'][key]-.08*e)/.055)
    for k in core:
        e=exposure[k]
        x=signals[k]
        # Let current excess exposure turn the correction into a partial hedge.
        for level in (.2,.35,.5):
            yield 'target_'+str(level)+'_'+k,x,np.clip((level-e)/.35,-1,1)
        for gate in ['cash','pressure','health','feedback','jump','adapt']:
            v=gates[gate]
            yield 'elastic_'+gate+'_'+k,x,np.tanh((.3+.32*np.tanh(v)-e)/.35)
            yield 'asymmetric_'+gate+'_'+k,x,np.tanh(v)*np.where(v>0,band((.65-e)/.4),band((e+.05)/.4))
    # Multi-signal allocation based on risk, volume surprise and relative forecast strength.
    for fit,est in fits.items():
        for group,keys in [('core',core),('all',list(signals))]:
            raw=np.stack([np.tanh((est[k]-.08*exposure[k])/.055)*signals[k] for k in keys])
            x=raw.mean(0)
            yield 'pool_'+fit+'_'+group,x,np.ones_like(x[:,:1])
            yield 'rotate_'+fit+'_'+group,z(x),np.tanh(x.std(1,keepdims=True)/.35)

    for name in ['cash','capital','depth','pressure','cashgap','efficient','response','balanced','jump','depthgap']:
        state=gates[name]
        # Different directions and signals in thin and in active markets.
        riskoff=band(-state*1.25)
        demand=band(.45+state)
        for key in ['vwap','mix','intra']:
            add=signals[key]*band((.55-exposure[key])/.38)*demand
            for hedge in ['candle','vwap','mix']:
                remove=signals[hedge]*riskoff*band((exposure[hedge]+.15)/.5)
                yield 'dual_'+name+'_'+key+'_'+hedge,add-remove,np.ones_like(demand)
            target=.30+.32*np.tanh(state)
            diff=target-exposure[key]
            if name not in ['cash','pressure','jump','adapt','health','feedback']:
                yield 'adjust_'+name+'_'+key,signals[key],np.tanh(diff/.35)
            yield 'capacity_'+name+'_'+key,signals[key],np.clip(diff/.25,-.75,1)

    # Break a tie between current exposures with a second, independent state variable.
    # Try a capped reduction, a pause, or an acceleration as liquidity improves.
    e=exposure['vwap']
    jump=gates['jump']
    for k,state in {**extra,**{n:gates[n] for n in ['cash','capital','depth','feedback','health','pressure','lots','balanced']}}.items():
        for portion in (.25,.5):
            key=k+str(int(portion*100))
            context=jump*(1-portion)+state*portion
            target=.30+.32*np.tanh(context)
            coeff=np.clip((target-e)/.25,-.75,1)
            yield 'context_'+key,signals['vwap'],coeff
            yield 'offset_'+key,signals['vwap'],np.clip((target+.08-e)/.25,-.75,1)
            yield 'spread_'+key,signals['vwap'],np.clip((target-e)/.16,-.75,1)
            for alt in ['mix','intra','candle']:
                # On crowded days remove VWAP reversal, on other days add the alternative.
                blend=signals['vwap']*np.minimum(coeff,0)+signals[alt]*np.maximum(coeff,0)
                yield 'cross_'+key+'_'+alt,blend,np.ones_like(e)
        liquidity=band(state)
        for key in ['mix','intra','vwap']:
            low=np.clip((.30+.32*np.tanh(jump)-e)/.25,-.75,1)*signals['vwap']
            high=band((.5-exposure[key])/.35)*signals[key]
            yield 'floor_'+k+'_'+key,low*(1-liquidity)+high*liquidity,np.ones_like(e)
    for center in (.2,.3,.4):
        for slope in (.25,.42):
            for window in ['jump','pressure','cashgap','balanced']:
                target=center+slope*np.tanh(gates[window])
                for k in ['mix','vwap']:
                    coef=np.clip((target-exposure[k])/.25,-.75,1)
                    yield f'band_{window}_{k}_{center}_{slope}',signals[k],coef

def specs(parts,wanted=None):
    yield 'prior_vwap_500',parts[0]['vwap'],.0005*band((.5-parts[2]['vwap'])/.35)
    for name,x,w in variants(parts):
        for size in (125,250,400,550):
            key=f'{name}__{size}'
            if wanted is None or key in wanted:yield key,x,(size*1.e-6)*w
