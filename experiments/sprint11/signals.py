"""Historical prediction heads. Dates index rows, stocks index columns."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'sprint10'))
import study as old
from protocol import HIST, TEST, KEYS
from src.data import load_prices
import lightgbm as lgb

OUT = old.OUT.parent / 'sprint11'
OUT.mkdir(exist_ok=True)
N = old.N
WIDTH = 15


def std(x):
    return ((x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True)+1e-9)).clip(-4,4)


def ranks(x):
    return (rankdata(x, axis=1)-(N+1)/2)*(12**.5/N)


def mean(x, k):
    # Fixed summation order makes exact ties independent of the panel start.
    total=x.copy()
    for lag in range(1,k):
        total[lag:]+=x[:-lag]
    return total/np.minimum(k,np.arange(1,len(x)+1))[:,None]


def engineering(prices):
    def col(name):
        return prices[name].fillna(0.).to_numpy(float).reshape(-1,N)
    def ratio(a,b):
        return np.log(np.maximum(a,1e-6)/np.maximum(b,1e-6)).clip(-.23,.23)
    op,hi,lo,c,v = map(col, ['open','high','low','close','vwap'])
    r = np.log1p(col('close_return').clip(-.23,.26)).clip(-.23,.23)
    day = ratio(c,op)
    gap = (r-day).clip(-.23,.23)
    late = ratio(c,v)
    early = ratio(v,op)
    spread = ratio(hi,lo)
    cp = (c-lo)/(hi-lo+1e-8)-.5
    lot = np.log1p(col('vol'))
    price = np.log(col('close_nr').clip(.1))
    amount = lot+price
    flow = (lot-mean(lot,15)).clip(-3,3)
    vol = np.maximum(mean(r*r,15)-mean(r,15)**2,0)**.5
    scale = vol+.007
    market = r.mean(1,keepdims=True)
    beta = (mean(r*market,15)-mean(r,15)*mean(market,15))/(mean(market**2,15)-mean(market,15)**2+.00005)
    specific = r-beta*market
    styles = dict(beta=beta, volatility=vol, amount=mean(amount,15), price=price, trend=mean(r,15))
    factors = []
    for a in [r,day,gap,late,early,cp,spread,flow,specific]:
        for w in [1,3,7,15]:
            # Center every horizon on the signal date's 15-day estimates.
            # Never average previously estimated rolling betas or turnover surprises.
            if a is specific:
                b = mean(r,w)-beta*mean(market,w)
            elif a is flow:
                b = (mean(lot,w)-mean(lot,15)).clip(-3,3)
                if w==15:
                    b = np.sqrt(np.maximum(mean(lot**2,15)-mean(lot,15)**2,0))
            else:
                b = mean(a,w)
            factors.extend([ranks(b),std(b)])
            if a is not flow and a is not cp:
                factors.append(ranks(b/scale))
    for a in [*styles.values(), (op-lo)/(hi-lo+1e-8), ratio(hi,np.maximum(op,c)),
              ratio(np.minimum(op,c),lo), np.abs(r), lot, amount, r/scale, r*flow,
              np.abs(gap)-np.abs(day), day*gap, late*early,
              mean(np.abs(gap),15), mean(np.abs(late),15), mean(np.abs(day),15),
              mean(r*lot,5)-mean(r,5)*mean(lot,15), mean(r*lot,15)-mean(r,15)*mean(lot,15), day-mean(day,15), cp-mean(cp,15),
              mean(r,3)-mean(r,15), mean(gap,3)-mean(gap,15), mean(late,3)-mean(late,15)]:
        factors.extend([std(a),ranks(a)])
    for a in [gap,day,late,early,r,cp]:
        for b in [vol,flow,price,mean(amount,15),spread, np.abs(gap)]:
            factors.append(ranks(a)*ranks(b))
    # All state variables end at the current close. Lags use at most 15 sessions.
    def corr(a,b):
        return (std(a)*std(b)).mean(1)
    lag = np.vstack([np.zeros(N),r[:-1]])
    rev = -corr(r,lag)
    states = dict(market=market[:,0], dispersion=r.std(1), breadth=(r>0).mean(1),
                  overnight=gap.mean(1), intraday=day.mean(1), turnover=flow.mean(1),
                  shock=spread.mean(1)/(mean(spread,15).mean(1)+1e-6),
                  reversal=rev, persistence=corr(gap,day), pressure=corr(r,flow),
                  risk=corr(r,vol), trend=mean(market,5)[:,0],
                  rev5=mean(rev[:,None],5)[:,0], close_bias=cp.mean(1))
    return np.stack(factors,axis=2).astype('f'), styles, states, (r,day,gap,late,flow)


def exposures(styles, groups):
    peers = np.broadcast_to(np.eye(24)[groups],(*styles['beta'].shape,24))
    return np.concatenate([peers, np.stack([std(a) for a in styles.values()],axis=2)],axis=2)


def labels(p):
    g = p.groupby(['split','clean_ticker'], sort=False)
    next_open = g.open.shift(-1)
    gap = np.log(next_open/p.close)
    target = np.column_stack([p.target_log_ret, gap, p.target_log_ret-gap])
    return target.reshape(-1,N,3), p.is_valid_target.to_numpy().reshape(-1,N)


def fit_fold(prices, prepared, y, valid, fold):
    name = fold['name']
    dates = pd.DatetimeIndex(prices.date.unique())
    q = np.asarray((dates.strftime('%Y-%m-%d')>=fold['test_start']) &
                   (dates.strftime('%Y-%m-%d')<=fold['test_end']))
    cut = np.flatnonzero(q)[0]-1
    # No signal day immediately preceding this fold is allowed in the fit.
    assert dates[cut+1]==dates[q].min()
    fit = np.arange(WIDTH-1,cut)
    sel = np.r_[fit, np.flatnonzero(q)]
    t = len(fit)
    target = y[fit].copy()
    good = valid[fit] & np.isfinite(target).all(2) & (np.abs(target)<.23).all(2)
    target[~good]=0.
    x,style,states,raw = prepared
    frame = prices.loc[np.repeat(q,N), KEYS].reset_index(drop=True)
    saved = pd.read_parquet(old.OUT/'components'/f'{name}.parquet')
    assert saved[KEYS].equals(frame[KEYS])
    groups = saved.group.to_numpy()[:N]
    assert np.all(saved.group.to_numpy().reshape(-1,N)==groups)
    # Frozen group definitions from sprint10, estimated on the past only.
    style = {k:v[sel] for k,v in style.items()}
    risk = exposures(style,groups)
    pinv = np.linalg.pinv(risk, rcond=1e-7)
    def strip(a):
        return a-(risk[:len(a)]@(pinv[:len(a)]@a[...,None]))[...,0]
    peer_vars = []
    for a in raw[:4]:
        for w in (1,5,15):
            b = strip(mean(a,w)[sel])
            peer_vars.extend([ranks(b),std(b)])
    inputs = np.concatenate([x[sel], np.stack(peer_vars,axis=2).astype('f')],axis=2)
    assert np.isfinite(inputs).all()
    train, query = inputs[:t][good], inputs[t:].reshape(-1,inputs.shape[-1])
    total,gap,day = [target[:,:,i] for i in range(3)]
    targets = np.stack([ranks(total),ranks(gap),ranks(day),ranks(strip(total)),ranks(strip(day))],axis=2)
    outputs = Ridge(alpha=.16*len(train)).fit(train,targets[good]).predict(query)
    for j,key in enumerate(['close_lin','gap_lin','day_lin','neutral_lin','neutral_day']):
        a = outputs[:,j].reshape(-1,N).astype(float)
        if key.startswith('neutral'):
            a -= (risk[t:]@(pinv[t:]@a[...,None]))[...,0]
        frame[key] = std(a).ravel()
    # Shallow, heavily regularized trees to capture nonmonotone reversals.
    for j,key in [(0,'close_tree'),(2,'day_tree'),(1,'gap_tree')]:
        model = lgb.LGBMRegressor(n_estimators=85,learning_rate=.055,num_leaves=8,
                    min_child_samples=650,reg_lambda=400,subsample=.85,subsample_freq=1,
                    colsample_bytree=.70,random_state=1729,n_jobs=4,verbosity=-1,
                    max_bin=45,deterministic=True,force_col_wise=True)
        model.fit(train,targets[:,:,j][good])
        frame[key] = std(model.booster_.predict(query,num_threads=4).reshape(-1,N)).ravel()
    for key,a in style.items():
        frame['s_'+key]=std(a[t:]).ravel()
    for key,a in states.items():
        frame['m_'+key]=np.repeat(a[q],N)
    assert np.isfinite(frame.select_dtypes('number')).all().all()
    print(name, 'train end',dates[fit[-1]].date(), 'rows',good.sum(),'forecast',len(frame),flush=True)
    return frame


def build(final=False):
    if final:
        from model import frozen
        frozen()
    p = load_prices(['train','val','test'] if final else ['train','val']).sort_values(KEYS).reset_index(drop=True)
    assert p.groupby('date').size().eq(N).all()
    data = engineering(p)
    y,valid = labels(p)
    with threadpool_limits(limits=2, user_api='blas'):
        for f in TEST if final else HIST:
            frame = fit_fold(p,data,y,valid,f)
            frame.to_parquet(OUT/(f['name']+'.parquet'),index=False)


if __name__ == '__main__':
    build('--test' in sys.argv)
