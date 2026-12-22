"""Market mean or common error correction. No cross-section-wide offset changes ranks."""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from setup_data import N, mean


def market(info,fold):
    p,s,_=info
    dates=p.date.unique().strftime('%Y-%m-%d')
    q=np.flatnonzero((dates>=fold['test_start'])&(dates<=fold['test_end']))
    h=np.arange(14,q[0]-1)
    y=p.target_log_ret.to_numpy().reshape(-1,N)[h]
    valid=p.is_valid_target.to_numpy().reshape(-1,N)[h] & (abs(y)<.23)
    market=np.where(valid,y,0.).sum(1)/valid.sum(1).clip(1)
    keep=valid.sum(1)>N*.9
    h=h[keep]
    target=market[keep].clip(-.04,.04)
    scaler=StandardScaler().fit(s[h])
    z=scaler.transform(s).clip(-2.,2.)
    # Shrink predictions to zero because there is only one observation per date.
    reg=Ridge(alpha=12*len(h),fit_intercept=False).fit(z[h],target)
    level=reg.predict(z[q]).clip(-.0015,.0015)
    constant=np.full(len(q),target.mean()*.5)
    short=Ridge(alpha=5*len(h),fit_intercept=False).fit(z[h,:8],target)
    small=short.predict(z[q,:8]).clip(-.0015,.0015)
    return dict(zero=np.zeros(len(q)),ridge=level,constant=constant,
                cautious=.5*level+.25*small+.25*constant,short=small)


def scale(score,mode):
    if mode=='identity':
        return score
    if mode=='compressed':
        return np.sign(score)*(.8*abs(score)+.2*np.maximum(abs(score)-.002,0))
    if mode=='tails':
        return score+.15*np.sign(score)*np.maximum(abs(score)-.002,0)
    if mode=='linear':
        return score*1.15
    if mode=='quiet':
        return score*.80
    raise ValueError(mode)
