"""Expanding OOF calibration, selection on historical periods, and frozen evaluation."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from protocol import OUT, OLD, HIST, TEST, KEYS
from features import z
from src.data import load_prices

STATES = 'breadth disp trend limits rev5 volume sent'.split()
MODELS = ['C0', 'E1', 'E2', 'E3', 'E4', 'E5', 'E6']
CONTROLS = ['gate_fixed']
LABELS = ['valid', 'y', 'gap', 'day']
FREEZE = OUT / 'freeze.json'
N = 308


def read_panel(final=False):
    folds = HIST + (TEST if final else [])
    parts = []
    for f in folds:
        name = f['name'] + '.parquet'
        x = pd.read_parquet(OUT / 'components' / name).sort_values(KEYS).reset_index(drop=True)
        tf = pd.read_parquet((OUT / 'tf' if f in HIST else OLD / 'tf_full') / name)
        assert x[KEYS].equals(tf.sort_values(KEYS).reset_index(drop=True)[KEYS])
        x = x.merge(tf, on=KEYS, validate='1:1')
        assert x.fold.eq(f['name']).all() and x.groupby('date').size().eq(N).all()
        np.testing.assert_allclose(x.gap_event + x.day_event, x.event, atol=1e-14)
        def norm(col):
            return z(x[col].to_numpy(float).reshape(-1, N)).ravel()
        x['tf'] = norm('pred')
        blend = z(((x.tf + norm('ridge')) / 2).to_numpy().reshape(-1, N))
        x['risk'] = .65 + .35*x.vol
        x['base'] = z(blend).ravel()*x.risk
        x['style'] = z(.75*blend + .25*x.neutral.to_numpy().reshape(-1, N)).ravel()*x.risk
        parts.append(x)
    scores = pd.concat(parts, ignore_index=True)
    p = load_prices(('train', 'val', 'test') if final else ('train', 'val'))
    op = p.groupby(['split', 'clean_ticker']).open.shift(-1)
    p['gap'] = np.log(op / p.close)
    p['y'] = p.target_log_ret
    p['day'] = p.y - p.gap
    p['valid'] = p.is_valid_target
    p = p[p.date >= scores.date.min()].sort_values(KEYS).reset_index(drop=True)
    assert scores[KEYS].equals(p[KEYS])
    return scores.merge(p[KEYS + LABELS], on=KEYS, validate='1:1')


def day_ic(x, cols, target='y'):
    r = x.groupby('date')[cols + [target]].rank()
    r -= r.groupby(x.date).transform('mean')
    ss = (r*r).groupby(x.date).sum()
    cross = r[cols].mul(r[target], axis=0).groupby(x.date).sum()
    return (cross / np.sqrt(ss[cols].mul(ss[target], axis=0))).fillna(0.)


def slopes(train, cols, target='y'):
    a = train[cols].to_numpy(float)
    scale = StandardScaler(with_mean=False).fit(a).scale_
    model = Ridge(alpha=.05*len(a), fit_intercept=False).fit(a/scale, train[target])
    return model.coef_/scale


def gate(train, query):
    # Learn from one observation per historical day, irrespective of cross-section size.
    ic = day_ic(train, ['ov', 'intr'])
    states = train.groupby('date')[STATES].first().loc[ic.index]
    sc = StandardScaler().fit(states)
    model = Ridge(alpha=len(ic)).fit(sc.transform(states).clip(-3, 3), ic.ov - ic.intr)
    pred = model.predict(sc.transform(query.groupby('date')[STATES].first()).clip(-3, 3))
    return np.repeat(.5 + .3*np.tanh(pred/.08), N)


def forecast(train, anchor, q):
    """The query has no label, next-day availability or evaluation mask."""
    assert set(LABELS).isdisjoint(q)
    assert max(train.date.max(), anchor.date.max()) < q.date.min()
    out = q[KEYS + ['fold', 'bucket']].copy()
    cols = ['base', 'event']
    init = slopes(anchor, cols)
    live = slopes(train, cols)
    out['C0'] = q[cols].to_numpy() @ init
    out['E1'] = q[cols].to_numpy() @ (init * [.75, .85])
    out['E2'] = q[cols].to_numpy() @ live
    info = dict(anchor=init.tolist(), expanding=live.tolist(), rows=len(train),
                through=str(train.date.max().date()), start=str(q.date.min().date()))
    for part, event in [('gap', 'gap_event'), ('day', 'day_event')]:
        beta = slopes(train, ['base', event], part)
        out['head_'+part] = q[['base', event]].to_numpy() @ beta
        info[part] = beta.tolist()
    out['E3'] = out.head_gap + out.head_day
    out['gate'] = gate(train, q)
    for name, weight in [('E4', out.gate), ('gate_fixed', .5)]:
        blend = .5*(q.tf + weight*q.ov + (1-weight)*q.intr)
        score = z(z(blend.to_numpy().reshape(-1, N))).ravel()*q.risk
        out[name] = live[0]*score + live[1]*q.event
    beta = slopes(train, ['style', 'event'])
    info['style'] = beta.tolist()
    out['E5'] = q[['style', 'event']].to_numpy() @ beta
    out['E6'] = out[['E2','E3','E4','E5']].mean(axis=1)
    assert np.isfinite(out.select_dtypes('number')).all().all()
    return out, info


def predictions(panel, folds):
    rows = []
    log = {}
    def history(start):
        excluded = panel.loc[panel.date < start, 'date'].max()
        fit = panel[(panel.date < excluded) & panel.valid & (panel.y.abs() <= .23)]
        assert np.isfinite(fit[['gap','day','y']]).all().all()
        return fit
    anchor = history(panel.loc[panel.fold.eq(HIST[2]['name']), 'date'].min())
    for f in folds:
        name = f['name']
        q = panel.loc[panel.fold.eq(name)].drop(columns=LABELS)
        train = history(q.date.min())
        result, log[name] = forecast(train, anchor, q)
        rows.append(result)
    return pd.concat(rows, ignore_index=True), log


def daily_scores(scored, cols):
    ic = day_ic(scored, cols)
    err = scored[cols].sub(scored.y, axis=0)**2
    mse = err.groupby(scored.date).mean()
    daily = pd.concat({'ic':ic, 'mse':mse}, axis=1)
    daily.columns = ['_'.join(c) for c in daily.columns]
    daily['n'] = scored.groupby('date').size()
    daily['fold'] = scored.groupby('date').fold.first()
    return daily


def summary(daily, cols):
    return pd.DataFrame([dict(model=m, days=len(daily), rows=daily.n.sum(),
                              ic=daily['ic_'+m].mean(),
                              mse=np.average(daily['mse_'+m], weights=daily.n))
                         for m in cols]).set_index('model')


def paired(daily, a, b, block=15):
    n = len(daily)
    ix = np.random.default_rng(42).integers(n-block+1, size=(10000, (n+block-1)//block, 1))
    ix = (ix+np.arange(block)).reshape(len(ix), -1)[:, :n]
    ic = (daily['ic_'+b]-daily['ic_'+a]).to_numpy()
    w = daily.n.to_numpy()
    gain = (daily['mse_'+a]-daily['mse_'+b]).to_numpy()*1e6
    lo, hi = np.percentile(ic[ix].mean(1), [2.5,97.5])
    gl, gh = np.percentile((gain*w)[ix].sum(1)/w[ix].sum(1), [2.5,97.5])
    return dict(reference=a, model=b, block=block, delta_ic=ic.mean(), ic_low=lo,
                ic_high=hi, gain_e6=np.average(gain, weights=w), low_e6=gl,
                high_e6=gh, better_days=int((gain>0).sum()))


def digest():
    return {f: hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
            for f in ['protocol.py','features.py','study.py']}


def select(d):
    periods = [d[~d.fold.eq('H202501')], d[d.fold.eq('H202501')]]
    result = pd.concat([summary(s, MODELS).add_suffix('_'+name)
                        for s,name in zip(periods,['2024','val'])], axis=1)
    result['score'] = 0.
    for name in ['2024','val']:
        mse = result['mse_'+name]
        result['score'] += .5*(result['ic_'+name]+.003*1e6*(mse['C0']-mse))
    return result


def run(final=False):
    stage = 'test' if final else 'dev'
    if final:
        frozen = json.loads(FREEZE.read_text())
        assert frozen['code'] == digest()
    panel = read_panel(final)
    pred, log = predictions(panel, TEST if final else HIST[2:])
    cols = MODELS + CONTROLS
    if final:
        archived = pd.read_parquet(OLD/'predictions_full.parquet')
        assert pred[KEYS].equals(archived.reset_index(drop=True)[KEYS])
        pred = pred.merge(archived[KEYS + ['wf_event','static_event']], on=KEYS, validate='1:1')
        cols = ['wf_event','static_event'] + cols
    scored = pred.merge(panel[KEYS + LABELS], on=KEYS, validate='1:1')
    scored = scored.loc[scored.valid].copy()
    d = daily_scores(scored, cols)
    if not final:
        table = select(d)
        frozen = dict(code=digest(), selection=table.to_dict('index'), winner=table.score.idxmax(),
                      rule='0.5 each for 2024 and Jan-Apr 2025, IC + 0.003 per 1e-6 MSE saved vs C0')
        print(table.to_string(), '\nFrozen choice', frozen['winner'])
        if FREEZE.exists():
            assert json.loads(FREEZE.read_text()) == frozen, 'Existing selection differs'
        else:
            FREEZE.write_text(json.dumps(frozen, indent=2))
        table.to_csv(OUT/'selection.csv')
    else:
        assert (len(pred), len(scored), len(d)) == (56980,56658,184)
        result = summary(d, cols)
        np.testing.assert_allclose(result.loc['wf_event',['ic','mse']].to_numpy(float),
                                   [.07806243615416826,.0004508596271662067], atol=1e-12,rtol=0)
        print('Frozen choice',frozen['winner'], '\n', result.to_string(float_format='%.10f'))
        comparisons = [('wf_event',m) for m in MODELS] + [('C0','E1'),('C0','E2'),
                       ('E2','E3'),('E2','E4'),('gate_fixed','E4'),('E2','E5'),('E2','E6')]
        pairs = [paired(d,a,b) for a,b in comparisons]
        pairs += [paired(d,'wf_event',frozen['winner'],k) for k in [5,30]]
        pd.DataFrame(pairs).to_csv(OUT/'paired.csv', index=False)
        result.to_csv(OUT/'test.csv')
    pred.to_parquet(OUT/f'{stage}_predictions.parquet',index=False)
    (OUT/f'{stage}_fits.json').write_text(json.dumps(log,indent=2))
    d.to_csv(OUT/f'{stage}_daily.csv')
    pd.concat({k:summary(s,cols) for k,s in d.groupby('fold')},names=['fold']).to_csv(OUT/f'{stage}_folds.csv')


if __name__ == '__main__':
    run('--test' in sys.argv)
