"""Score decomposition and diagnostic groups. Never used for selection."""
import numpy as np
import pandas as pd
from protocol import OUT, KEYS
from src.data import load_prices
from study import day_ic, MODELS, daily_scores, summary


def main():
    p = load_prices(['test'])
    g = p.groupby('clean_ticker')
    op = g.open.shift(-1)
    p['gap'] = np.log(op/p.close)
    p['day'] = np.log(g.close.shift(-1)/op)
    p['y'] = p.target_log_ret
    p['next_open'] = np.log(g.open.shift(-2)/op).where(g.istrade.shift(-2).eq(1))
    pred = pd.read_parquet(OUT/'test_predictions.parquet')
    data = pred.merge(p, on=KEYS, validate='1:1')
    x = data[data.is_valid_target].copy()
    models = ['wf_event','static_event'] + MODELS
    daily = daily_scores(x, models)
    months = []
    for month, d in daily.groupby(daily.index.strftime('%Y-%m')):
        tab = summary(d, models)
        tab['gain_e6'] = 1e6*(tab.loc['wf_event','mse']-tab.mse)
        tab['contribution_e6'] = tab.gain_e6*d.n.sum()/daily.n.sum()
        tab['month'] = month
        months.append(tab)
    pd.concat(months).to_csv(OUT/'months.csv')
    result = []
    for name, frame in [('all', x), *x.groupby('fold')]:
        r = pd.DataFrame({k:day_ic(frame, models, k).mean() for k in ['y','gap','day']})
        r['period'] = name
        result.append(r)
    pd.concat(result).rename_axis('model').to_csv(OUT/'attribution.csv')
    # Determine membership before joining future masks. Missing legs are not replaced.
    tradable = data[data.istrade.eq(1)].copy()
    tradable.loc[~tradable.is_valid_target,['y','day','gap','next_open']] = np.nan
    stats = []
    for m in models:
        r = tradable.groupby('date')[m].rank(method='first')
        low = r <= 61
        high = r > tradable.groupby('date')[m].transform('size') - 61
        for k in ['y','gap','day','next_open']:
            spread = (tradable[high].groupby('date')[k].mean() -
                      tradable[low].groupby('date')[k].mean())*1e4
            stats.append(dict(model=m, horizon=k, mean_bps=spread.mean(),
                              days=spread.count(), missing_legs=tradable.loc[high|low,k].isna().sum()))
    pd.DataFrame(stats).to_csv(OUT/'spreads.csv', index=False)
    groups = {'ordinary':x.bucket>=6, 'large':x.bucket.between(4,5),'limit':x.bucket<=3}
    rows = []
    for label, mask in groups.items():
        piece = x.loc[mask]
        for m in models:
            err = (piece[m]-piece.y)**2
            rows.append(dict(group=label, model=m, n=len(piece), mse=err.mean(),
                             gain_vs_zero_e6=1e6*(piece.y**2-err).mean(),
                             contribution_vs_wf_e6=1e6*((piece.wf_event-piece.y)**2-err).sum()/len(x)))
    pd.DataFrame(rows).to_csv(OUT/'groups.csv', index=False)
    summary(daily_scores(x.loc[groups['ordinary']], models), models).to_csv(OUT/'ordinary.csv')
    print('Diagnostics written', len(x), 'rows', len(stats), 'return contrasts')


if __name__ == '__main__':
    main()
