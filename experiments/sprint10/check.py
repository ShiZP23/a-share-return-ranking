"""Check frozen selection, coverage, temporal invariance, and independent scoring."""
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import study as s
from protocol import TEST, HIST, OUT, OLD, KEYS
from src.data import load_prices


def check():
    freeze = json.loads(s.FREEZE.read_text())
    assert freeze['code'] == s.digest()
    panel = s.read_panel(True)
    test = pd.read_parquet(OUT/'test_predictions.parquet')
    dev, _ = s.predictions(panel, HIST[2:])
    pd.testing.assert_frame_equal(dev, pd.read_parquet(OUT/'dev_predictions.parquet'))
    dev = dev.merge(panel[KEYS + s.LABELS], on=KEYS, validate='1:1')
    table = s.select(s.daily_scores(dev.loc[dev.valid], s.MODELS))
    pd.testing.assert_frame_equal(table, pd.DataFrame.from_dict(freeze['selection'], orient='index').rename_axis('model'))
    assert freeze['winner'] == table.score.idxmax()
    assert not test.duplicated(KEYS).any() and test.groupby('date').size().eq(308).all()
    for fold in TEST:
        # Perturb all current/future labels, validity flags, and the embargoed day.
        start = panel.loc[panel.fold.eq(fold['name']), 'date'].min()
        excluded = panel.loc[panel.date < start,'date'].max()
        copy = panel.copy()
        mask = copy.date >= excluded
        copy.loc[mask, ['y','gap','day']] = .2
        copy.loc[mask, 'valid'] = ~copy.loc[mask, 'valid']
        simulated, _ = s.predictions(copy, [fold])
        expected = test.loc[test.fold.eq(fold['name']),simulated.columns].reset_index(drop=True)
        pd.testing.assert_frame_equal(expected, simulated, check_exact=True)
        assert (expected.gate.between(.2,.8)).all()
        assert (abs(expected.C0-expected.E1)>1e-8).mean() > .99
        assert expected.groupby('date').gate.nunique().eq(1).all()
        assert panel.loc[panel.fold.eq(fold['name']),'group'].nunique() == 24
        print('PASS', fold['name'], 'future labels and eligibility masked, forecasts unchanged')
    p = load_prices(['test']).sort_values(KEYS).reset_index(drop=True)
    assert test[KEYS].equals(p[KEYS])
    g = p.groupby('clean_ticker')
    # Independently recover the score mask and target from raw prices.
    nxt = g.close.shift(-1)
    valid = p.istrade.eq(1) & g.istrade.shift(-1).eq(1) & (nxt>0) & (p.close>0)
    actual = test.loc[valid].copy()
    actual['target'] = np.log(nxt[valid]/p.close[valid])
    archived = pd.read_parquet(OLD/'test_scored.parquet').reset_index(drop=True)
    assert actual.reset_index(drop=True)[KEYS].equals(archived[KEYS])
    np.testing.assert_allclose(actual.target, archived.target_log_ret, rtol=0, atol=1e-14)
    assert len(actual)==56658 and actual.date.nunique()==184
    metrics = pd.read_csv(OUT/'test.csv', index_col='model')
    for m in metrics.index:
        ic = np.mean([spearmanr(t[m], t.target).statistic for _, t in actual.groupby('date')])
        mse = np.mean((actual[m]-actual.target)**2)
        np.testing.assert_allclose([ic,mse], metrics.loc[m,['ic','mse']], atol=1e-12, rtol=0)
    print('PASS', len(metrics), 'models including controls, 56980 forecasts each, 56658 scored rows')
    print('PASS frozen choice',freeze['winner'], 'and all validation predictions')


if __name__ == '__main__':
    check()
