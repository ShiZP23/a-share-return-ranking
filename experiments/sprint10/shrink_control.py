"""Apply E1 directly to the archived rolling fit, keeping the original fit sample and penalty."""
import importlib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from protocol import OUT, OLD, KEYS, TEST, wf
from study import FREEZE, daily_scores, summary, paired
from src.retrieval import cs_zscore_array

original = importlib.import_module('11_dual_retrieval_and_mechanisms')


def run():
    assert FREEZE.exists()
    df, _ = wf.build_continuous_panel()
    dates = df.date.to_numpy()
    def norm(a):
        return cs_zscore_array(dates, a)
    def combine(folder, files):
        return original.combine(df, original.load_full_scores(df, OLD/folder), files)
    tf = combine('s4_03', [OLD/'tf_full'/(f['name']+'.parquet') for f in TEST])
    ridge = combine('s1_02', [OLD/'ridge_full.parquet'])
    base = norm(norm(.5*(norm(tf)+norm(ridge))))
    parts = []
    for f in TEST:
        tr, va, _ = wf.make_fold_masks(df, f)
        mask = df.date.dt.strftime('%Y-%m-%d').between(f['test_start'],f['test_end']).to_numpy()
        with np.load(OLD/'banks'/(f['name']+'_42.npz')) as bank:
            np.testing.assert_array_equal(bank['fit'], tr|va)
            x = np.column_stack([base*(.65+.35*bank['vol']), bank['event']])
        fit = (tr|va) & df.wf_target_log_ret.abs().le(.23).to_numpy()
        scale = StandardScaler(with_mean=False).fit(x[fit]).scale_
        beta = Ridge(alpha=5000., fit_intercept=False).fit(x[fit]/scale, df.loc[fit,'wf_target_log_ret']).coef_/scale
        q = df.loc[mask, KEYS].copy()
        q['original'] = x[mask] @ beta
        q['postfit'] = x[mask] @ (beta*[.75,.85])
        q['fold'] = f['name']
        parts.append(q)
    full = pd.concat(parts, ignore_index=True)
    archive = pd.read_parquet(OLD/'predictions_full.parquet').reset_index(drop=True)
    assert full[KEYS].equals(archive[KEYS])
    np.testing.assert_allclose(full.original, archive.wf_event, atol=1e-12, rtol=0)
    print('Unscaled fit matches original, max absolute error', abs(full.original-archive.wf_event).max())
    full.to_parquet(OUT/'shrink_predictions.parquet', index=False)
    scored = full.merge(df.loc[df.is_valid_target,KEYS+['target_log_ret']], on=KEYS,
                        validate='1:1').rename(columns={'target_log_ret':'y'})
    assert len(scored)==56658
    cols = ['original','postfit']
    d = daily_scores(scored, cols)
    results = pd.concat({k: summary(s,cols) for k,s in [('all',d), *d.groupby('fold')]},names=['fold'])
    results.to_csv(OUT/'shrink.csv')
    print(results.to_string(float_format='%.10f'))
    delta = paired(d, *cols)
    pd.DataFrame([delta]).to_csv(OUT/'shrink_paired.csv', index=False)
    print(delta)


if __name__ == '__main__':
    run()
