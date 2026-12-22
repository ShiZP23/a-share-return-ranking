"""Compare new historical branches against archived formulas and perturbed future outcomes."""
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
import torch

import features
from protocol import OUT, HIST, wf, panel
from src.retrieval import compute_dual_retrieval_signals


def check():
    torch.set_num_threads(3)
    df, cols = panel()
    fold = HIST[0]
    tr, va, _ = wf.make_fold_masks(df, fold)
    fit = tr | va
    q = df.date.dt.strftime('%Y-%m-%d').between(fold['test_start'],fold['test_end']).to_numpy()
    expected = pd.read_parquet(OUT/'components'/(fold['name']+'.parquet'))
    ref = compute_dual_retrieval_signals(df, fit, target_col='wf_target_log_ret')
    np.testing.assert_allclose(expected.event, ref.ev_cs_gated[q], atol=2e-7, rtol=1e-4)
    np.testing.assert_allclose(expected.vol, ref.vol_rel[q], rtol=1e-10)
    print('PASS historical event parity, max error',abs(expected.event-ref.ev_cs_gated[q]).max())
    altered = df.date >= df.loc[q, 'date'].min()
    df.loc[altered, ['target_log_ret','wf_target_log_ret','wf_y_ov','wf_y_intra']] = .123
    df.loc[altered, ['wf_valid','is_valid_target']] = False
    with tempfile.TemporaryDirectory() as temp:
        features.OUT = Path(temp)
        try:
            features.make(df, cols, fold)
            check = pd.read_parquet(Path(temp)/'components'/(fold['name']+'.parquet'))
            pd.testing.assert_frame_equal(expected, check, check_exact=True)
        finally:
            features.OUT = OUT
    print('PASS historical component forecasts unchanged after replacing query and future outcomes')


if __name__ == '__main__':
    check()
