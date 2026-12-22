"""Regression checks for timing, label masking, event priors and bootstrap weights."""
import importlib
import sys
from pathlib import Path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts")]
import numpy as np
import pandas as pd
from src.data import align_news_to_trading_day
from src.news_clean import deduplicate_news
from src.retrieval import compute_dual_retrieval_signals, PEER_SOURCE_COLS
from research.runner import _save_split_predictions, load_full_scores
review=importlib.import_module("11_dual_retrieval_and_mechanisms")

class Protocol(unittest.TestCase):
    def test_cutoff_weekend_and_duplicates(self):
        closes=pd.to_datetime(["2025-05-09 15:00","2025-05-12 15:00"]).tz_localize("Asia/Shanghai")
        news=pd.DataFrame(dict(clean_ticker=["000001"]*5+["000002"],
              newsts=[closes[0],closes[0]-pd.Timedelta(minutes=2),closes[0]+pd.Timedelta(seconds=1),
                      closes[1],closes[1],closes[0]],
              newsid=list(range(6)),newstitle=["公告！","公告","公告","","","公告"],relevance=[1,.1,1,1,1,1]))
        result=deduplicate_news(align_news_to_trading_day(news,closes))
        self.assertSetEqual(set(result.newsid),{0,2,3,4,5})
        self.assertEqual(result.set_index("newsid").loc[2,"aligned_date"],closes[1])
        self.assertEqual(result.set_index("newsid").loc[0,"aligned_date"],closes[0])

    def test_mask_changes_only_scoring(self):
        df=pd.DataFrame(dict(clean_ticker=["01","02","03"],date=[1]*3,split=["test"]*3,
                             target_log_ret=[.01,.02,.03],is_valid_target=[True]*3))
        p=np.array([.1,.3,.2])
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            for keep in [True,False]:
                df.loc[1,"is_valid_target"]=keep
                _save_split_predictions(df,p,root)
                np.testing.assert_array_equal(load_full_scores(df,root),p)
                self.assertEqual(len(pd.read_parquet(root/"preds_test.parquet")),2+int(keep))
            df.iloc[:2].assign(pred=1).to_parquet(root/"scores_full.parquet")
            with self.assertRaises(ValueError):
                load_full_scores(df,root)

    def test_no_future_labels_in_retrieval(self):
        rng=np.random.RandomState(8)
        t,n=120,14
        df=pd.DataFrame({k:rng.normal(0,.01,t*n) for k in
                         sorted(set(PEER_SOURCE_COLS+["upper_shadow","lower_shadow","log_amount_csz","log_news_cnt"]))})
        df["date"]=np.repeat(np.arange(t),n)
        df["clean_ticker"]=np.tile([f"{x:06d}" for x in range(n)],t)
        df["high"],df["low"],df["close"]=10.1,9.9,10.
        df["close_return"]=rng.uniform(-.025,.025,t*n)
        fit=(df.date<100).to_numpy()
        df["target_log_ret"]=rng.normal(0,.01,t*n)
        def run():
            return compute_dual_retrieval_signals(df,fit)
        original=run()
        df.loc[~fit,"target_log_ret"]=999.
        changed=run()
        for k in vars(original):
            np.testing.assert_array_equal(getattr(original,k),getattr(changed,k))
        df.loc[df.date==41,"target_log_ret"]=.18
        nearby=run()
        same=df.date.between(26,56)
        np.testing.assert_allclose(original.ev_cs_gated[same],nearby.ev_cs_gated[same],atol=1e-7)
        np.testing.assert_allclose(original.ev_ret_tot[same],nearby.ev_ret_tot[same],atol=1e-7)

    def test_incomplete_rolling_panel_fails(self):
        df=pd.DataFrame(dict(clean_ticker=["01","02","03"],date=[1]*3,split=["test"]*3))
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/"fold.parquet"
            df.iloc[:2].assign(pred=[1.,2.]).to_parquet(path)
            with self.assertRaises(ValueError):
                review.combine(df,np.zeros(3),[path])

    def test_weighted_mse(self):
        a=pd.DataFrame(dict(rank_ic=[0.,0.],mse=[1.,0.],n_stocks=[3,1]))
        b=a.assign(mse=0.)
        result=review.paired(dict(a=a,b=b),"a","b",np.array([[0,1],[1,0]]))
        self.assertEqual(result["mse_gain_e6"],750000.)
        self.assertEqual(result["mse_ci_e6"],[750000.]*2)

    def test_fold_boundaries(self):
        dates=pd.bdate_range("2024-12-01","2026-01-30")
        df=pd.DataFrame(dict(date=dates,split=np.where(dates>="2025-05-01","test","train"),
                             wf_valid=True,is_valid_target=True))
        for fold in review.wf.QUARTER_FOLDS:
            tr,va,te=review.wf.make_fold_masks(df,fold)
            changed=df.copy()
            changed.loc[te,"is_valid_target"]=False
            a,b,c=review.wf.make_fold_masks(changed,fold)
            np.testing.assert_array_equal(a,tr)
            np.testing.assert_array_equal(b,va)
            self.assertFalse(c.any())
            self.assertLess(np.flatnonzero(tr)[-1]+1,np.flatnonzero(va)[0])
            self.assertLess(np.flatnonzero(va)[-1]+1,np.flatnonzero(te)[0])

if __name__=="__main__":
    unittest.main()
