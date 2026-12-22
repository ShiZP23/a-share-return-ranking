"""Evaluate frozen static and expanding-window specifications using complete score panels."""
from pathlib import Path
from types import SimpleNamespace
import importlib
import json
import sys
import datetime as dt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
import numpy as np
from src.config import CACHE_DIR, LOOKBACK_DAYS
from src.metrics import compute_daily_metrics
from src.retrieval import (calibrate_and_fuse_retrieval, classify_ashare_microstructure_events,
                           cs_zscore_array, EVENT_BUCKET_NAMES)
from research.runner import load_full_scores, _run_ridge
from research.schemas import ExperimentSpec

banks = importlib.import_module("13_retrieval_banks")
wf, OUT, SEEDS = banks.wf, banks.OUT, banks.SEEDS
KEYS = ["date", "clean_ticker"]
EVENT = dict(use_peer=False, use_event=True, use_vol_risk=True)


def combine(df, full, files):
    """Replace the entire test block, never fill from a score filtered by tomorrow's trades."""
    scored = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    test = (df.split == "test").to_numpy()
    part = df.loc[test,KEYS].merge(scored,on=KEYS,how="left",validate="1:1",sort=False)
    if len(part) != len(scored) or not np.isfinite(part.pred).all():
        raise ValueError("Expected a complete, unique score for each test stock-day")
    out = full.copy()
    out[test] = part.pred.to_numpy()
    return out


def infer(df, price_features):
    dates = df.date.to_numpy()
    T, N = df.date.nunique(), df.clean_ticker.nunique()
    assert len(df) == T*N and not df.duplicated(KEYS).any()
    assert pd.MultiIndex.from_frame(df[KEYS]).is_monotonic_increasing
    tf = load_full_scores(df,OUT/"s4_03")
    ridge = load_full_scores(df,OUT/"s1_02")
    raw_spec = json.loads((OUT/"s1_02"/"spec.json").read_text())
    raw_spec["target_mode"] = "raw"
    raw_df = df.copy(deep=False)
    raw_df["is_valid_target"] = df.is_valid_target & (df.date >= df.date.unique()[LOOKBACK_DAYS-1])
    raw,_ = _run_ridge(ExperimentSpec.from_dict(raw_spec),SimpleNamespace(
        df=raw_df,get_tabular_features=lambda _:price_features))
    tf_roll = combine(df,tf,[OUT/"tf_full"/(q["name"]+".parquet") for q in wf.QUARTER_FOLDS])
    rd_roll = combine(df,ridge,[OUT/"ridge_full.parquet"])
    def z(x):
        return cs_zscore_array(dates,x)
    blend = z((z(tf_roll)+z(rd_roll))/2)
    scores = dict(zero=np.zeros(len(df)),ridge_raw=raw,ridge_rank=ridge,dual_tf=tf)
    rolled = {sd: np.full(len(df),np.nan) for sd in SEEDS}
    control = np.full(len(df),np.nan)
    coverage = np.zeros(len(df),int)
    for name,fit,target in banks.masks(df):
        static = name=="static"
        y = np.zeros(len(df))
        y[fit] = df.loc[fit,target]
        if not static:
            fold = next(q for q in wf.QUARTER_FOLDS if q["name"]==name)
            current = df.date.dt.strftime("%Y-%m-%d").between(fold["test_start"],fold["test_end"]).to_numpy()
            assert df.date[fit].max() < df.date[current].min()
            coverage[current] += 1
        for seed in ((42,) if static else SEEDS):
            with np.load(OUT/"banks"/f"{name}_{seed}.npz") as bank:
                np.testing.assert_array_equal(bank["fit"],fit)
                signals = SimpleNamespace(ev_cs_gated=bank["event"],vol_rel=bank["vol"])
            def predict(enabled):
                return calibrate_and_fuse_retrieval(tf if static else blend, signals,dates,fit,y,T,N,
                    **{**EVENT, "use_event":enabled})
            if static:
                scores.update(static_base=predict(False),static_event=predict(True))
            else:
                if seed==42:
                    control[current] = predict(False)[current]
                rolled[seed][current] = predict(True)[current]
    test = df.split.eq("test").to_numpy()
    np.testing.assert_array_equal(coverage,test.astype(int))
    full = df.loc[test,KEYS].copy()
    for label,values in {**scores,"wf_base":control,"wf_event":rolled[42],
                         **{f"seed_{k}":v for k,v in rolled.items()}}.items():
        full[label] = values[test]
    assert np.isfinite(full.drop(columns=KEYS)).all().all()
    full.to_parquet(OUT/"predictions_full.parquet",index=False)
    val = (df.split=="val") & df.is_valid_target
    v = df.loc[val,KEYS+["target_log_ret"]].copy()
    for k,x in scores.items():
        v[k] = x[val]
    v.to_parquet(OUT/"validation.parquet",index=False)
    return full,v


def paired(daily,a,b,ix):
    """Positive values favour b. Reweight MSE by observed stock count in every resample."""
    ic=(daily[b].rank_ic-daily[a].rank_ic).to_numpy()
    n=daily[a].n_stocks.to_numpy()
    g=(daily[a].mse-daily[b].mse).to_numpy()*1e6*n
    def ci(v):
        return np.percentile(v,[2.5,97.5]).tolist()
    return dict(ic_lift=float(ic.mean()),ic_ci=ci(ic[ix].mean(axis=1)),
                mse_gain_e6=float(g.sum()/n.sum()),mse_ci_e6=ci(g[ix].sum(axis=1)/n[ix].sum(axis=1)),
                days_lower_mse=int((g>0).sum()))


def evaluate(df,full,v):
    test=df[df.split=="test"].copy()
    assert test[KEYS].reset_index(drop=True).equals(full[KEYS].reset_index(drop=True))
    mask=test.is_valid_target
    eval_df = full.loc[mask].copy()
    eval_df["target_log_ret"]=test.loc[mask,"target_log_ret"]
    eval_df["bucket"]=classify_ashare_microstructure_events(test.loc[mask])[0]
    eval_df.to_parquet(OUT/"test_scored.parquet",index=False)
    def metrics(data,k):
        return compute_daily_metrics(data,k,"target_log_ret")
    report={"configuration":dict(**EVENT,tf_weight=0.5,retrieval_seeds=list(SEEDS),primary_seed=42),
            "news":json.loads((CACHE_DIR/"daily_news_agg_v2.json").read_text()),
            "validation":{k:metrics(v,k)[0] for k in v.columns[3:]},
            "test":{},"quarters":{},"sensitivity":{},"events":[],"comparisons":{}}
    days={}
    for k in full.columns[2:]:
        summary,d = metrics(eval_df,k)
        if k.startswith("seed_"):
            report["sensitivity"][k]=summary
        else:
            days[k]=d.set_index("date")
            report["test"][k]=summary
    pd.concat(days,axis=1).to_csv(OUT/"daily.csv")
    np.testing.assert_array_equal(full.wf_event,full.seed_42)
    assert len({full[f"seed_{sd}"].to_numpy().tobytes() for sd in SEEDS}) == len(SEEDS)
    nd=len(days["zero"])
    starts=np.random.RandomState(42).randint(0,nd-15+1,size=(10000,(nd+14)//15))
    ix=(starts[:,:,None]+np.arange(15)).reshape(10000,-1)[:,:nd]
    for a,b in [("static_base","static_event"),("wf_base","wf_event"),
                ("zero","wf_event"),("zero","static_event"),("static_event","wf_event"),
                ("ridge_rank","dual_tf")]:
        delta=paired(days,a,b,ix)
        if a=="zero":
            delta.update(ic_lift=None,ic_ci=None)
        report["comparisons"][a+"_to_"+b]=delta
    y=eval_df.target_log_ret
    gain=(y-eval_df.static_base)**2-(y-eval_df.static_event)**2
    for bucket,name in EVENT_BUCKET_NAMES.items():
        sel=eval_df.bucket.eq(bucket)
        means={k:float(eval_df.loc[sel,k].mean()*1e4) for k in ("target_log_ret","static_base","static_event")}
        report["events"].append(dict(name=name,n=int(sel.sum()),means_bps=means,
                                    gain_share=float(gain[sel].sum()/gain.sum())))
    for q in wf.QUARTER_FOLDS:
        cut=eval_df.date.dt.strftime("%Y-%m-%d").between(q["test_start"],q["test_end"])
        report["quarters"][q["name"]]={k:metrics(eval_df[cut],k)[0] for k in ("static_event","wf_base","wf_event")}
    suspended=test[(test.istrade==1)&(test.next_istrade==0)]
    check=full.merge(suspended[KEYS],on=KEYS,validate="1:1")
    assert len(check)==len(suspended) and check.dual_tf.ne(0).all()
    report["coverage"]=dict(full=len(full),scored=len(eval_df),days=nd,new_suspensions=len(check))
    (OUT/"summary.json").write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False))
    with (OUT/"evaluation_log.jsonl").open("a") as f:
        print(json.dumps(dict(at=dt.datetime.now().isoformat(),purpose="Re-evaluation after protocol correction",
                              config=report["configuration"],coverage=report["coverage"],results=report["test"])),file=f)
    for k,m in report["test"].items():
        print(k, m["mean_rank_ic"], m["mse"])


if __name__=="__main__":
    df,cols=wf.build_continuous_panel()
    predictions,validation=infer(df,cols)
    evaluate(df,predictions,validation)
