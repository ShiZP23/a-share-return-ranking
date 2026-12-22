"""Fit the published fixed dual-axis Transformer on the course panel."""

import os

os.environ.update(OMP_NUM_THREADS="6", MKL_NUM_THREADS="6", OPENBLAS_NUM_THREADS="1")
import sys, json, time
from paths_local import ROOT, HERE as OUT

sys.path.insert(0, str(ROOT))
import numpy as np
import torch
import research.runner as runner
from src import features
from research.schemas import ExperimentSpec
from src.metrics import compute_daily_metrics


def train():
    torch.set_num_threads(6)
    spec = next(
        x
        for x in json.loads(
            (ROOT / "research/queues/sprint4_ablation_and_news_nlp.json").read_text(
                encoding="utf-8"
            )
        )
        if x["exp_id"].startswith("s4_03")
    )
    assert (
        spec["feature_set"] == "price"
        and spec["params"]["arch"] == "transformer_csattn"
    )
    print(spec, flush=True)
    cache = runner.SharedDatasetCache()
    td = cache.get_sequence_tensor("price")
    assert td["seq_cols"] == list(features.PRICE_DAILY_COLS) and td["X_norm"].shape == (
        872,
        308,
        11,
    )
    print("days", {k: len(v) for k, v in td["split_indices"].items()})
    original_metrics = runner.compute_daily_metrics
    original_fit = runner.fit_affine_calibration
    all_preds = []
    for seed in spec["seeds"]:
        dest = OUT / f"seed_{seed}"
        dest.mkdir(exist_ok=True)
        if (dest / "pred.npy").exists() and "--fresh" not in sys.argv:
            all_preds.append(np.load(dest / "pred.npy"))
            continue
        log = []
        start = time.perf_counter()

        # Observe the original runner at validation time to retain its best state.
        def watch(frame):
            vm, daily = original_metrics(frame)
            ctx = sys._getframe(1).f_locals
            if "p_cal" not in ctx:
                row = dict(
                    epoch=len(log) + 1,
                    ic=float(vm["mean_rank_ic"]),
                    mse=float(vm["mse"]),
                    seconds=round(time.perf_counter() - start, 1),
                )
                if row["ic"] > ctx["best_score"]:
                    torch.save(ctx["model"].state_dict(), dest / "best.pt")
                log.append(row)
                (dest / "epochs.json").write_text(json.dumps(log, indent=2))
                print(seed, row, flush=True)
            return vm, daily

        def calibrate(p, y):
            a, b = original_fit(p, y)
            (dest / "calibration.json").write_text(json.dumps(dict(a=a, b=b)))
            return a, b

        runner.compute_daily_metrics = watch
        runner.fit_affine_calibration = calibrate
        pred, _ = runner._run_nn(
            ExperimentSpec.from_dict(dict(spec, seeds=[seed])), cache
        )
        assert np.isfinite(pred).all()
        np.save(dest / "pred.npy", pred)
        all_preds.append(pred)
    pred = np.mean(all_preds, axis=0)
    np.save(OUT / "transformer.npy", pred)
    (OUT / "spec.json").write_text(json.dumps(spec, indent=2))
    for part in ["val", "test"]:
        t = cache.df.loc[
            (cache.df.split == part) & cache.df.is_valid_target,
            ["date", "target_log_ret"],
        ]
        t["pred"] = pred[t.index]
        print(
            part,
            compute_daily_metrics(t.rename(columns={"target_log_ret": "target"}))[0],
        )


if __name__ == "__main__":
    train()
