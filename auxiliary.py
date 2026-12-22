"""Fit only the auxiliary heads that enter Sprint 13's fixed F_mixed."""

import os, sys, time

os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="5", MKL_NUM_THREADS="5")
from paths_local import ROOT, HERE

sys.path.insert(0, str(ROOT / "experiments/sprint13"))
import engine, experts, multitask

for module in (engine, experts, multitask):
    module.OUT = HERE / "aux_weights"
engine.OUT.mkdir(exist_ok=True)
from src.data import load_prices
import pandas as pd


def data_for(splits):
    p = load_prices(splits).sort_values(engine.KEYS).reset_index(drop=True)
    # All selected experts use only daily price inputs. Keep unused news tensor separate.
    for k in (
        "news_cnt",
        "news_wsent_mean",
        "news_rel_max",
        "news_intraday_wsent",
        "news_overnight_wsent",
        "news_pol_mean",
        "news_pol_std",
        "news_rel_sum",
    ):
        p[k] = 0.0
    return p, engine.tensorize(p)


if __name__ == "__main__":
    experts.EXPERTS = ["gap_dual", "neutral_dual"]
    p, data = data_for(["train", "val"])
    print("Train days", len(data["days"]["train"]), flush=True)
    experts.prepare(data, p)
    for seed in engine.SEEDS:
        for task in experts.EXPERTS:
            if not (engine.OUT / f"{task}_{seed}_6.pt").exists():
                start = time.time()
                experts.train_task(data, task, seed, None)
                print(task, seed, round(time.time() - start, 1), flush=True)
    multitask.fit(data, p)
    del p, data
    p, data = data_for(["train", "val", "test"])
    for split in ("val", "test"):
        values = pd.concat(
            [
                p.loc[p.split == split, engine.KEYS].reset_index(drop=True),
                experts.score(data, split),
                multitask.predict(data, split),
            ],
            axis=1,
        )
        values.to_csv(HERE / f"aux_{split}.csv", index=False, float_format="%.17g")
        print(split, len(values), flush=True)
