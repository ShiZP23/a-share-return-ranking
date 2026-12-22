# Reproduction guide

[Project overview](../README.md) · [Methods](method.md) · [Final experiment](../experiments/sprint19/README.md)

The public release supports two levels of verification. Aggregate checks and unit tests run without the original data. Training and per-stock evaluation require authorized access to the original price and news files.

## 1. Data-free checks

From the repository root, run `python3 scripts/check_results.py` with a recent Python 3 interpreter. It combines monthly ICs using their daily sample counts and checks dispersion, period means, fallback gains and paired contrasts in both protocols. It cannot recover per-stock forecasts or independently reconstruct the bootstrap samples from aggregate data.

For the full tests, use a local virtual environment. On macOS, LightGBM may need an OpenMP runtime such as libomp.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -v
```

[Protocol tests](../tests/test_protocol.py) check time boundaries, duplicate news, split isolation, masking, complete rolling coverage and MSE weighting. [Model tests](../tests/test_final_model.py) use generated tensors to check stock permutations, probability normalization, fallback triggers and monotone calibration.

The recorded run used Python 3.13 on macOS. [Environment snapshot](reference-versions.txt) records direct library versions from that environment. It is a historical reference, not a portable lockfile. For installation use [requirements.txt](../requirements.txt).

## 2. Authorized dataset

The data directory and checkout must be siblings. In the original experiment notes, “project” refers to the checkout root.

```text
workspace/
├── a-share-return-ranking/
│   ├── .venv/
│   └── ...
└── splits/
    ├── train/{prices.csv,news.parquet}
    ├── val/{prices.csv,news.parquet}
    └── test/{prices.csv,news.parquet}
```

Prices require six-digit stock identifiers, local market-close timestamps, open, high, low, close, VWAP, volume, unadjusted close, tradability, adjustments and returns. The news schema includes publication time, ticker, article ID, title, summary, relevance and sentiment fields. See the [data loader](../src/data.py). Keep the course files outside version control.

## 3. Research pipeline

Run in a fresh checkout with several gigabytes available. The historical stages are coupled. The final experiment alone cannot generate the earlier backbones. The sequence below describes the dependency path, not a guarantee of identical scores across environments.

```bash
# Rebuild static and walk-forward scores, retrieval banks and reference metrics
./reproduce.sh

# Build historical folds, auxiliary networks, news controls and reversal forecasts
./experiments/sprint10/run.sh --rebuild
./experiments/sprint11/run.sh --rebuild
./experiments/sprint13/run.sh --rebuild
./experiments/sprint14/run.sh --all
./experiments/sprint15/run.sh --fresh
./experiments/sprint16/run.sh --fresh

# The last stage imports feature code from sprint18
./experiments/sprint19/run.sh --fresh
```

Experiments 12, 17 and 18 are additional comparisons. Stage 19 imports code from stage 18 without requiring its trained checkpoints. Historical scripts include strict checks against reference numbers and frozen decisions. Hardware, solver versions or seeds can change these. If an audit fails, inspect the first divergent stage and retain a separate record of the rerun.

Generated artifacts go under the ignored `outputs/` directory. After a completed run, use `./experiments/sprint19/run.sh --check` for auditing or `--replay` to regenerate predictions from frozen local artifacts. The original hashes, model weights, raw labels, article text, individual scores and private data are excluded. The [published CSVs](../results) are independent snapshots and are never read by the fitting scripts.

## Result columns

- `fixed_test.csv` and `rolling_test.csv` report mean daily IC, unscaled MSE, monthly standard deviation, weakest month, count above 0.09 and the three consecutive test blocks.
- `ref` identifies the earlier backbone, `prior` the reversal baseline, `selected` the frozen final system and `no_fallback` the always-on correction.
- `impact.csv` reports the number of scoring days, fallback counts and the selected-minus-always-on monthly Rank-IC change.
- `paired.csv` reports selected-minus-reference IC, reference-minus-selected MSE multiplied by one million, and paired block-bootstrap intervals. The main block length is 15 days.

## Slides

Compile [defense.tex](defense.tex) twice with XeLaTeX in the docs folder. The file embeds the figures and numbers for the recorded run. Rebuilding the model does not update this snapshot.
