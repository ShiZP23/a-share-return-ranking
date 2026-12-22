# A-Share Return Ranking

[中文说明](README.zh-CN.md) · [Model and evaluation](docs/method.md) · [Reproduction guide](docs/reproduction.md) · [Research slides in Chinese](docs/defense.pdf)

**When should a stock ranker ignore a new signal?** This study forecasts next-day close-to-close log returns for 308 Chinese A-shares. A dual-axis Transformer compares each stock's recent history with its peers. A second model uses the last ten observable outcomes to decide whether to keep a correction or revert to the baseline for the entire day.

The fixed model achieved **0.08737 mean daily Rank-IC** across 184 scoring days. Fallback improved Rank-IC by **0.00116** over always applying the correction. The evidence for an improvement over the simpler reversal baseline was inconclusive.

## Design

```mermaid
flowchart LR
    A[15 days of prices] --> B[Temporal attention]
    B --> C[Cross-stock attention]
    N[Prices and news] --> D[Historical event retrieval]
    C --> E[Calibration and multitask fusion]
    D --> E
    E --> F[Adaptive reversal baseline]
    W[5-day price windows] --> R[Low-risk factors]
    W --> P[LightGBM return distribution]
    W --> G[10 observed outcomes]
    R --> H[Weighted correction]
    P --> H
    F --> H
    H --> K[Monotone calibration]
    K --> Y[Daily decision]
    G --> Y
    F -->|fallback| Y
    Y --> Z[308 forecasts]
```

The monitor recomputes ten **five-day proxy** forecasts inside the 15-day input window. Recomputing ten full historical backbone forecasts would require earlier information. The [implementation](experiments/sprint19/monitor.py) separates the proxy's observed outcomes from the current forecast.

## Results

The primary evaluation uses fixed training parameters and one prediction per stock per day. The rolling extension can refit its backbone using previously realized outcomes. Its backbone also differs, so the comparison cannot isolate the effect of retraining.

| Protocol | Model | Rank-IC ↑ | MSE × 10⁴ ↓ | Months above 0.09 |
| --- | --- | ---: | ---: | ---: |
| Fixed | Fusion baseline | 0.07613 | 4.506911 | 4/9 |
| Fixed | Adaptive reversal | 0.08693 | 4.502535 | 3/9 |
| Fixed | Always apply correction | 0.08621 | 4.502831 | 3/9 |
| Fixed | **Selected model** | **0.08737** | **4.502562** | **3/9** |
| Rolling | Selected model | 0.08808 | 4.500897 | 5/9 |

[Fixed ablations](results/fixed_test.csv) · [Rolling ablations](results/rolling_test.csv) · [Monthly effects](results/impact.csv) · [Paired intervals](results/paired.csv)

**Limits.** The test period was examined across multiple research rounds. The final round locked the selection before scoring, but it still reuses that period. The fixed model's Rank-IC fell to 0.06321 in August–October 2025. The experiments did not establish stable performance above 0.09. The evaluation measures statistical prediction quality and does not simulate trading costs or execution.

## Quick start

Check the consistency of both result tables using only the Python standard library.

```bash
git clone https://github.com/ShiZP23/a-share-return-ranking.git
cd a-share-return-ranking
python3 scripts/check_results.py
```

To run the synthetic tests, use Python 3.11–3.13 and install the dependencies below. These tests exercise timing, label masking, rank alignment, model equivariance, distribution estimates and fallback behavior without any market data.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests -v
```

## Repository guide

| Location | Purpose |
| --- | --- |
| [src](src) | Input alignment, feature construction, retrieval, losses and metrics |
| [research](research) | Neural architectures, training runner and experiment definitions |
| [scripts](scripts) | Baselines, walk-forward training and independent evaluation |
| [experiments](experiments) | Stage-specific code and research notes, including the [final model](experiments/sprint19) |
| [results](results) | Aggregate metrics from the reported experiment |
| [docs](docs) | Protocol, reproduction instructions and editable Beamer slides |

## Data and reuse

The study used a course-provided panel with 872 trading days and 1,145,620 news records. The original data, weights and per-stock predictions are excluded. Full training requires authorized access to the data described in the [reproduction guide](docs/reproduction.md).

This repository documents a course research project. Follow applicable course policies when using the material. No redistribution rights for the dataset or additional software license are granted by this publication.
