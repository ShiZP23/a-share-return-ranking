# Forecasting protocol and model

[Back to the project](../README.md) · [Reproduction](reproduction.md)

## Information available at the close

For stock $i$ at trading session $t$, the target is $y_{i,t+1}=\log(C_{i,t+1}/C_{i,t})$. Current inputs end at 15:00 Asia/Shanghai. News is assigned to the first close on or after publication. Items are deduplicated within each stock and close bucket using a cleaned headline prefix. The fixed event bank uses training-period observations.

| Partition | First close | Last close | Sessions | News records |
| --- | --- | --- | ---: | ---: |
| Train | 2022-07-01 | 2024-12-31 | 609 | 849,285 |
| Validation | 2025-01-02 | 2025-04-30 | 78 | 97,848 |
| Test | 2025-05-06 | 2026-01-30 | 185 | 198,487 |

All 308 stocks receive scores before the evaluation mask is applied. Both closes must be tradable with a finite target in the same split. There are 56,980 predictions and 56,658 scored stock-days. Rank-IC is the unweighted average of daily Spearman correlations. MSE weights each eligible stock-day equally.

## Base forecast

The [price backbone](../research/models_nn.py) uses 11 features for each of 15 sessions. The feature gate takes cross-sectional means and standard deviations. A four-head temporal attention layer outputs a 48-dimensional state per time step. The last state and the temporal mean have equal weight. Cross-stock attention transforms the pooled state $u$ into $v$. The output head projects $[u,v-u]$ onto a scalar. Training minimizes negative cross-sectional Pearson correlation plus 50 times MSE.

[Event retrieval](../src/retrieval.py) compares 24-dimensional descriptors within eight event categories using an exponential cosine kernel. Its estimate informs return calibration. The [fusion step](../experiments/sprint13/evaluation.py) adds overnight and style-residual signals. The [reversal term](../experiments/sprint16/filter16.py) uses close-to-VWAP dislocation and a nonnegative state-dependent weight. The resulting forecast $b$ is also the fallback.

## Short-window correction

[Eleven LightGBM models](../experiments/sprint19/law19.py) use 67 features. Two estimate direction probabilities and two estimate conditional absolute magnitudes. When the probabilities sum to more than one, both are divided by their sum. Any remaining mass belongs to flat returns. The expected log return is $p_+\mu_+-p_-\mu_-$. Five threshold classifiers and two direct regressors also contribute to the monitoring proxy.

The current five-day window predicts the unobserved next return. Ten earlier five-day windows have realized outcomes inside the same 15 days. The [monitor](../experiments/sprint19/monitor.py) uses these to estimate marginal ranking skill and MSE improvement. The [selected rule](../experiments/sprint19/safety19.py) combines low-risk signal $R$ and distribution signal $P$.

$$
h=b+0.0003(0.45R+0.75P),\qquad q=\mathrm{clip}(h,-0.002,0.002).
$$

If the four-day score is at most −0.6 or the ten-day score is at most −0.7, the entire day uses $b$. Otherwise it uses $0.95q+1.10(h-q)$. This calibration preserves within-day ranks.

## Selection and uncertainty

The final search included 761 entries, including two references. The historical screens retained 70. The [selection procedure](../experiments/sprint19/run19.py) maximized the lowest monthly mean IC across the fixed and rolling histories, which overlap by four months. Its selected key was **independent__veto__300**. The fixed validation IC was 0.09909.

The fixed protocol preserves training parameters. The separate rolling backbone can incorporate earlier realized test observations in later folds. Previous research iterations had already examined the test period, including the design of the reversal baseline. The paired intervals use 10,000 resamples of contiguous trading-day blocks and do not account for that selection history. See [paired estimates](../results/paired.csv) and [monthly diagnostics](../results/impact.csv).
