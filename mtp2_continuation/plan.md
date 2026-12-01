# MTP Plan — Deep Spread Forecasting for Pairs Trading (Direction A)

**Working title:** *Machine-Learning-Enhanced Statistical Arbitrage: Deep Spread Forecasting for Pairs Trading on S&P 500 Equities*
**Builds on:** BTP2 (`../btp2/Pairs_trading_BTP2`) — PCA + OPTICS pair selection, Bollinger / OU / Copula / Cointegration strategies.
**Deadline:** thesis in 3 days (started 2026-11-24).

---

## 1. Research questions

- **RQ1** Can deep learning (LSTM, TCN, Transformer) forecast pair-spread changes better than the classical Ornstein–Uhlenbeck (OU) conditional expectation, out of sample?
- **RQ2** Does better forecast accuracy translate into better *net-of-cost* trading performance?
- **RQ3** Which forecaster / trading rule is most robust across market regimes (2018–2025: 2018 sell-off, 2020 COVID crash, 2022 bear, 2023–24 bull)?

## 2. Part I — Corrected baseline (fixes to BTP2)

Problems found in BTP2 (see `memory.md` §BTP2 audit) and the fix for each:

| # | BTP2 problem | Fix in MTP |
|---|---|---|
| 1 | Copula "strategy" used whole-test-window ranks on price levels + median rule (look-ahead); no copula family fitted | Proper copula: ECDF of **formation-period returns**, Gaussian/Clayton/Gumbel/Frank fitted by Kendall-τ inversion, AIC selection, conditional-probability signals (Liew & Wu 2013) + cumulative mispricing-index variant (Xie et al. 2016) |
| 2 | Bollinger and Cointegration were the same rule | Cointegration = rolling-OLS hedge ratio (past-only) + KPSS stationarity guard, as described in the BTP2 report |
| 3 | Pair selection & hedge ratio fitted on the test window | Strict walk-forward: formation (3 yrs) → test (1 yr); everything fitted on formation only |
| 4 | Saved results had zero transaction costs | 5 bp per leg + 2 bp slippage = 7 bp per unit traded notional, always on |
| 5 | OPTICS clustered raw returns; PCA computed but unused | OPTICS on PCA loadings (asset factor exposures), as in Sarmento & Horta (2020) |
| 6 | OU fitted with OLS AR(1), report said MLE | Exact-transition Gaussian MLE |
| 7 | Single pair, single year | Portfolio of top-N pairs per window, 8 test years (2018–2025) |

## 3. Experimental protocol

- **Data:** Yahoo Finance daily adjusted closes (Stooq now blocks automated downloads), S&P 500 constituents (2023 snapshot, survivorship bias acknowledged) + SPY + ^VIX, 2014-07 → 2025-12.
- **Walk-forward windows:** test year Y ∈ {2018,…,2025}; formation = the 3 calendar years before Y. Last 126 trading days of formation = validation (early stopping, threshold calibration).
- **Pair selection (per window, formation only):** log returns → standardise → PCA (80% var) → asset loadings → OPTICS(min_samples=3) → within-cluster pairs → filters: Engle–Granger p<0.05, Hurst<0.5, half-life ∈[1,252] d, ≥12 mean-crossings/yr → rank by p-value → top N=20 (each stock in ≤3 pairs).
- **Spread:** S_t = log P_A − α − β log P_B (OLS on formation); z = (S − mean_form)/std_form.
- **Execution:** signal at close t, held t→t+1 (robustness: 1-day delay). Gross exposure 1 per pair: w_A = s/(1+|β|), w_B = −sβ/(1+|β|). Portfolio = equal capital across pairs.
- **Costs:** 7 bp × Σ|Δw|. Sensitivity 0–20 bp.
- **Benchmark:** SPY buy-and-hold.

## 4. Part II — Forecasting (Direction A)

**Target:** Δz_{t+1} = z_{t+1} − z_t (spread change in formation-σ units). Ablation: h = 5.
**Inputs (look-back L = 40 days):** z, Δz, standardised returns of leg A, leg B, SPY.
**Pooled ("global") model:** one model per window trained on all selected pairs (≈20 pairs × ~630 days).

| Forecaster | Type |
|---|---|
| Naive (Δz = 0) | floor |
| OU / AR(1) conditional mean (MLE) | classical benchmark |
| ARIMA (AIC-selected, per pair) | classical (Sarmento & Horta) |
| Gradient-boosted trees (sklearn HGB) | ML baseline |
| LSTM | DL |
| TCN (dilated causal conv) | DL |
| Transformer encoder | DL |

DL models output quantiles {0.1, 0.5, 0.9} (pinball loss) → probabilistic forecasts vs OU's Gaussian interval. 3 seeds each.

**Trading rules (same for every forecaster):**
- **R1 Forecast rule** (Sarmento & Horta): long if ŷ > q90(ŷ_val), short if ŷ < q10(ŷ_val), exit when ŷ changes sign.
- **R2 Forecast-filtered mean reversion:** enter when |z_roll20| > 1.5 AND forecast predicts reversion with |ŷ| > median(|ŷ_val|); exit when |z_roll20| < 0.5. Unfiltered counterpart = "zrule_1.5" baseline → clean ablation of the forecast's value.

**Metrics:** RMSE, MAE, directional accuracy, R²_OOS vs naive (Campbell–Thompson), Diebold–Mariano (HLN-corrected) vs OU, pinball loss, 80%-interval coverage; trading: ann. return, vol, Sharpe, Sortino, max DD, Calmar, hit rate, turnover, #trades, holding period — per year and full 2018–2025.

## 5. Code layout

```
mtp2_continuation/
  src/mtp/            config, data, stats, selection, copulas, strategies, backtest, metrics,
                      forecasting/{dataset, classical, deep, rules}, reporting
  scripts/            01_download_data.py, 02_select_pairs.py, 03_run_baselines.py,
                      04_run_forecasting.py, 05_make_report.py
  data/raw|processed  cached prices (parquet)
  results/<YYYYMMDD-HHMM>_<label>/   config.json, tables/, figures/, log.txt, README.md
  results/INDEX.md    registry of all runs
```
Python env: `C:\Users\arkak\.venvs\mtp2` (outside OneDrive to avoid syncing torch).

## 6. Schedule

| Day | Work |
|---|---|
| Day 1 (Nov 24) | Docs, env, data, corrected baseline, baseline runs, forecasting code |
| Day 2 (Nov 25) | Forecasting runs, ablations (h=5, delay, costs), figures/tables |
| Day 3 (Nov 26) | Thesis writing (LaTeX), reuse BTP2 theory chapters |

## 7. Thesis outline

1. Introduction & RQs · 2. Literature · 3. Data & walk-forward pair selection · 4. Baseline strategies revisited · 5. Forecasting models · 6. Forecast-based trading rules · 7. Results · 8. Discussion, limitations, conclusion
