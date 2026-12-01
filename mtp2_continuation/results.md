# results.md — What we found, and why

> Companion to [theory.md](theory.md) (read that first for definitions). All numbers are out-of-sample, walk-forward 2018–2025, equal-weight portfolio of ~20 pairs per year, **net of 7 bp costs** unless stated otherwise.
> Source folders are listed under each section; the full registry is [results/INDEX.md](results/INDEX.md).
> **Read §7 (statistical caveats) before quoting any Sharpe ratio.**

---

## 1. Pair selection
Source: `results/20261124-1039_pair_selection`

| Test year | Stocks | PCA comps (80% var) | Clusters | Candidate pairs | Pass filters | Traded |
|---|---|---|---|---|---|---|
| 2018 | 454 | 112 | 25 | 230 | 23 | 20 |
| 2019 | 459 | 111 | 22 | 191 | 26 | 20 |
| 2020 | 466 | 117 | 28 | 372 | 29 | 20 |
| 2021 | 470 | 60 | 27 | 187 | 18 | 18 |
| 2022 | 471 | 59 | 31 | 222 | 24 | 20 |
| 2023 | 477 | 52 | 35 | 306 | 46 | 20 |
| 2024 | 482 | 88 | 33 | 267 | 40 | 20 |
| 2025 | 486 | 97 | 30 | 279 | 22 | 20 |

**Why it looks like this.**
- The number of PCA components needed swings from 52 to 117. Formation windows containing 2020 (COVID) are dominated by one huge market factor, so after it is removed the remaining variance is spread thin. Calmer windows need fewer components.
- Only about 10% of candidate pairs pass all four statistical filters. Cointegration is rare, even among stocks the clustering has already grouped as similar.
- 92% of the selected pairs share a GICS sector, even though sector labels were never given to the algorithm. The clustering recovers economic twins from return co-movement alone. The most common sectors are Financials (42 same-sector pairs, e.g. HBAN/RF, KEY/PNC), Utilities (26, e.g. XEL/AEP), Energy (19, e.g. EOG/FANG) and Real Estate (14).

---

## 2. The corrected classical baselines (answers "was BTP2 real?")
Source: `results/20261124-1041_baselines_corrected`

### 2.1 Headline table

| Strategy | Sharpe @ 0 bp | Sharpe @ 7 bp | Sharpe @ 7 bp, 1-day delay | Ann. return @ 7 bp | Max DD | Trades / pair-yr | Avg hold (days) | Time in market |
|---|---|---|---|---|---|---|---|---|
| Bollinger (2.0/0.5) | 0.47 | 0.04 | −0.11 | 0.06% | −12.3% | 10.6 | 10 | 42% |
| z-rule 1.5 | **0.71** | 0.11 | −0.11 | 0.33% | −12.7% | 16.0 | 9 | 55% |
| OU (MLE) | −0.07 | −0.11 | −0.12 | −0.63% | −12.8% | 1.4 | 121 | 59% |
| Cointegration (roll-OLS + KPSS) | 0.51 | −0.07 | 0.06 | −0.10% | −4.4% | 5.2 | 8 | 16% |
| Copula daily (Liew–Wu) | 0.65 | −0.96 | −1.29 | −1.19% | −9.1% | 14.3 | 1.6 | 9% |
| **Copula MPI (Xie et al.)** | 0.68 | **0.48** | **0.33** | **1.35%** | **−4.8%** | 4.3 | 70 | 72% |
| SPY (buy & hold, reference) | — | 0.79 | — | 14.4% | −33.7% | — | — | — |

### 2.2 What this tells us, and why

1. **BTP2's +20–30% a year disappears.** With look-ahead removed and costs charged, the best classical rule earns about 1.3% a year at a Sharpe of 0.48. The rest earn roughly zero. Two things drove BTP2's numbers:
   - It chose pairs and hedge ratios on the same data it tested on, so it always picked pairs that *would* revert.
   - It paid no transaction costs.

2. **Costs decide the ranking.**
   - Every rule except OU has a positive gross Sharpe (0.47–0.71), so the mean-reversion effect is real.
   - The z-rule is the clearest example. It trades about 16 times a year per pair, and each round trip turns over about 2 units of notional. That is roughly 32 × 7 bp ≈ 2.2% a year in costs, against a gross return of about 2.6% a year, so almost the whole edge is eaten.
   - Copula-daily is the extreme case: it holds for 1.6 days on average, so it pays costs almost every day and its Sharpe falls from +0.65 to −0.96.

3. **Copula-MPI survives because it trades rarely.**
   - The cumulative index only triggers when a mispricing *persists*, which gives about 4 trades a year with 70-day holds.
   - Turnover is about 8.5 a year, so costs are about 0.6% a year. The gross edge is smaller than the z-rule's, but far less of it is lost to costs.

4. **OU fails for a different reason: a stale anchor.**
   - OU measures the spread against the mean and width estimated in the formation period.
   - Out of sample the spread's level drifts, so OU sits in one position for months (121-day holds, 1.4 trades a year), waiting for a reversion to an old mean that never comes.
   - This same mechanism comes back in the deep-learning results (§4).

5. **Execution delay exposes short-term reversal.**
   - Delaying execution by one day turns the z-rule and Bollinger negative.
   - Part of their gross profit is very short-lived (one-day reversal, close-price noise), which a real trader acting a day late could not capture.
   - The slower copula-MPI keeps a Sharpe of 0.33.

6. **The copula fits are mostly Gaussian.** AIC chose Gaussian in 111 of 158 pair-years, Gumbel in 34, Frank in 11 and Clayton in 2. Daily returns of matched pairs show only mild tail asymmetry.

---

## 3. Forecasting experiment 1 — "formation" features (the pre-registered design)
Sources: `results/20261124-1045_forecasting_h1_main` (h = 1), `results/20261124-1045_forecasting_h5_ablation` (h = 5)

### 3.1 Forecast accuracy, h = 1 (n ≈ 39,500 pair-days)

| Model | RMSE | Dir. acc. | R²_OOS vs zero | Pinball | 80% coverage | DM vs naive (stat, p) | DM vs OU (stat, p) |
|---|---|---|---|---|---|---|---|
| Naive (0) | **0.334** | — | 0 | **0.0723** | 0.84 | — | naive better, p<1e-85 |
| Transformer | 0.340 | 0.499 | −0.040 | 0.0733 | 0.78 | +12.8, p<1e-36 (worse) | −19.5, p<1e-83 (better) |
| LSTM | 0.341 | 0.499 | −0.041 | 0.0740 | 0.75 | +15.8 (worse) | −19.0 (better) |
| GBM | 0.344 | 0.500 | −0.061 | 0.0729 | 0.74 | +17.4 (worse) | −17.2 (better) |
| TCN | 0.347 | 0.497 | −0.078 | 0.0741 | 0.80 | +20.3 (worse) | −15.9 (better) |
| ARIMA | 0.361 | 0.498 | −0.170 | 0.0783 | 0.80 | +16.9 (worse) | −14.8 (better) |
| OU | 0.368 | 0.497 | −0.213 | 0.0799 | 0.80 | +19.7 (worse) | — |

At h = 5 the ordering is the same, with larger gaps: naive RMSE 0.711, LSTM 0.775, Transformer 0.792, TCN 0.851, GBM 0.856, ARIMA 0.939, OU 0.998. Every model is significantly worse than naive.

### 3.2 Trading with these forecasts (Sharpe)

| Strategy | h=1 @ 0 bp | h=1 @ 7 bp | h=5 @ 7 bp |
|---|---|---|---|
| GBM \| R2 | 0.51 | 0.06 | −0.14 |
| Transformer \| R2 | 0.44 | 0.01 | −0.19 |
| TCN \| R2 | 0.39 | −0.05 | −0.15 |
| LSTM \| R2 | 0.34 | −0.08 | −0.21 |
| OU \| R2 | 0.19 | −0.21 | −0.22 |
| best R1 (ARIMA / OU) | 0.15 | −0.05 | −0.10 |
| *z-rule 1.5 (unfiltered)* | *0.71* | *0.11* | *0.11* |
| *Copula MPI* | *0.68* | *0.48* | *0.48* |

### 3.3 Reading these results
- **RQ1, partly yes:** the learned models (Transformer, LSTM, GBM, TCN) beat the classical OU and ARIMA forecasts by a wide, highly significant margin.
- **RQ1, but mostly no:** none of them beats the trivial "no change" forecast. Their directional accuracy is a coin flip (49.7–50.0%), and every R²_OOS is negative.
- **RQ2, no:** filtering the z-rule with these forecasts makes it *worse*, even before costs (best gross 0.51 against 0.71 unfiltered). Trading the forecast directly (R1) loses money.
- The deep nets' 80% intervals cover only 74–78% of outcomes, so they are mildly over-confident.

**Why** is answered in §4.

---

## 4. Diagnosing the failure (answers RQ3)
Source: `results/20261124-1156_signal_diagnostics` (`scripts/05_signal_diagnostics.py`)

The diagnostic compares each model's median forecast with three model-free reversion signals on the test set:
- **−zroll20:** bet against the 20-day rolling z-score.
- **−z_formation:** bet against the z-score measured from the formation mean.
- **−dz:** bet against yesterday's move.

The measure is the information coefficient (IC): the Spearman rank correlation between the signal and the realised move.

### 4.1 Where is the signal?

| Signal | IC, h=1 | Dir. acc., h=1 | IC, h=5 | Dir. acc., h=5 |
|---|---|---|---|---|
| −zroll20 (rolling-window reversion) | **+0.021** | 0.508 | **+0.041** | 0.513 |
| −dz (one-day reversal) | +0.013 | 0.505 | +0.033 | 0.515 |
| −z_formation (reversion to formation mean) | −0.001 | 0.498 | +0.004 | 0.497 |
| Transformer forecast | +0.003 | 0.500 | +0.005 | 0.498 |
| LSTM forecast | +0.002 | 0.499 | +0.007 | 0.498 |
| GBM forecast | +0.001 | 0.500 | +0.005 | 0.500 |
| OU forecast | +0.000 | 0.497 | +0.007 | 0.498 |

The year-by-year IC of every learned model tracks the year-by-year IC of −z_formation almost exactly. The models learned the formation-anchored signal, and that signal is worthless out of sample.

### 4.2 Does the R2 filter pick good trades?
Take the days on which the z-rule wants to enter (|zroll20| > 1.5, 11,553 days at h=1). In 51.9% of them the spread actually reverts. Split by whether the forecast agrees with the trade:

| Forecaster (h=1) | Share of days it agrees | P(revert \| agrees) | P(revert \| disagrees) |
|---|---|---|---|
| LSTM | 67% | 0.512 | **0.531** |
| Transformer | 68% | 0.514 | **0.529** |
| GBM | 65% | 0.512 | **0.530** |
| OU | 66% | 0.509 | **0.537** |

The filter is **anti-informative**: the trades it rejects are *better* than the ones it keeps. That is exactly why R2 underperformed the plain z-rule.

### 4.3 The explanation
1. The `z` input is measured against the **formation-period** mean. In training, which is the same period, this mean is correct by construction: the pairs were selected *because* their spread reverted to it. The models therefore learn "a high z will come down".
2. In the test year the spread's level drifts, because cointegration weakens out of sample. That is a well-known fact about pairs trading, and our own selection used only past data. The formation mean becomes a **stale anchor**, so "high z" no longer predicts a fall.
3. The real, persistent signal is **local**: the spread tends to revert to its *recent* average (−zroll20) and partly reverses yesterday's move (−dz). These signals do not depend on a fixed level.
4. The models had the `zroll` and `dz` channels available but leaned on `z`, because in-sample `z` was the most predictive channel. This is a classic **distribution-shift** failure: the most useful feature in training is the least reliable one out of sample.
5. OU fails for the identical reason (§2.2, point 4), so this is not a deep-learning-specific problem. It is an **input-design** problem shared by every model anchored to the formation period.

---

## 5. Forecasting experiment 2 — "local" features (post-hoc ablation)
Sources: `results/20261124-1155_forecasting_h1_localfeat`, `results/20261124-1155_forecasting_h5_localfeat`, diagnostics `results/20261124-1303_signal_diagnostics`

Single change: the `z` channel becomes z minus its own trailing 60-day mean. Everything else is identical: models, seeds, rules, thresholds and costs. (ARIMA is omitted because it does not use the channels.)

> ⚠️ This variant was chosen after looking at test-period diagnostics. It is evidence about the mechanism; it is not a clean out-of-sample claim. See §7.

### 5.1 Forecast accuracy

| Model | h=1 RMSE | h=1 R²_OOS | h=1 Pinball | h=1 DM vs naive p | h=5 R²_OOS | h=5 DM vs naive p |
|---|---|---|---|---|---|---|
| Naive | 0.3338 | 0 | 0.0723 | — | 0 | — |
| LSTM | 0.3343 | −0.003 (was −0.041) | **0.0710** | **0.084 (n.s.)** | −0.015 (was −0.188) | 0.008 |
| Transformer | 0.3345 | −0.004 | **0.0705** | 0.013 | −0.018 | 6e-4 |
| TCN | 0.3353 | −0.009 | **0.0700** | 4e-6 | −0.026 | 0.002 |
| GBM | 0.3366 | −0.016 | **0.0706** | 1e-13 | −0.045 | 4e-8 |
| OU (unchanged) | 0.3677 | −0.213 | 0.0799 | <1e-85 | −0.969 | <1e-48 |

- **Point forecasts:** the LSTM is now statistically indistinguishable from "no change" at h = 1. The others are much closer but still slightly worse.
- **Quantile forecasts:** all four learned models now have *lower* pinball loss than naive. Their 10/50/90% forecasts beat the naive band, which means they predict the *spread of outcomes* better even where the median is not better.
- **Signal:** the IC rises to the level of the model-free signal at h=1 (LSTM 0.021, Transformer 0.019, against −zroll20 0.021), and slightly above it at h=5 (Transformer 0.046, LSTM/TCN 0.044, against 0.041).

### 5.2 The filter now works
Same check as §4.2, h=1, when the z-rule wants to enter:

| Forecaster | Share agreeing | P(revert \| agrees) | P(revert \| disagrees) |
|---|---|---|---|
| LSTM | 86% | **0.522** | 0.496 |
| Transformer | 78% | **0.525** | 0.497 |
| TCN | 74% | **0.522** | 0.508 |
| GBM | 69% | 0.518 | 0.520 (uninformative) |

### 5.3 Trading results (Sharpe)

| Strategy | h=1 @ 0 bp | h=1 @ 7 bp | h=5 @ 7 bp | Trades / pair-yr (h=1) |
|---|---|---|---|---|
| **Transformer \| R2** | 0.68 | **0.22** | 0.04 | 11.1 |
| LSTM \| R2 | 0.62 | 0.15 | **0.14** | 11.1 |
| TCN \| R2 | 0.62 | 0.15 | 0.06 | 11.4 |
| LSTM \| R1 | 0.43 | 0.11 | −0.07 | 8.9 |
| Transformer \| R1 | 0.57 | 0.00 | 0.12 | 15.5 |
| GBM \| R2 | 0.44 | −0.03 | 0.07 | 11.1 |
| *z-rule 1.5 (unfiltered)* | *0.71* | *0.11* | *0.11* | *16.0* |
| *Copula MPI* | *0.68* | ***0.48*** | ***0.48*** | *4.3* |

Year by year, h=1, Sharpe @ 7 bp:

| Year | Transformer\|R2 | LSTM\|R2 | z-rule 1.5 | Copula MPI | SPY |
|---|---|---|---|---|---|
| 2018 | −0.08 | −0.25 | −0.27 | −0.02 | −0.19 |
| 2019 | 1.17 | 1.54 | 1.29 | 1.39 | 2.24 |
| 2020 | −0.10 | −0.27 | −0.09 | 1.28 | 0.67 |
| 2021 | 0.29 | 0.15 | −0.75 | −1.16 | 2.01 |
| 2022 | 0.59 | 0.49 | 0.63 | 0.41 | −0.71 |
| 2023 | 0.08 | −0.09 | −0.18 | 0.58 | 1.86 |
| 2024 | 0.89 | 0.90 | 0.51 | 0.82 | 1.83 |
| 2025 | 0.49 | 0.50 | 0.34 | 0.26 | 0.98 |

### 5.4 Why the improvement happens
- With the stale anchor removed, the only level information left is local, so the models are forced onto the signal that actually persists.
- **Why the filter now helps:** the filter cuts trades from about 16 to about 11 per pair-year (−30%), and the trades it drops now have a below-average reversion rate. Gross Sharpe stays close to the z-rule's (0.68 against 0.71), but costs fall by about a third, so net Sharpe doubles (0.22 against 0.11).
- **2021:** the filtered rules avoid most of the z-rule's loss (−0.75 → +0.29), which is the clearest example of the filter avoiding bad trades.
- **Why copula-MPI still wins:** it trades about 4 times a year instead of about 11. At 7 bp, cutting turnover is worth more than a small improvement in prediction. A forecast filter that improves direction by 2–3 percentage points cannot overcome a rule that pays costs only a third as often.

---

## 6. Answers to the research questions

| RQ | Answer |
|---|---|
| **RQ1** — do ML/DL forecasters beat naive and classical models? | **Beat classical: yes, decisively** (DM p < 1e-30 against OU and ARIMA in every configuration). **Beat naive: no on point forecasts** (best case, LSTM with local features, is a statistical tie, p = 0.08); **yes on quantile forecasts** once inputs are local (pinball loss below naive for all four learned models). |
| **RQ2** — do forecasts improve trading after costs? | **With formation-anchored inputs: no**, the filter is harmful. **With local inputs: modestly**: Transformer- and LSTM-filtered z-rules double the z-rule's net Sharpe (0.22 / 0.15 against 0.11) by removing about 30% of trades. **None beats copula-MPI (0.48)**, and none of the differences is statistically significant (§7). |
| **RQ3** — why? | Spread predictability is tiny (IC ≈ 0.02–0.05) and **local**. Any model anchored to the formation-period level, whether OU, ARIMA or a deep net, learns a relationship that breaks out of sample. Input design (what the model is allowed to see) matters more than architecture (LSTM, TCN and Transformer are within a few hundredths of each other). Transaction costs, not forecast accuracy, are the binding constraint on profitability. |

---

## 7. Statistical caveats (must appear in the thesis)

1. **Sharpe uncertainty is large.** With 8 years of daily data, the standard error of an annual Sharpe is about 0.35. Not even copula-MPI's 0.48 is significantly different from zero (t ≈ 1.35), and the gap between 0.22 and 0.11 is far inside the noise. The forecasting conclusions are statistically strong, because they rest on about 39,500 test points. The trading conclusions are suggestive only.
2. **Post-hoc choice.** The local-feature variant was selected after looking at test-period diagnostics. Honest framing: the formation-feature experiment is the pre-registered test (negative result); the local-feature experiment is a mechanism check that supports the explanation. A clean confirmation would need a fresh hold-out, such as 2026 data or another market like the NIFTY 100.
3. **Multiple comparisons.** About 14 strategy variants per run, across several runs. The best one being positive is partly selection luck.
4. **Survivorship bias.** We use today's S&P 500 constituents.
5. **Cost model.** A flat 7 bp ignores short-borrow fees, market impact and the bid-ask spread on illiquid names. Results at 15 bp (in the sensitivity tables) are uniformly worse; only copula-MPI stays positive (0.24).
6. **Not yet tested:** a 1-day execution delay for the forecasting strategies (it has only been run for the baselines).

---

## 8. File map for these results

| Result | Folder (under `results/`) | Key tables |
|---|---|---|
| Pair selection | `20261124-1039_pair_selection` | `pairs_all.csv`, `selection_info.csv` |
| Baselines | `20261124-1041_baselines_corrected` | `full_period_metrics`, `yearly_metrics`, `pair_level_metrics`, `sensitivity_cost_delay`, `copula_family_fits` |
| Forecasting h=1, formation | `20261124-1045_forecasting_h1_main` | `forecast_metrics_overall`, `diebold_mariano`, `full_period_metrics`, `sensitivity_costs`, `predictions/` |
| Forecasting h=5, formation | `20261124-1045_forecasting_h5_ablation` | same |
| Diagnostics (formation) | `20261124-1156_signal_diagnostics` | `signal_ic_overall`, `signal_ic_by_year`, `r2_filter_conditional` |
| Forecasting h=1 / h=5, local | `20261124-1155_forecasting_h{1,5}_localfeat` | same as forecasting |
| Diagnostics (local) | `20261124-1303_signal_diagnostics` | same as diagnostics |
