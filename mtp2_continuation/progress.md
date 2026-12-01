# progress.md — running log (newest at bottom)

## Status board
| Step | Status |
|---|---|
| Folder + tracking docs | ✅ done |
| Python env (venv + torch CPU) | ✅ torch 2.15 CPU, yfinance 1.8 |
| Data download (yfinance) | ✅ 496 tickers, 2014-07-01 → 2025-12-30 |
| Corrected walk-forward baseline | ✅ |
| Baseline runs | ✅ `results/20261124-1041_baselines_corrected` |
| Forecasting models + rules | ✅ smoke test passed (`*_forecasting_h1_quick`) |
| Forecasting runs (formation-anchored features) | ✅ `*_forecasting_h1_main`, `*_forecasting_h5_ablation` |
| Signal diagnostics | ✅ `*_signal_diagnostics` (scripts/05) |
| Local-feature ablation (h1, h5) | ✅ `20261124-1155_forecasting_h{1,5}_localfeat` + diagnostics `20261124-1303_signal_diagnostics` |
| theory.md + results.md (explainers) | ✅ |
| Figures + summary report script | ⏳ next |
| Thesis writing | ⏳ |

## Log
### 2026-11-24
- Created `mtp2_continuation/` folder structure; copied S&P 500 universe snapshot (503 rows) from BTP2.
- Wrote plan.md, memory.md, prompt_history.md, bibliography.md, progress.md.
- Found Stooq now blocks scripted downloads (JS proof-of-work page) → switched to yfinance.
- Started venv build at `C:\Users\arkak\.venvs\mtp2`.
- Data: 496/505 tickers downloaded (missing AVB, BK, CTRA, EA, EQR, HOLX, KVUE, PSKY, WBD — Yahoo returned nothing).
- Pair selection (`results/*_pair_selection`): per window ~455–486 assets, PCA k=52–117 comps for 80% var, 22–35 OPTICS clusters, 187–372 candidates, 18–46 pass filters → 18–20 selected/yr (158 pair-years).
- **Baselines (walk-forward 2018–2025, 7 bp, equal-weight)** — full-period Sharpe: bollinger 0.04, zrule_1.5 0.11, ou −0.12, cointegration −0.07, copula_daily −0.96, **copula_mpi 0.48** (ann 1.3%, MDD −4.8%); SPY 0.79.
  - Zero-cost Sharpe: bollinger 0.47, zrule 0.71, coint 0.51, copula_daily 0.65, copula_mpi 0.68 → costs destroy the high-turnover rules.
  - OU: ~1.4 trades/pair-yr, 121-day holds → static formation mean goes stale out of sample.
  - Copula family by AIC: Gaussian 111, Gumbel 34, Frank 11, Clayton 2.
  - Thesis message: honest baseline ≈ break-even, unlike BTP2's +20–30% (look-ahead + no costs).
- Forecasting code written (dataset/classical/deep/rules + `scripts/04_run_forecasting.py`). Pooled window sizes: train ≈11.8k, val 2.5k, test ≈5k samples of [40 days × 6 channels].
- Smoke test (2022 only, 3 epochs — not citable): every model had R²_OOS < 0 vs zero-change; OU worst (stale formation mean); directional accuracy ≈ 51–52%.
- Launched full runs in background: `forecasting_h1_main` (8 windows × 7 models, 3 seeds per DL model) and `forecasting_h5_ablation`.

### 2026-11-24 (afternoon) — forecasting results
- **h=1 main** (`results/20261124-1045_forecasting_h1_main`), pooled test n≈39.5k:
  - RMSE: naive 0.334 < transformer 0.340 ≈ lstm 0.341 < gbm 0.344 < tcn 0.347 < arima 0.361 < ou 0.368. R²_OOS vs zero-change all negative (DL −0.04, OU −0.21).
  - HLN-DM (all years): every DL/GBM model beats OU and ARIMA (p<1e-50), but naive (zero change) beats every model (p<1e-37).
  - Directional accuracy ≈ 0.50 for all models; 80% interval coverage 0.74–0.80 (DL slightly under-covers).
  - Trading, Sharpe @7 bp: gbm|R2 0.06, transformer|R2 0.01, others negative; every R1 negative (gbm|R1 −0.51). References: copula_mpi 0.48, zrule_1.5 0.11.
  - Gross (0 bp): best R2 gbm 0.51, transformer 0.44 — all below unfiltered zrule_1.5 0.71 → the forecast filter removes good trades.
- **h=5 ablation** (`*_forecasting_h5_ablation`): same picture. RMSE naive 0.711 < lstm 0.775 < transformer 0.792 < … < ou 0.998; all R1/R2 Sharpe @7 bp negative (−0.10 … −0.26); best gross R2 tcn/gbm 0.28.
- **Signal diagnostics** (`results/20261124-1156_signal_diagnostics`, `scripts/05_signal_diagnostics.py`):
  - Model-free −zroll20 has the only real signal: IC +0.021 (h1) / +0.041 (h5), dir-acc 0.508 / 0.513; −dz IC 0.013 / 0.033.
  - Formation-anchored −z has IC ≈ 0; every learned forecaster has IC 0.000–0.007 and per-year IC that tracks −z → models learned "revert to the formation mean", which goes stale out of sample.
  - R2 filter is **anti-informative**: given |zroll20|>1.5, P(revert | forecast agrees) ≈ 0.512 < P(revert | disagrees) ≈ 0.53 (h1); 0.528 vs 0.545 (h5).
  - Thesis message: under a strict protocol, deep forecasters beat parametric OU/ARIMA but not a random walk; the failure comes from non-stationary anchoring of the inputs, not from model capacity.
- Diagnostic-driven ablation (**post-hoc, report as such**): `--features local` replaces z by z − rolling-60 mean(z). Running h1 + h5 (models naive, ou, gbm, lstm, tcn, transformer).
- **h=5 local-feature ablation** (`results/20261124-1155_forecasting_h5_localfeat`, post-hoc):
  - RMSE naive 0.711 < lstm 0.717 < transformer 0.718 < tcn 0.721 < gbm 0.727 ≪ ou 0.998. R²_OOS: lstm −0.015 (was −0.19 with formation features), dir-acc 0.51 (was 0.50).
  - DM vs naive: gap narrowed (lstm p=0.008, tcn 0.002, transformer 6e-4) but naive still significantly better; vs OU all p<1e-47.
  - Sharpe @7 bp: **lstm|R2 0.14**, transformer|R1 0.12 > zrule_1.5 0.11; gbm|R2 0.07; copula_mpi 0.48 still best. Gross R2: lstm 0.59, gbm 0.54, tcn 0.53 (formation features: 0.20–0.28) — still < zrule 0.71.
- **h=1 local-feature ablation** (`results/20261124-1155_forecasting_h1_localfeat`, post-hoc):
  - RMSE naive 0.3338 ≈ lstm 0.3343 ≈ transformer 0.3345 < tcn 0.3353 < gbm 0.3366 ≪ ou 0.3677. R²_OOS lstm −0.003 (was −0.04).
  - DM vs naive: **lstm no longer significantly worse (p=0.084)**; transformer p=0.013, tcn 4e-6, gbm 1e-13. Every model ≫ OU (p<1e-79).
  - Pinball loss: all learned models **beat naive** (tcn 0.0700, transformer 0.0705, gbm 0.0706, lstm 0.0710 vs naive 0.0723) → the quantile forecasts carry information.
  - Sharpe @7 bp: **transformer|R2 0.22**, lstm|R2 0.15, tcn|R2 0.15, lstm|R1 0.11 vs zrule_1.5 0.11; copula_mpi 0.48 remains best. Gross: transformer|R2 0.68 ≈ zrule 0.71.
- **Diagnostics on local runs** (`results/20261124-1303_signal_diagnostics`):
  - IC h1: lstm 0.021, transformer 0.019 (≈ −zroll20 0.021; formation features gave 0.002). IC h5: transformer 0.046, lstm/tcn 0.044 > −zroll20 0.041.
  - R2 filter is now **informative** for DL: given |zroll20|>1.5, P(revert|agree) vs P(revert|disagree) = lstm 0.522 vs 0.496, transformer 0.525 vs 0.497 (h1); tcn 0.536 vs 0.520 (h5). GBM/OU still uninformative.
- Wrote `theory.md` (novice-level: problem, BTP2 audit, protocol, every rule/model/metric, glossary) and `results.md` (all results compiled with explanations, RQ answers, statistical caveats, file map). Verified: 92% of selected pairs share a GICS sector.
