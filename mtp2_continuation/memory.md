# memory.md — durable facts & decisions (read this first after a context reset)

## Who / what
- Student: final-year, Financial Engineering & Mathematical Finance, IIT Kharagpur. BTP2 supervisor: Prof. Arindam Banerjee.
- BTP2 repo: `../btp2/Pairs_trading_BTP2` (package `pairs_trading`, report PDF inside). Do NOT modify it.
- MTP = Direction A: deep-learning spread forecasting on top of a corrected BTP2 baseline. Thesis due ~2026-11-27.

## Environment
- Python venv: `C:\Users\arkak\.venvs\mtp2\Scripts\python.exe` (kept outside OneDrive on purpose). CPU-only torch. 16 cores.
- Stooq CSV endpoint is behind a JS proof-of-work bot check → do not use. Data source = yfinance.
- Run scripts from `mtp2_continuation/` with `PYTHONPATH=src`.

## BTP2 audit (why baseline was rebuilt)
- `strategies/copula.py`: ranks computed on full test window prices + `or sp < spread_mid` (whole-period median) → look-ahead, ~66% time in market; no copula family fitted.
- Bollinger and Cointegration classes are identical logic/params → identical results in report tables.
- `selected_pairs.csv` beta == backtest beta (0.13530158…) and backtest starts 2024-03-01 → selection + hedge ratio fitted on test data.
- Saved backtests had costs = 0. At 7 bp: Copula 32.4%→~21.7%, Bollinger 20.9%→~19.0%, OU 1.1%→~−1.3% (APO/BAC 2024).
- `pair_selector.py:44` clusters `scaled_df`, PCA output unused. OU uses OLS AR(1) not MLE.

## Key design decisions
- Walk-forward: test years 2018–2025, formation = previous 3 calendar years, validation = last 126 days of formation.
- Spread on log prices; z normalised by formation mean/std; top-20 pairs/window, ≤3 pairs per stock.
- Costs 7 bp per unit traded notional (5 bp commission + 2 bp slippage), gross exposure 1 per pair, equal-weight pairs.
- Sharpe reported without risk-free for the long-short (self-financing) strategies; noted in thesis.
- Forecast target Δz_{t+1}; pooled global model per window; quantile outputs {.1,.5,.9}.

## Results registry
- See `results/INDEX.md`. Headline numbers get copied into `progress.md`.

## Findings to remember (2026-11-24)
- Learned forecasters (h=1,5) beat OU/ARIMA (DM p<1e-30) but lose to zero-change naive; IC ≈ 0; trading filters don't beat plain z-rule.
- Cause: formation-anchored z feature → models revert to a stale mean. Only −zroll20 / −dz carry signal (IC 0.02–0.04).
- R2 filter anti-informative (agree → lower reversion probability).
- `--features local` ablation is post-hoc (chosen after seeing test diagnostics) → must be labelled as such in thesis.
- Local features (z − rolling-60 mean) fix it: h1 lstm ≈ naive (DM p=0.08), all DL pinball < naive, IC ≈ 0.02 (h1) / 0.045 (h5), R2 filter becomes informative; best net Sharpe transformer|R2 0.22 (h1) vs zrule 0.11, copula_mpi 0.48.
