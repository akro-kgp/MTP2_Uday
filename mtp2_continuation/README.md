# MTP — Deep Spread Forecasting for Pairs Trading (continuation of BTP2)

Explainers: [theory.md](theory.md) (methods for a novice) · [results.md](results.md) (compiled results + explanations)

Tracking docs: [plan.md](plan.md) · [progress.md](progress.md) · [memory.md](memory.md) · [bibliography.md](bibliography.md) · [prompt_history.md](prompt_history.md) · [results/INDEX.md](results/INDEX.md)

## Reproduce

```bash
PY=/c/Users/arkak/.venvs/mtp2/Scripts/python.exe
export PYTHONPATH=src
$PY scripts/01_download_data.py                 # Yahoo Finance adjusted closes -> data/processed/close_adj.parquet
$PY scripts/02_select_pairs.py                  # walk-forward pair selection -> data/processed/pairs_all.csv
$PY scripts/03_run_baselines.py                 # corrected BTP2 strategies
$PY scripts/04_run_forecasting.py --label forecasting_h1_main
$PY scripts/04_run_forecasting.py --horizon 5 --label forecasting_h5_ablation
```

## Code map (`src/mtp/`)

| Module | Contents |
|---|---|
| `config.py` | All parameters (one dataclass) + labelled run-folder creation |
| `selection.py` | Walk-forward windows, PCA-loading OPTICS clustering, EG/Hurst/half-life/crossing filters |
| `stats.py` | OLS hedge, EG p-value, Hurst, half-life, exact OU MLE, rolling OLS |
| `pairs.py` | `PairData`: spread, z-score, returns built from formation estimates only |
| `strategies.py` | Bollinger, z-rule, OU, rolling-OLS+KPSS cointegration, copula (daily & MPI) |
| `copulas.py` | Gaussian/Clayton/Gumbel/Frank: τ-inversion, log-density, h-functions, ECDF |
| `backtest.py` | Return-based two-leg backtest with turnover costs and execution delay |
| `metrics.py` | Sharpe/Sortino/DD/Calmar, forecast metrics, pinball, coverage, HLN-DM test |
| `forecasting/dataset.py` | Pooled supervised windows [N, 40, 6] with purged train/val split |
| `forecasting/classical.py` | Naive, OU conditional mean, ARIMA (frozen params), HGB quantile trees |
| `forecasting/deep.py` | LSTM, TCN, Transformer with monotone quantile head + early stopping |
| `forecasting/rules.py` | R1 forecast rule, R2 forecast-filtered mean reversion |
| `reporting.py` | Summary tables and figures |

Each run writes `results/<YYYYMMDD-HHMM>_<label>/{config.json, README.md, tables/, figures/, log.txt}`.
