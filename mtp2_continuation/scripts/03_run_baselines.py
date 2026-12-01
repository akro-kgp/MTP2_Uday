"""Corrected BTP2 baselines under strict walk-forward evaluation (2018-2025).

Strategies: bollinger, zrule_1.5, ou, cointegration (rolling OLS + KPSS), copula_daily, copula_mpi.
Outputs a labelled run folder with tables, daily returns and figures.
"""
from __future__ import annotations

import pickle
import time
from collections import defaultdict

import pandas as pd

from mtp.backtest import pair_backtest, trade_stats
from mtp.config import PRICES_PARQUET, PROCESSED_DIR, Config, new_run_dir
from mtp.metrics import perf
from mtp.pairs import build_pair
from mtp.reporting import plot_drawdown, plot_equity, plot_yearly_bars, summarise
from mtp.selection import make_windows
from mtp.strategies import BASELINES


def main() -> None:
    cfg = Config()
    prices = pd.read_parquet(PRICES_PARQUET)
    pairs = pd.read_csv(PROCESSED_DIR / "pairs_all.csv")
    windows = {w.test_year: w for w in make_windows(cfg, prices.index)}
    run = new_run_dir("baselines_corrected", cfg,
                      "Corrected BTP2 strategies (Bollinger 2.0, z-rule 1.5, OU-MLE, rolling-OLS+KPSS cointegration, "
                      "copula conditional-prob + MPI), walk-forward 2018-2025, 7 bp costs, equal-weight top-20 pairs.")

    positions = {}  # (year, pair, strat) -> (pos, beta)
    pair_rows, copula_rows = [], []
    t0 = time.time()
    for y, grp in pairs.groupby("test_year"):
        w = windows[y]
        for _, row in grp.iterrows():
            pdat = build_pair(prices, w, row)
            for name, fn in BASELINES.items():
                pos, beta = fn(pdat, cfg)
                positions[(y, pdat.name, name)] = (pos, beta, pdat)
                if name == "copula_daily":
                    c = pos.attrs["copula"]
                    copula_rows.append({"year": y, "pair": pdat.name, "family": c["family"], "theta": c["theta"],
                                        "tau": c["tau"], **{f"aic_{k}": v for k, v in c["aic_table"].items()}})
        print(f"{y}: {len(grp)} pairs done ({time.time() - t0:.0f}s)", flush=True)

    def portfolio(cost_bps: float, delay: int, record: bool = False) -> pd.DataFrame:
        per_strat = defaultdict(list)
        for (y, pname, name), (pos, beta, pdat) in positions.items():
            bt = pair_backtest(pdat, pos, beta, cost_bps, delay)
            per_strat[name].append(bt["ret"].rename(f"{y}|{pname}"))
            if record:
                pair_rows.append({"year": y, "pair": pname, "strategy": name, **perf(bt["ret"]),
                                  **trade_stats(bt["pos"]), "turnover": bt["turnover"].sum(),
                                  "cost_paid": bt["cost"].sum()})
        out = {}
        for name, lst in per_strat.items():
            df = pd.concat(lst, axis=1)
            yr = df.index.year
            # equal capital across the pairs active in each test year
            out[name] = pd.concat([df.loc[yr == y].filter(like=f"{y}|").mean(axis=1) for y in sorted(set(yr))])
        return pd.DataFrame(out).sort_index()

    daily = portfolio(cfg.cost_bps, cfg.delay, record=True)
    spy = prices["SPY"].pct_change().reindex(daily.index).fillna(0.0)
    daily["SPY"] = spy
    daily.to_csv(run / "tables" / "daily_portfolio_returns.csv")
    full, yearly = summarise(daily)
    full.to_csv(run / "tables" / "full_period_metrics.csv")
    yearly.to_csv(run / "tables" / "yearly_metrics.csv", index=False)
    pd.DataFrame(pair_rows).to_csv(run / "tables" / "pair_level_metrics.csv", index=False)
    pd.DataFrame(copula_rows).to_csv(run / "tables" / "copula_family_fits.csv", index=False)

    # sensitivity: costs and execution delay
    sens = []
    for c in [0.0, 2.0, 7.0, 15.0]:
        for d in [0, 1]:
            dl = portfolio(c, d)
            for name in dl.columns:
                m = perf(dl[name])
                sens.append({"cost_bps": c, "delay": d, "strategy": name, "sharpe": m["sharpe"],
                             "ann_return": m["ann_return"], "max_drawdown": m["max_drawdown"]})
    pd.DataFrame(sens).to_csv(run / "tables" / "sensitivity_cost_delay.csv", index=False)

    strat_only = daily.drop(columns=["SPY"])
    plot_equity(daily, run / "figures" / "equity_baselines_vs_spy.png", "Corrected baselines vs SPY, 2018-2025 (net of 7 bp)")
    plot_equity(strat_only, run / "figures" / "equity_baselines_only.png", "Corrected baselines, 2018-2025 (net of 7 bp)")
    plot_drawdown(daily, run / "figures" / "drawdown_baselines.png", "Drawdowns, 2018-2025")
    plot_yearly_bars(yearly, "sharpe", run / "figures" / "yearly_sharpe.png", "Sharpe ratio by test year")
    plot_yearly_bars(yearly, "total_return", run / "figures" / "yearly_return.png", "Return by test year")
    with open(PROCESSED_DIR / "baseline_positions.pkl", "wb") as f:
        pickle.dump({k: (v[0], v[1]) for k, v in positions.items()}, f)

    print(run)
    print(full[["ann_return", "ann_vol", "sharpe", "max_drawdown", "calmar"]].round(3))


if __name__ == "__main__":
    main()
