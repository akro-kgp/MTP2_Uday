"""Direction A: spread forecasting (naive, OU, ARIMA, GBM, LSTM, TCN, Transformer) + forecast-based trading rules.

Usage:
  python scripts/04_run_forecasting.py --label forecasting_h1
  python scripts/04_run_forecasting.py --horizon 5 --label forecasting_h5
  python scripts/04_run_forecasting.py --quick            # 1 window, 1 seed, 3 epochs (smoke test)
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import torch

from mtp.backtest import pair_backtest, trade_stats
from mtp.config import PRICES_PARQUET, PROCESSED_DIR, Config, new_run_dir
from mtp.forecasting import classical, deep
from mtp.forecasting.classical import QCOLS
from mtp.forecasting.dataset import pair_features, to_arrays
from mtp.forecasting.rules import rule_filtered_reversion, rule_forecast, thresholds
from mtp.metrics import coverage, diebold_mariano, forecast_metrics, perf, pinball
from mtp.pairs import build_pair
from mtp.reporting import plot_drawdown, plot_equity, plot_yearly_bars, summarise
from mtp.selection import make_windows
from mtp.strategies import copula_mpi, rolling_z, zrule

DEEP = ["lstm", "tcn", "transformer"]
ALL_MODELS = ["naive", "ou", "arima", "gbm"] + DEEP


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=1)
    ap.add_argument("--label", default=None)
    ap.add_argument("--models", default=",".join(ALL_MODELS))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--features", default="formation", choices=["formation", "local"])
    args = ap.parse_args()

    cfg = Config(horizon=args.horizon, features=args.features)
    models = args.models.split(",")
    if args.quick:
        cfg.test_years, cfg.seeds, cfg.epochs = [2022], [0], 3
    torch.set_num_threads(8)
    label = args.label or (f"forecasting_h{cfg.horizon}" + ("_quick" if args.quick else ""))
    run = new_run_dir(label, cfg, f"Spread forecasting h={cfg.horizon}: {', '.join(models)}; rules R1 (forecast) and R2 "
                      f"(forecast-filtered z 1.5/0.5); walk-forward {cfg.test_years[0]}-{cfg.test_years[-1]}, 7 bp; "
                      f"DL = seed-ensemble of {len(cfg.seeds)} seeds, pooled per window; features={cfg.features}.")
    (run / "predictions").mkdir(exist_ok=True)
    logf = open(run / "log.txt", "w", encoding="utf-8")

    def log(msg: str) -> None:
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    prices = pd.read_parquet(PRICES_PARQUET)
    spy_ret = prices["SPY"].pct_change()
    pairs = pd.read_csv(PROCESSED_DIR / "pairs_all.csv")
    windows = {w.test_year: w for w in make_windows(cfg, prices.index)}

    pair_ret = defaultdict(list)  # strategy -> list of Series (named year|pair)
    fc_rows, seed_rows, dm_rows, train_rows, trade_rows, arima_rows = [], [], [], [], [], []
    all_test_preds = []
    T0 = time.time()

    for y in cfg.test_years:
        w = windows[y]
        grp = pairs[pairs.test_year == y]
        pdats = [build_pair(prices, w, r) for _, r in grp.iterrows()]
        samples = [pair_features(p, spy_ret, cfg.horizon, cfg.lookback, cfg.val_days, cfg.features, cfg.local_window) for p in pdats]
        Xtr, ytr, _ = to_arrays(samples, "train", cfg.lookback)
        Xva, yva, kva = to_arrays(samples, "val", cfg.lookback)
        Xte, _, kte = to_arrays(samples, "test", cfg.lookback, with_target=False)
        log(f"== {y}: {len(pdats)} pairs | train {Xtr.shape} val {Xva.shape} test {Xte.shape} | {time.time() - T0:.0f}s")
        idx_va, idx_te = pd.MultiIndex.from_tuples(kva), pd.MultiIndex.from_tuples(kte)
        y_true_te = pd.Series([s.target.get(t, np.nan) for s in samples for t in s.test_t],
                              index=pd.MultiIndex.from_tuples([(s.pair, t) for s in samples for t in s.test_t]))
        preds: dict[str, dict[str, pd.DataFrame]] = {}
        sd_ref = float(ytr.std())

        # ---- classical per-pair models
        if "naive" in models:
            preds["naive"] = {s: pd.concat([classical.naive(p, getattr(smp, f"{s}_t"), cfg.horizon, sd_ref)
                                            for p, smp in zip(pdats, samples)]) for s in ["val", "test"]}
        if "ou" in models:
            preds["ou"] = {s: pd.concat([classical.ou_forecast(p, getattr(smp, f"{s}_t"), cfg.horizon)
                                         for p, smp in zip(pdats, samples)]) for s in ["val", "test"]}
        if "arima" in models:
            parts = {"val": [], "test": []}
            for p, smp in zip(pdats, samples):
                out, info = classical.arima_forecast(p, {"val": smp.val_t, "test": smp.test_t}, cfg.horizon)
                arima_rows.append({"year": y, **info})
                for s in parts:
                    parts[s].append(out[s])
            preds["arima"] = {s: pd.concat(v) for s, v in parts.items()}
            log(f"   arima done ({time.time() - T0:.0f}s)")
        if "gbm" in models:
            g = classical.gbm_forecast(Xtr, ytr, Xva, yva, {"val": Xva, "test": Xte}, {"val": kva, "test": kte})
            preds["gbm"] = g
            log(f"   gbm done ({time.time() - T0:.0f}s)")

        # ---- deep models (seed ensembles)
        for arch in [m for m in models if m in DEEP]:
            va_list, te_list = [], []
            for seed in cfg.seeds:
                model, ys, tinfo = deep.train_model(arch, Xtr, ytr, Xva, yva, cfg, seed, log)
                train_rows.append({"year": y, "model": arch, "seed": seed, **tinfo})
                pva = deep.predict(model, ys, Xva)
                pte = deep.predict(model, ys, Xte)
                va_list.append(pva)
                te_list.append(pte)
                te_df = pd.DataFrame(pte, index=idx_te, columns=QCOLS)
                yy = y_true_te.reindex(te_df.index)
                ok = yy.notna().values
                seed_rows.append({"year": y, "model": arch, "seed": seed,
                                  **forecast_metrics(yy.values[ok], te_df["q0.5"].values[ok])})
            preds[arch] = {"val": pd.DataFrame(np.mean(va_list, 0), index=idx_va, columns=QCOLS),
                           "test": pd.DataFrame(np.mean(te_list, 0), index=idx_te, columns=QCOLS)}

        # ---- forecast evaluation (test, where target exists)
        errs = {}
        for m, d in preds.items():
            te = d["test"]
            yy = y_true_te.reindex(te.index)
            ok = yy.notna().values
            yv, q = yy.values[ok], te[QCOLS].values[ok]
            errs[m] = yv - q[:, 1]
            fc_rows.append({"year": y, "model": m, **forecast_metrics(yv, q[:, 1]),
                            "pinball": pinball(yv, q, cfg.quantiles), "coverage80": coverage(yv, q[:, 0], q[:, 2])})
            out = te.copy()
            out["y"] = yy.values
            out["model"] = m
            all_test_preds.append(out.reset_index(names=["pair", "date"]).assign(year=y))
        for m in errs:
            for ref in ["ou", "naive"]:
                if ref in errs and m != ref:
                    st, pv = diebold_mariano(errs[m], errs[ref], cfg.horizon)
                    dm_rows.append({"year": y, "model": m, "vs": ref, "dm_stat": st, "p_value": pv})

        # ---- trading
        for m, d in preds.items():
            thr = thresholds(d["val"]["q0.5"], cfg.r1_q)
            te = d["test"]["q0.5"]
            for p in pdats:
                f = te.loc[p.name].reindex(p.test_idx).values
                zr = rolling_z(p.spread, cfg.boll_window).loc[p.test_idx].values
                for rule, pos in [("R1", rule_forecast(f, thr)), ("R2", rule_filtered_reversion(f, zr, thr, cfg.zrule_entry, cfg.boll_exit))]:
                    s = pd.Series(pos, index=p.test_idx)
                    bt = pair_backtest(p, s, p.beta, cfg.cost_bps, cfg.delay)
                    name = f"{m}|{rule}"
                    pair_ret[name].append(bt["ret"].rename(f"{y}|{p.name}"))
                    pair_ret.setdefault("_pos_" + name, []).append(s.rename(f"{y}|{p.name}"))
                    trade_rows.append({"year": y, "pair": p.name, "strategy": name, **trade_stats(bt["pos"]),
                                       "cost_paid": bt["cost"].sum(), "total_return": float((1 + bt["ret"]).prod() - 1)})
        for p in pdats:  # reference baselines on the same pairs
            for name, fn in [("zrule_1.5", zrule), ("copula_mpi", copula_mpi)]:
                pos, beta = fn(p, cfg)
                bt = pair_backtest(p, pos, beta, cfg.cost_bps, cfg.delay)
                pair_ret[name].append(bt["ret"].rename(f"{y}|{p.name}"))
                pair_ret.setdefault("_pos_" + name, []).append(pos.rename(f"{y}|{p.name}"))
        log(f"   {y} complete ({time.time() - T0:.0f}s)")

    # ---- save forecast tables
    T = run / "tables"
    fc = pd.DataFrame(fc_rows)
    fc.to_csv(T / "forecast_metrics_by_year.csv", index=False)
    preds_all = pd.concat(all_test_preds, ignore_index=True)
    preds_all.to_parquet(run / "predictions" / "test_predictions.parquet")
    overall = []
    ou_err = None
    pooled = {}
    for m, g in preds_all.dropna(subset=["y"]).groupby("model"):
        q = g[QCOLS].values
        pooled[m] = g.sort_values(["year", "pair", "date"])
        overall.append({"model": m, **forecast_metrics(g["y"].values, q[:, 1]),
                        "pinball": pinball(g["y"].values, q, cfg.quantiles), "coverage80": coverage(g["y"].values, q[:, 0], q[:, 2])})
    for m in pooled:
        for ref in ["ou", "naive"]:
            if ref in pooled and m != ref:
                e1 = pooled[m]["y"].values - pooled[m]["q0.5"].values
                e2 = pooled[ref]["y"].values - pooled[ref]["q0.5"].values
                st, pv = diebold_mariano(e1, e2, cfg.horizon)
                dm_rows.append({"year": "all", "model": m, "vs": ref, "dm_stat": st, "p_value": pv})
    pd.DataFrame(overall).sort_values("rmse").to_csv(T / "forecast_metrics_overall.csv", index=False)
    pd.DataFrame(dm_rows).to_csv(T / "diebold_mariano.csv", index=False)
    pd.DataFrame(seed_rows).to_csv(T / "deep_seed_metrics.csv", index=False)
    pd.DataFrame(train_rows).to_csv(T / "deep_training_log.csv", index=False)
    pd.DataFrame(arima_rows).to_csv(T / "arima_orders.csv", index=False)
    pd.DataFrame(trade_rows).to_csv(T / "trade_stats_pair_level.csv", index=False)

    # ---- portfolio construction
    def build_daily(cost_bps: float | None = None) -> pd.DataFrame:
        out = {}
        for name, lst in pair_ret.items():
            if name.startswith("_pos_"):
                continue
            df = pd.concat(lst, axis=1)
            yr = df.index.year
            out[name] = pd.concat([df.loc[yr == yy].filter(like=f"{yy}|").mean(axis=1) for yy in sorted(set(yr))])
        return pd.DataFrame(out).sort_index()

    daily = build_daily()
    daily["SPY"] = spy_ret.reindex(daily.index).fillna(0.0)
    daily.to_csv(T / "daily_portfolio_returns.csv")
    full, yearly = summarise(daily)
    full.sort_values("sharpe", ascending=False).to_csv(T / "full_period_metrics.csv")
    yearly.to_csv(T / "yearly_metrics.csv", index=False)

    # cost sensitivity from stored positions (gross & cost re-derived)
    sens = []
    cache = {}
    for y in cfg.test_years:
        w = windows[y]
        for _, r in pairs[pairs.test_year == y].iterrows():
            cache[f"{y}|{r.a}/{r.b}"] = build_pair(prices, w, r)
    for c in [0.0, 2.0, 7.0, 15.0]:
        for name, lst in pair_ret.items():
            if not name.startswith("_pos_"):
                continue
            strat = name[5:]
            rets = []
            for s in lst:
                p = cache[s.name]
                beta = p.beta
                if strat == "copula_mpi" or strat == "zrule_1.5":
                    beta = p.beta
                rets.append(pair_backtest(p, s, beta, c, cfg.delay)["ret"].rename(s.name))
            df = pd.concat(rets, axis=1)
            yr = df.index.year
            port = pd.concat([df.loc[yr == yy].filter(like=f"{yy}|").mean(axis=1) for yy in sorted(set(yr))])
            mm = perf(port)
            sens.append({"cost_bps": c, "strategy": strat, "sharpe": mm["sharpe"], "ann_return": mm["ann_return"],
                         "max_drawdown": mm["max_drawdown"]})
    pd.DataFrame(sens).to_csv(T / "sensitivity_costs.csv", index=False)

    # ---- figures
    F = run / "figures"
    r1 = [c for c in daily.columns if c.endswith("|R1")]
    r2 = [c for c in daily.columns if c.endswith("|R2")]
    plot_equity(daily[r1 + ["copula_mpi"]], F / "equity_R1_forecast_rule.png", f"R1 forecast rule (h={cfg.horizon}), net of 7 bp")
    plot_equity(daily[r2 + ["zrule_1.5", "copula_mpi"]], F / "equity_R2_filtered_reversion.png",
                f"R2 forecast-filtered mean reversion vs unfiltered z-rule (h={cfg.horizon}), net of 7 bp")
    plot_drawdown(daily[r2 + ["zrule_1.5"]], F / "drawdown_R2.png", "Drawdowns, R2 vs z-rule")
    plot_yearly_bars(yearly[yearly.strategy.isin(r2 + ["zrule_1.5"])], "sharpe", F / "yearly_sharpe_R2.png", "Sharpe by year: R2 vs z-rule")
    plot_yearly_bars(yearly[yearly.strategy.isin(r1)], "sharpe", F / "yearly_sharpe_R1.png", "Sharpe by year: R1")
    _forecast_figures(fc, pd.DataFrame(overall), F)

    (run / "summary.json").write_text(json.dumps({
        "forecast_overall": pd.DataFrame(overall).set_index("model").round(5).to_dict(orient="index"),
        "trading_full_period": full[["ann_return", "sharpe", "max_drawdown"]].round(4).to_dict(orient="index"),
        "runtime_sec": round(time.time() - T0)}, indent=2, default=str))
    log(f"DONE in {time.time() - T0:.0f}s -> {run}")
    log(pd.DataFrame(overall).sort_values("rmse").round(4).to_string())
    log(full[["ann_return", "ann_vol", "sharpe", "max_drawdown"]].sort_values("sharpe", ascending=False).round(3).to_string())


def _forecast_figures(fc: pd.DataFrame, overall: pd.DataFrame, F) -> None:
    import matplotlib.pyplot as plt

    from mtp.reporting import PALETTE

    for metric in ["dir_acc", "rmse"]:
        piv = fc.pivot(index="year", columns="model", values=metric)
        fig, ax = plt.subplots(figsize=(11, 4.8))
        piv.plot(kind="bar", ax=ax, width=0.85, color=PALETTE[: piv.shape[1]])
        if metric == "dir_acc":
            ax.axhline(0.5, color="black", lw=0.8, ls="--")
            ax.set_ylim(0.4, max(0.7, float(piv.max().max()) + 0.02))
        ax.set_title(f"Out-of-sample {metric} by year and model")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(ncol=4, fontsize=8)
        fig.tight_layout()
        fig.savefig(F / f"forecast_{metric}_by_year.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
