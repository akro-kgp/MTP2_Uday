"""Signal diagnostics: why do the forecasts not help trading?

For each forecasting run given on the command line, rebuilds the test-set features and compares the forecasters'
median forecasts with simple model-free reversion signals (-zroll20, -z, -dz):
  * directional accuracy and Spearman information coefficient (IC), overall and per test year
  * forecast bias (mean forecast - mean realised change)
  * R2 filter check: among days with |zroll20| > 1.5, does agreement between the forecast and the reversion
    direction raise the probability that the spread actually reverts?

Usage:
  PYTHONPATH=src python scripts/05_signal_diagnostics.py <run_folder> [<run_folder> ...]
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from mtp.config import PRICES_PARQUET, PROCESSED_DIR, RESULTS_DIR, Config, new_run_dir
from mtp.forecasting.dataset import pair_features
from mtp.pairs import build_pair
from mtp.selection import make_windows

SIMPLE = {"-zroll20": "zroll", "-z_formation": "z", "-dz": "dz"}


def test_frame(cfg: Config, prices: pd.DataFrame, pairs: pd.DataFrame, horizon: int) -> pd.DataFrame:
    spy = prices["SPY"].pct_change()
    windows = {w.test_year: w for w in make_windows(cfg, prices.index)}
    rows = []
    for y, g in pairs.groupby("test_year"):
        for _, r in g.iterrows():
            p = build_pair(prices, windows[y], r)
            s = pair_features(p, spy, horizon, cfg.lookback, cfg.val_days)  # formation-anchored z for the simple signals
            f = s.feats.loc[s.test_t].copy()
            f["y"] = s.target.loc[s.test_t]
            f["pair"], f["year"] = p.name, y
            rows.append(f)
    return pd.concat(rows).rename_axis("date").reset_index().dropna(subset=["y"])


def ic(a: pd.Series, b: pd.Series) -> float:
    return float(a.corr(b, method="spearman"))


def main() -> None:
    runs = sys.argv[1:]
    cfg = Config()
    prices = pd.read_parquet(PRICES_PARQUET)
    pairs = pd.read_csv(PROCESSED_DIR / "pairs_all.csv")
    out = new_run_dir("signal_diagnostics", cfg,
                      "Directional accuracy / Spearman IC of forecasters vs model-free reversion signals, forecast bias, "
                      f"and R2-filter conditional reversion rates. Source runs: {', '.join(runs)}.")
    T = out / "tables"
    ic_rows, year_rows, filt_rows = [], [], []
    for run in runs:
        cfg_run = pd.read_json(RESULTS_DIR / run / "config.json", typ="series")
        h = int(cfg_run["horizon"])
        D = test_frame(cfg, prices, pairs, h)
        P = pd.read_parquet(RESULTS_DIR / run / "predictions" / "test_predictions.parquet")
        models = [m for m in P.model.unique() if m != "naive"]
        for m in models:
            q = P[P.model == m][["pair", "date", "q0.5"]].rename(columns={"q0.5": m})
            D = D.merge(q, on=["pair", "date"], how="left")
        D = D[D.y != 0]
        signals = {k: -D[c] for k, c in SIMPLE.items()} | {m: D[m] for m in models}
        for name, sig in signals.items():
            ok = sig.notna()
            ic_rows.append({"run": run, "horizon": h, "signal": name,
                            "dir_acc": float((np.sign(sig[ok]) == np.sign(D.y[ok])).mean()),
                            "ic": ic(sig[ok], D.y[ok]),
                            "bias": float(sig[ok].mean() - D.y[ok].mean()) if name in models else np.nan,
                            "n": int(ok.sum())})
            for y, idx in D.groupby("year").groups.items():
                year_rows.append({"run": run, "horizon": h, "signal": name, "year": y, "ic": ic(sig.loc[idx], D.y.loc[idx])})
        ext = D[D.zroll.abs() > cfg.zrule_entry]
        rev = np.sign(-ext.zroll) == np.sign(ext.y)
        for m in models:
            agree = np.sign(ext[m]) == np.sign(-ext.zroll)
            filt_rows.append({"run": run, "horizon": h, "model": m, "n_extreme": len(ext),
                              "p_revert_all": float(rev.mean()), "share_agree": float(agree.mean()),
                              "p_revert_agree": float(rev[agree].mean()), "p_revert_disagree": float(rev[~agree].mean())})
        print(f"{run}: done (h={h}, n={len(D)})")
    ic_df = pd.DataFrame(ic_rows)
    yr = pd.DataFrame(year_rows).pivot_table(index=["run", "horizon", "signal"], columns="year", values="ic").reset_index()
    filt = pd.DataFrame(filt_rows)
    ic_df.to_csv(T / "signal_ic_overall.csv", index=False)
    yr.to_csv(T / "signal_ic_by_year.csv", index=False)
    filt.to_csv(T / "r2_filter_conditional.csv", index=False)
    pd.set_option("display.width", 200)
    print(ic_df.round(4).to_string(index=False))
    print(filt.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
