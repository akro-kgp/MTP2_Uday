"""Performance and forecast-evaluation metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

ANN = 252


def perf(ret: pd.Series) -> dict:
    r = pd.Series(ret).fillna(0.0)
    eq = (1 + r).cumprod()
    n = len(r)
    total = float(eq.iloc[-1] - 1)
    ann = float(eq.iloc[-1] ** (ANN / n) - 1) if n else 0.0
    vol = float(r.std(ddof=1) * np.sqrt(ANN))
    sharpe = float(r.mean() / r.std(ddof=1) * np.sqrt(ANN)) if r.std() > 0 else 0.0
    down = r[r < 0]
    sortino = float(r.mean() / np.sqrt((down**2).mean()) * np.sqrt(ANN)) if len(down) else 0.0
    dd = float((eq / eq.cummax() - 1).min())
    calmar = ann / abs(dd) if dd < 0 else np.nan
    active = r[r != 0]
    hit = float((active > 0).mean()) if len(active) else np.nan
    # Lo (2002) iid standard error of the annualised Sharpe
    se = float(np.sqrt((1 + 0.5 * (sharpe / np.sqrt(ANN)) ** 2) / n) * np.sqrt(ANN)) if n else np.nan
    return {"total_return": total, "ann_return": ann, "ann_vol": vol, "sharpe": sharpe, "sharpe_se": se,
            "sortino": sortino, "max_drawdown": dd, "calmar": calmar, "daily_hit_rate": hit, "n_days": n}


def forecast_metrics(y: np.ndarray, yhat: np.ndarray) -> dict:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    e = y - yhat
    nz = y != 0
    return {
        "rmse": float(np.sqrt(np.mean(e**2))),
        "mae": float(np.mean(np.abs(e))),
        "dir_acc": float(np.mean(np.sign(yhat[nz]) == np.sign(y[nz]))),
        "r2_oos_vs_zero": float(1 - np.sum(e**2) / np.sum(y**2)),
        "n": int(len(y)),
    }


def pinball(y: np.ndarray, qpred: np.ndarray, quantiles: list[float]) -> float:
    y = np.asarray(y, float)[:, None]
    q = np.asarray(quantiles)[None, :]
    d = y - qpred
    return float(np.mean(np.maximum(q * d, (q - 1) * d)))


def coverage(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    return float(np.mean((y >= lo) & (y <= hi)))


def diebold_mariano(e1: np.ndarray, e2: np.ndarray, h: int = 1) -> tuple[float, float]:
    """HLN-corrected DM test on squared-error loss. Negative stat => model 1 more accurate."""
    d = np.asarray(e1, float) ** 2 - np.asarray(e2, float) ** 2
    n = len(d)
    dbar = d.mean()
    gamma0 = np.var(d, ddof=0)
    var = gamma0
    for k in range(1, h):
        var += 2 * np.cov(d[k:], d[:-k], ddof=0)[0, 1]
    if var <= 0:
        return 0.0, 1.0
    dm = dbar / np.sqrt(var / n)
    corr = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat = dm * corr
    p = 2 * stats.t.sf(abs(stat), df=n - 1)
    return float(stat), float(p)
