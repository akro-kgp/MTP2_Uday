"""Classical forecasters: naive, OU conditional expectation, ARIMA (per pair), gradient-boosted trees (pooled).

Each returns a DataFrame indexed by (pair, date) with columns q0.1, q0.5, q0.9 (forecast of z_{t+h} - z_t).
"""
from __future__ import annotations

import itertools
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from statsmodels.tsa.arima.model import ARIMA

from ..pairs import PairData
from ..stats import fit_ou_mle
from .dataset import flatten_tabular

QCOLS = ["q0.1", "q0.5", "q0.9"]
ZQ = stats.norm.ppf([0.1, 0.5, 0.9])


def _frame(pair: str, idx, mean, sd) -> pd.DataFrame:
    mean, sd = np.asarray(mean, float), np.broadcast_to(np.asarray(sd, float), np.shape(mean))
    out = pd.DataFrame({c: mean + z * sd for c, z in zip(QCOLS, ZQ)}, index=pd.MultiIndex.from_product([[pair], idx]))
    return out


def naive(pd_: PairData, dates, horizon: int, sd_ref: float) -> pd.DataFrame:
    return _frame(pd_.name, dates, np.zeros(len(dates)), sd_ref)


def ou_forecast(pd_: PairData, dates, horizon: int) -> pd.DataFrame:
    """E[z_{t+h}] - z_t = (mu_z - z_t)(1 - b^h); Var = s_eps^2 (1 - b^{2h}) / (1 - b^2)  (in z units)."""
    p = fit_ou_mle(pd_.z.loc[pd_.form_idx].values)
    zt = pd_.z.loc[dates].values
    b, h = p["b"], horizon
    mean = (p["mu"] - zt) * (1 - b**h)
    sd = p["sigma_eps"] * np.sqrt((1 - b ** (2 * h)) / (1 - b**2))
    return _frame(pd_.name, dates, mean, sd)


def arima_forecast(pd_: PairData, dates_by_split: dict, horizon: int) -> tuple[dict, dict]:
    """ARIMA(p,0,q)+const, p,q in {0,1,2}, AIC on formation; parameters frozen, filtered forward."""
    zf = pd_.z.loc[pd_.form_idx].reset_index(drop=True)
    best = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for p, q in itertools.product(range(3), range(3)):
            if p == q == 0:
                continue
            try:
                r = ARIMA(zf, order=(p, 0, q), trend="c").fit()
            except Exception:  # noqa: BLE001
                continue
            if best is None or r.aic < best.aic:
                best = r
        zall = pd_.z.reset_index(drop=True)
        full = best.apply(zall)
        sd = float(np.sqrt(best.params["sigma2"]))
        out = {}
        if horizon == 1:
            pred_next = full.predict()  # one-step-ahead: prediction of z_i given data < i
            nxt = pd.Series(np.r_[pred_next.values[1:], np.nan], index=pd_.z.index)  # E[z_{t+1} | <= t]
            for split, dates in dates_by_split.items():
                out[split] = _frame(pd_.name, dates, (nxt.loc[dates] - pd_.z.loc[dates]).values, sd)
        else:
            pos = {t: i for i, t in enumerate(pd_.z.index)}
            for split, dates in dates_by_split.items():
                means = []
                for t in dates:
                    i = pos[t]
                    fc = best.apply(zall.iloc[: i + 1]).forecast(horizon)
                    means.append(float(fc.iloc[-1]) - zall.iloc[i])
                out[split] = _frame(pd_.name, dates, means, sd * np.sqrt(horizon))
    info = {"pair": pd_.name, "order": best.model.order, "aic": float(best.aic)}
    return out, info


def gbm_forecast(Xtr, ytr, Xva, yva, X_by_split: dict, keys_by_split: dict, seed: int = 0) -> dict:
    """Pooled HistGradientBoosting quantile regressors on flattened lag features."""
    Ftr = flatten_tabular(Xtr)
    out = {s: {} for s in X_by_split}
    for q, col in zip([0.1, 0.5, 0.9], QCOLS):
        m = HistGradientBoostingRegressor(loss="quantile", quantile=q, max_iter=400, learning_rate=0.05,
                                          max_leaf_nodes=15, min_samples_leaf=50, l2_regularization=1.0,
                                          early_stopping=True, validation_fraction=0.15, n_iter_no_change=20,
                                          random_state=seed)
        m.fit(Ftr, ytr)
        for s, X in X_by_split.items():
            out[s][col] = m.predict(flatten_tabular(X))
    res = {}
    for s in X_by_split:
        idx = pd.MultiIndex.from_tuples(keys_by_split[s])
        df = pd.DataFrame(out[s], index=idx)[QCOLS]
        res[s] = df
    return res
