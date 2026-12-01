"""Baseline pair-trading strategies (corrected versions of the BTP2 strategies).

Every strategy returns (pos, beta) over the TEST index:
    pos  : Series in {-1, 0, +1}, decided with information up to close t
    beta : float or Series (hedge ratio used for leg sizing)
All parameters are estimated on the formation window or on past-only rolling windows.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import kpss

from . import copulas
from .config import Config
from .pairs import PairData
from .stats import fit_ou_mle, rolling_ols


def band_machine(z: np.ndarray, entry: float, exit_: float, allow: np.ndarray | None = None) -> np.ndarray:
    """Classic mean-reversion state machine: short when z>entry, long when z<-entry, flat when |z|<exit."""
    pos = np.zeros(len(z))
    p = 0.0
    for i, zi in enumerate(z):
        if allow is not None and not allow[i]:
            p = 0.0
        elif np.isnan(zi):
            pass
        elif p == 0.0:
            if zi > entry:
                p = -1.0
            elif zi < -entry:
                p = 1.0
        elif (p > 0 and zi > -exit_) or (p < 0 and zi < exit_):
            p = 0.0
        pos[i] = p
    return pos


def rolling_z(s: pd.Series, window: int) -> pd.Series:
    return (s - s.rolling(window).mean()) / s.rolling(window).std(ddof=0)


def bollinger(pd_: PairData, cfg: Config, entry: float | None = None):
    z = rolling_z(pd_.spread, cfg.boll_window).loc[pd_.test_idx].values
    pos = band_machine(z, entry or cfg.boll_entry, cfg.boll_exit)
    return pd.Series(pos, index=pd_.test_idx), pd_.beta


def zrule(pd_: PairData, cfg: Config):
    return bollinger(pd_, cfg, entry=cfg.zrule_entry)


def ou(pd_: PairData, cfg: Config):
    p = fit_ou_mle(pd_.spread.loc[pd_.form_idx].values)
    s = ((pd_.spread - p["mu"]) / p["sigma_eq"]).loc[pd_.test_idx].values
    pos = band_machine(s, cfg.ou_entry, cfg.ou_exit)
    return pd.Series(pos, index=pd_.test_idx), pd_.beta


def cointegration(pd_: PairData, cfg: Config):
    """Rolling past-only OLS hedge ratio + KPSS stationarity guard (BTP2 report, Sec. 4.4)."""
    w = cfg.coint_window
    alpha, beta, rsd = rolling_ols(pd_.la, pd_.lb, w)
    resid = pd_.la - alpha - beta * pd_.lb
    z = (resid / rsd).loc[pd_.test_idx].values
    la, lb = pd_.la.values, pd_.lb.values
    pos_in_span = {t: i for i, t in enumerate(pd_.la.index)}
    allow = np.ones(len(pd_.test_idx), bool)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for k, t in enumerate(pd_.test_idx):
            i = pos_in_span[t]
            a_t, b_t = alpha.iloc[i], beta.iloc[i]
            e = la[i - w + 1 : i + 1] - a_t - b_t * lb[i - w + 1 : i + 1]
            try:
                pval = kpss(e, regression="c", nlags="auto")[1]
            except Exception:  # noqa: BLE001
                pval = 1.0
            allow[k] = pval >= cfg.kpss_alpha
    pos = band_machine(z, cfg.coint_entry, cfg.coint_exit, allow)
    b_series = beta.loc[pd_.test_idx].clip(lower=0.05)
    return pd.Series(pos, index=pd_.test_idx), b_series


def _copula_inputs(pd_: PairData):
    lra, lrb = np.log1p(pd_.ra), np.log1p(pd_.rb)
    fa, fb = lra.loc[pd_.form_idx].values[1:], lrb.loc[pd_.form_idx].values[1:]
    fit = copulas.fit_best_copula(copulas.ecdf_transform(fa, fa), copulas.ecdf_transform(fb, fb))
    u = copulas.ecdf_transform(fa, lra.loc[pd_.test_idx].values)
    v = copulas.ecdf_transform(fb, lrb.loc[pd_.test_idx].values)
    h1 = copulas.h_func(fit["family"], fit["theta"], u, v)  # P(U<=u | V=v)
    h2 = copulas.h_func(fit["family"], fit["theta"], v, u)  # P(V<=v | U=u)
    return fit, h1, h2


def copula_daily(pd_: PairData, cfg: Config):
    """Liew & Wu (2013) conditional-probability rule, as written in the BTP2 report (Sec. 4.3.3)."""
    fit, h1, h2 = _copula_inputs(pd_)
    pos = np.zeros(len(h1))
    p = 0.0
    for i in range(len(h1)):
        if p == 0.0:
            if h1[i] <= cfg.copula_lo and h2[i] >= cfg.copula_hi:
                p = 1.0  # A undervalued vs B -> long A, short B
            elif h1[i] >= cfg.copula_hi and h2[i] <= cfg.copula_lo:
                p = -1.0
        elif (p > 0 and (h1[i] >= 0.5 or h2[i] <= 0.5)) or (p < 0 and (h1[i] <= 0.5 or h2[i] >= 0.5)):
            p = 0.0
        pos[i] = p
    s = pd.Series(pos, index=pd_.test_idx)
    s.attrs["copula"] = fit
    return s, pd_.beta


def copula_mpi(pd_: PairData, cfg: Config):
    """Xie et al. (2016) cumulative mispricing-index rule."""
    fit, h1, h2 = _copula_inputs(pd_)
    m1 = m2 = 0.0
    pos = np.zeros(len(h1))
    p = 0.0
    th = cfg.mpi_entry
    for i in range(len(h1)):
        m1 += h1[i] - 0.5
        m2 += h2[i] - 0.5
        if p == 0.0:
            if m1 <= -th and m2 >= th:
                p = 1.0
            elif m1 >= th and m2 <= -th:
                p = -1.0
        elif (p > 0 and (m1 >= 0 or m2 <= 0)) or (p < 0 and (m1 <= 0 or m2 >= 0)):
            p = 0.0
            m1 = m2 = 0.0
        pos[i] = p
    s = pd.Series(pos, index=pd_.test_idx)
    s.attrs["copula"] = fit
    return s, pd_.beta


BASELINES = {
    "bollinger": bollinger,
    "zrule_1.5": zrule,
    "ou": ou,
    "cointegration": cointegration,
    "copula_daily": copula_daily,
    "copula_mpi": copula_mpi,
}
