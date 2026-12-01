"""Statistical building blocks: hedge ratio, cointegration, Hurst, half-life, OU MLE."""
from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint


def ols_hedge(y: np.ndarray, x: np.ndarray) -> tuple[float, float]:
    """OLS y = alpha + beta x. Returns (alpha, beta)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    xm, ym = x.mean(), y.mean()
    beta = float(((x - xm) * (y - ym)).sum() / ((x - xm) ** 2).sum())
    return float(ym - beta * xm), beta


def eg_pvalue(y: np.ndarray, x: np.ndarray) -> float:
    try:
        return float(coint(y, x, trend="c", autolag="aic")[1])
    except Exception:  # noqa: BLE001
        return 1.0


def hurst(series: np.ndarray, max_lag: int = 100) -> float:
    """Hurst exponent from scaling of the std of lagged differences: std(x_{t+k}-x_t) ~ k^H."""
    s = np.asarray(series, float)
    max_lag = int(min(max_lag, len(s) // 4))
    lags = np.arange(2, max_lag)
    tau = np.array([np.std(s[lag:] - s[:-lag]) for lag in lags])
    ok = tau > 0
    if ok.sum() < 3:
        return 0.5
    return float(np.polyfit(np.log(lags[ok]), np.log(tau[ok]), 1)[0])


def half_life(series: np.ndarray) -> float:
    s = np.asarray(series, float)
    ds = np.diff(s)
    lag = s[:-1]
    _, b = ols_hedge(ds, lag)
    if b >= 0:
        return float("inf")
    return float(-np.log(2) / np.log(1 + b)) if b > -1 else 0.0


def crosses_per_year(series: np.ndarray) -> float:
    s = np.asarray(series, float)
    above = s > s.mean()
    n_cross = int(np.sum(above[1:] != above[:-1]))
    return n_cross / len(s) * 252.0


def fit_ou_mle(series: np.ndarray) -> dict:
    """Exact-transition Gaussian MLE of a discretely observed OU process (dt = 1 day).

    x_t = mu + b (x_{t-1} - mu) + e_t,  b = exp(-theta),  e_t ~ N(0, sigma^2 (1-b^2) / (2 theta)).
    The conditional likelihood is maximised in closed form by OLS of x_t on x_{t-1}
    with the ML (ddof=0) residual variance, which is then mapped to (theta, mu, sigma).
    """
    x = np.asarray(series, float)
    a, b = ols_hedge(x[1:], x[:-1])
    b = float(np.clip(b, 1e-6, 1 - 1e-6))
    resid = x[1:] - (a + b * x[:-1])
    s2_eps = float(np.mean(resid**2))
    theta = -np.log(b)
    mu = a / (1 - b)
    sigma = np.sqrt(s2_eps * 2 * theta / (1 - b**2))
    sigma_eq = np.sqrt(s2_eps / (1 - b**2))
    return {"mu": float(mu), "b": b, "theta": float(theta), "sigma": float(sigma),
            "sigma_eps": float(np.sqrt(s2_eps)), "sigma_eq": float(sigma_eq),
            "half_life": float(np.log(2) / theta)}


def rolling_ols(y: pd.Series, x: pd.Series, window: int) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Past-only rolling OLS (window includes t). Returns alpha_t, beta_t, resid_sd_t."""
    mx = x.rolling(window).mean()
    my = y.rolling(window).mean()
    cxy = (x * y).rolling(window).mean() - mx * my
    vx = (x * x).rolling(window).mean() - mx**2
    vy = (y * y).rolling(window).mean() - my**2
    beta = cxy / vx
    alpha = my - beta * mx
    rvar = (vy - cxy**2 / vx).clip(lower=1e-12)
    return alpha, beta, np.sqrt(rvar)
