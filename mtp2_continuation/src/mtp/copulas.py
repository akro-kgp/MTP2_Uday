"""Bivariate copulas (Gaussian, Clayton, Gumbel, Frank): Kendall-tau fit, log-likelihood, h-functions."""
from __future__ import annotations

import numpy as np
from scipy import integrate, optimize, stats

EPS = 1e-10


def _clip(u):
    return np.clip(np.asarray(u, float), EPS, 1 - EPS)


def _debye1(theta: float) -> float:
    if abs(theta) < 1e-8:
        return 1.0
    val, _ = integrate.quad(lambda t: t / np.expm1(t) if t != 0 else 1.0, 0, theta)
    return val / theta


def tau_to_theta(family: str, tau: float) -> float | None:
    if family == "gaussian":
        return float(np.sin(np.pi * tau / 2))
    if family == "clayton":
        return 2 * tau / (1 - tau) if tau > 0 else None
    if family == "gumbel":
        return 1 / (1 - tau) if tau > 0 else None
    if family == "frank":
        if abs(tau) < 1e-6:
            return None
        f = lambda th: 1 - 4 / th * (1 - _debye1(th)) - tau  # noqa: E731
        lo, hi = (1e-6, 100.0) if tau > 0 else (-100.0, -1e-6)
        try:
            return float(optimize.brentq(f, lo, hi))
        except ValueError:
            return None
    raise ValueError(family)


def log_density(family: str, theta: float, u, v) -> np.ndarray:
    u, v = _clip(u), _clip(v)
    if family == "gaussian":
        r = theta
        a, b = stats.norm.ppf(u), stats.norm.ppf(v)
        return -0.5 * np.log(1 - r**2) - (r**2 * (a**2 + b**2) - 2 * r * a * b) / (2 * (1 - r**2))
    if family == "clayton":
        t = theta
        return np.log1p(t) - (1 + t) * (np.log(u) + np.log(v)) - (2 + 1 / t) * np.log(u**-t + v**-t - 1)
    if family == "gumbel":
        t = theta
        lu, lv = -np.log(u), -np.log(v)
        A = lu**t + lv**t
        logC = -(A ** (1 / t))
        return (logC - np.log(u) - np.log(v) + (-2 + 2 / t) * np.log(A)
                + (t - 1) * (np.log(lu) + np.log(lv)) + np.log1p((t - 1) * A ** (-1 / t)))
    if family == "frank":
        t = theta
        num = t * (-np.expm1(-t)) * np.exp(-t * (u + v))
        den = (-np.expm1(-t)) - (-np.expm1(-t * u)) * (-np.expm1(-t * v))
        return np.log(np.abs(num)) - 2 * np.log(np.abs(den))
    raise ValueError(family)


def h_func(family: str, theta: float, u, v) -> np.ndarray:
    """P(U <= u | V = v)."""
    u, v = _clip(u), _clip(v)
    if family == "gaussian":
        r = theta
        return stats.norm.cdf((stats.norm.ppf(u) - r * stats.norm.ppf(v)) / np.sqrt(1 - r**2))
    if family == "clayton":
        t = theta
        return v ** (-t - 1) * (u**-t + v**-t - 1) ** (-1 / t - 1)
    if family == "gumbel":
        t = theta
        lu, lv = -np.log(u), -np.log(v)
        A = lu**t + lv**t
        C = np.exp(-(A ** (1 / t)))
        return C * A ** (1 / t - 1) * lv ** (t - 1) / v
    if family == "frank":
        t = theta
        eu, ev, e1 = np.expm1(-t * u), np.expm1(-t * v), np.expm1(-t)
        return (eu * ev + eu) / (eu * ev + e1)
    raise ValueError(family)


def fit_best_copula(u, v) -> dict:
    tau = float(stats.kendalltau(u, v)[0])
    best = None
    table = {}
    for fam in ["gaussian", "clayton", "gumbel", "frank"]:
        th = tau_to_theta(fam, tau)
        if th is None:
            continue
        ll = float(np.sum(log_density(fam, th, u, v)))
        if not np.isfinite(ll):
            continue
        aic = -2 * ll + 2
        table[fam] = aic
        if best is None or aic < best["aic"]:
            best = {"family": fam, "theta": th, "aic": aic, "tau": tau}
    if best is None:
        best = {"family": "gaussian", "theta": float(np.sin(np.pi * tau / 2)), "aic": np.nan, "tau": tau}
    best["aic_table"] = table
    return best


def ecdf_transform(train: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Map x through the empirical CDF of train (formation-period) values."""
    srt = np.sort(np.asarray(train, float))
    n = len(srt)
    u = np.searchsorted(srt, np.asarray(x, float), side="right") / (n + 1)
    return np.clip(u, 1 / (n + 1), n / (n + 1))
