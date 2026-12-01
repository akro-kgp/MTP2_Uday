"""Trading rules that turn spread forecasts into positions (identical for every forecaster)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def thresholds(val_pred: pd.Series, q: float) -> dict:
    """Calibrate on validation forecasts (pooled across the window's pairs)."""
    v = val_pred.dropna().values
    return {"hi": float(np.quantile(v, q)), "lo": float(np.quantile(v, 1 - q)),
            "mag": float(np.median(np.abs(v)))}


def rule_forecast(yhat: np.ndarray, thr: dict) -> np.ndarray:
    """R1 (Sarmento & Horta 2020): enter on large predicted spread move, exit when the forecast flips sign."""
    pos = np.zeros(len(yhat))
    p = 0.0
    for i, f in enumerate(yhat):
        if np.isnan(f):
            pass
        elif p == 0.0:
            if f > thr["hi"]:
                p = 1.0
            elif f < thr["lo"]:
                p = -1.0
        elif (p > 0 and f < 0) or (p < 0 and f > 0):
            p = 0.0
        pos[i] = p
    return pos


def rule_filtered_reversion(yhat: np.ndarray, zroll: np.ndarray, thr: dict, entry: float = 1.5, exit_: float = 0.5) -> np.ndarray:
    """R2: z-score entry only if the forecast confirms reversion with above-median magnitude; exit at |z|<exit."""
    pos = np.zeros(len(yhat))
    p = 0.0
    for i, (f, z) in enumerate(zip(yhat, zroll)):
        if np.isnan(z) or np.isnan(f):
            pass
        elif p == 0.0:
            if z < -entry and f > thr["mag"]:
                p = 1.0
            elif z > entry and f < -thr["mag"]:
                p = -1.0
        elif (p > 0 and z > -exit_) or (p < 0 and z < exit_):
            p = 0.0
        pos[i] = p
    return pos


RULES = {"R1_forecast": "rule_forecast", "R2_filtered": "rule_filtered_reversion"}
