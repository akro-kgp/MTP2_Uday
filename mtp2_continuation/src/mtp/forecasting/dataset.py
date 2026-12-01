"""Supervised samples for spread forecasting (pooled across the pairs of one walk-forward window).

Channels at day t (all computed from data <= t, scaled with formation-period statistics):
  z      : spread level in formation-sd units
  dz     : z_t - z_{t-1}
  zroll  : 20-day rolling z-score of the spread
  ra, rb : leg returns / formation sd
  spy    : SPY return / formation sd
Target: y_t = z_{t+h} - z_t
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..pairs import PairData
from ..strategies import rolling_z

CHANNELS = ["z", "dz", "zroll", "ra", "rb", "spy"]
CLIP = 6.0


@dataclass
class PairSamples:
    pair: str
    feats: pd.DataFrame  # span x channels
    target: pd.Series  # span (NaN where t+h beyond window end)
    train_t: pd.DatetimeIndex
    val_t: pd.DatetimeIndex
    test_t: pd.DatetimeIndex


def pair_features(pd_: PairData, spy_ret: pd.Series, horizon: int, lookback: int, val_days: int,
                  features: str = "formation", local_window: int = 60) -> PairSamples:
    """features='local' replaces the z channel by z - (causal rolling mean of z), removing the stale formation anchor."""
    f = pd_.form_idx
    sd = lambda s: float(s.loc[f].std()) or 1.0  # noqa: E731
    spy = spy_ret.reindex(pd_.z.index).fillna(0.0)
    feats = pd.DataFrame({
        "z": pd_.z if features == "formation" else pd_.z - pd_.z.rolling(local_window, min_periods=20).mean(),
        "dz": pd_.z.diff(),
        "zroll": rolling_z(pd_.spread, 20),
        "ra": pd_.ra / sd(pd_.ra),
        "rb": pd_.rb / sd(pd_.rb),
        "spy": spy / sd(spy),
    }).clip(-CLIP, CLIP).fillna(0.0)
    # targets never cross the formation/test boundary
    zf = pd_.z.loc[f]
    zt = pd_.z.loc[pd_.test_idx]
    target = pd.concat([zf.shift(-horizon) - zf, zt.shift(-horizon) - zt])
    form = f[lookback:]
    train_t = form[: -(val_days + horizon)]  # purge h days before validation
    val_t = form[-val_days:][: -horizon] if horizon else form[-val_days:]
    return PairSamples(pd_.name, feats, target, train_t, val_t, pd_.test_idx)


def to_arrays(samples: list[PairSamples], split: str, lookback: int, with_target: bool = True):
    """Stack [N, L, C] windows for one split. Returns X, y, keys (pair, date)."""
    xs, ys, keys = [], [], []
    for s in samples:
        arr = s.feats.values.astype(np.float32)
        pos = {t: i for i, t in enumerate(s.feats.index)}
        ts = getattr(s, f"{split}_t")
        for t in ts:
            i = pos[t]
            if i - lookback + 1 < 0:
                continue
            yv = s.target.get(t, np.nan)
            if with_target and np.isnan(yv):
                continue
            xs.append(arr[i - lookback + 1 : i + 1])
            ys.append(yv)
            keys.append((s.pair, t))
    return np.stack(xs), np.asarray(ys, np.float32), keys


def flatten_tabular(X: np.ndarray, n_lags: int = 10) -> np.ndarray:
    last = X[:, -n_lags:, :].reshape(len(X), -1)
    dz = X[:, :, 1]
    extra = np.stack([dz[:, -5:].mean(1), dz[:, -20:].mean(1), dz[:, -20:].std(1), X[:, :, 0].mean(1)], axis=1)
    return np.concatenate([last, extra], axis=1)
