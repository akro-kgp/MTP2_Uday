"""Per-pair data container built strictly from formation-period estimates."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .selection import Window


@dataclass
class PairData:
    a: str
    b: str
    alpha: float
    beta: float
    la: pd.Series  # log price A over formation+test span
    lb: pd.Series
    ra: pd.Series  # simple returns A
    rb: pd.Series
    spread: pd.Series  # la - alpha - beta*lb (formation alpha/beta)
    z: pd.Series  # (spread - formation mean) / formation sd
    form_idx: pd.DatetimeIndex
    test_idx: pd.DatetimeIndex
    valid: pd.Series  # bool over span: both prices available (no long gaps)
    spread_mean: float
    spread_sd: float

    @property
    def name(self) -> str:
        return f"{self.a}/{self.b}"


def build_pair(prices: pd.DataFrame, w: Window, row) -> PairData:
    span = prices.loc[w.form_start : w.test_end, [row.a, row.b]]
    valid = span.notna().all(axis=1)
    span = span.ffill(limit=5)
    valid = valid | span.notna().all(axis=1)
    la, lb = np.log(span[row.a]), np.log(span[row.b])
    ra, rb = span[row.a].pct_change(fill_method=None).fillna(0.0), span[row.b].pct_change(fill_method=None).fillna(0.0)
    spread = la - row.alpha - row.beta * lb
    form_idx = span.loc[w.form_start : w.form_end].index
    test_idx = span.loc[w.test_start : w.test_end].index
    m = float(spread.loc[form_idx].mean())
    sd = float(spread.loc[form_idx].std())
    z = (spread - m) / sd
    return PairData(row.a, row.b, float(row.alpha), float(row.beta), la, lb, ra, rb, spread, z,
                    form_idx, test_idx, valid & span.notna().all(axis=1), m, sd)
