"""Return-based pair backtest with hedge-ratio leg sizing and turnover costs."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .pairs import PairData


def pair_backtest(pd_: PairData, pos: pd.Series, beta, cost_bps: float, delay: int = 0) -> pd.DataFrame:
    """Daily P&L of one pair over its test window.

    pos[t] is decided at close t. With delay=d the position is executed at close t+d.
    Weights (gross exposure 1): w_A = p/(1+|b|), w_B = -p*b/(1+|b|).
    Return on day t: w_{t-1} . r_t  -  cost * sum|w_t - w_{t-1}|.
    The position is forced flat on the last test day and when prices are missing.
    """
    idx = pd_.test_idx
    p = pos.reindex(idx).fillna(0.0).astype(float)
    if delay:
        p = p.shift(delay).fillna(0.0)
    p = p.where(pd_.valid.reindex(idx).fillna(False), 0.0)
    p.iloc[-1] = 0.0
    b = beta.reindex(idx).ffill().values if isinstance(beta, pd.Series) else np.full(len(idx), float(beta))
    wa = p.values / (1 + np.abs(b))
    wb = -p.values * b / (1 + np.abs(b))
    ra = pd_.ra.reindex(idx).fillna(0.0).values
    rb = pd_.rb.reindex(idx).fillna(0.0).values
    wa_prev = np.r_[0.0, wa[:-1]]
    wb_prev = np.r_[0.0, wb[:-1]]
    gross = wa_prev * ra + wb_prev * rb
    turnover = np.abs(wa - wa_prev) + np.abs(wb - wb_prev)
    cost = turnover * cost_bps / 1e4
    return pd.DataFrame({"pos": p.values, "wa": wa, "wb": wb, "gross": gross, "turnover": turnover,
                         "cost": cost, "ret": gross - cost}, index=idx)


def trade_stats(pos: pd.Series) -> dict:
    p = pos.values
    entries = int(np.sum((p != 0) & (np.r_[0.0, p[:-1]] != p)))
    in_mkt = float(np.mean(p != 0))
    hold = in_mkt * len(p) / entries if entries else 0.0
    return {"n_trades": entries, "time_in_market": in_mkt, "avg_hold_days": hold}
