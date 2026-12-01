"""Walk-forward pair selection: PCA loadings -> OPTICS -> statistical filters (formation data only)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import OPTICS
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from .config import Config
from .stats import crosses_per_year, eg_pvalue, half_life, hurst, ols_hedge


@dataclass
class Window:
    test_year: int
    form_start: pd.Timestamp
    form_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def make_windows(cfg: Config, index: pd.DatetimeIndex) -> list[Window]:
    out = []
    for y in cfg.test_years:
        fs = pd.Timestamp(f"{y - cfg.formation_years}-01-01")
        fe = pd.Timestamp(f"{y - 1}-12-31")
        ts = pd.Timestamp(f"{y}-01-01")
        te = pd.Timestamp(f"{y}-12-31")
        idx = index[(index >= fs) & (index <= te)]
        out.append(Window(y, idx[idx >= fs][0], idx[idx <= fe][-1], idx[idx >= ts][0], idx[idx <= te][-1]))
    return out


def formation_universe(prices: pd.DataFrame, w: Window, cfg: Config) -> pd.DataFrame:
    form = prices.loc[w.form_start : w.form_end].drop(columns=["SPY", "^VIX"], errors="ignore")
    cov = form.notna().mean()
    keep = cov[cov >= cfg.min_coverage].index
    form = form[keep].ffill(limit=5).dropna(axis=1)
    form = form.loc[:, (form > 1.0).all()]  # drop penny / bad series
    return form


def cluster_assets(form: pd.DataFrame, cfg: Config) -> tuple[pd.Series, int]:
    rets = np.log(form).diff().dropna()
    z = StandardScaler().fit_transform(rets.values)  # T x N
    pca = PCA(n_components=cfg.pca_variance, svd_solver="full").fit(z)
    loadings = pca.components_.T  # N x k  (asset exposures to the k factors)
    feats = StandardScaler().fit_transform(loadings)
    labels = OPTICS(min_samples=cfg.optics_min_samples).fit_predict(feats)
    return pd.Series(labels, index=form.columns, name="cluster"), pca.n_components_


def select_pairs(prices: pd.DataFrame, w: Window, cfg: Config) -> tuple[pd.DataFrame, dict]:
    form = formation_universe(prices, w, cfg)
    labels, k = cluster_assets(form, cfg)
    logp = np.log(form)
    rows = []
    clusters = {c: list(g.index) for c, g in labels.groupby(labels) if c != -1}
    n_cand = 0
    for members in clusters.values():
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                n_cand += 1
                a, b = members[i], members[j]
                ya, xb = logp[a].values, logp[b].values
                p_ab, p_ba = eg_pvalue(ya, xb), eg_pvalue(xb, ya)
                if min(p_ab, p_ba) >= cfg.coint_alpha:
                    continue
                if p_ba < p_ab:
                    a, b, ya, xb = b, a, xb, ya
                alpha, beta = ols_hedge(ya, xb)
                if beta <= 0:
                    continue
                spread = ya - alpha - beta * xb
                h, hl, cr = hurst(spread), half_life(spread), crosses_per_year(spread)
                if h >= cfg.hurst_max or not (cfg.half_life_min <= hl <= cfg.half_life_max) or cr < cfg.min_crosses_per_year:
                    continue
                rows.append({"a": a, "b": b, "pvalue": min(p_ab, p_ba), "alpha": alpha, "beta": beta,
                             "hurst": h, "half_life": hl, "crosses_per_year": cr,
                             "spread_mean": float(spread.mean()), "spread_sd": float(spread.std())})
    passed = pd.DataFrame(rows)
    info = {"test_year": w.test_year, "n_assets": form.shape[1], "pca_k": int(k), "n_clusters": len(clusters),
            "n_noise": int((labels == -1).sum()), "n_candidates": n_cand, "n_passed": len(passed)}
    if passed.empty:
        return passed, info
    passed = passed.sort_values("pvalue").reset_index(drop=True)
    count: dict[str, int] = {}
    chosen = []
    for _, r in passed.iterrows():
        if count.get(r.a, 0) >= cfg.max_pairs_per_stock or count.get(r.b, 0) >= cfg.max_pairs_per_stock:
            continue
        chosen.append(r)
        count[r.a] = count.get(r.a, 0) + 1
        count[r.b] = count.get(r.b, 0) + 1
        if len(chosen) >= cfg.n_pairs:
            break
    sel = pd.DataFrame(chosen).reset_index(drop=True)
    sel.insert(0, "test_year", w.test_year)
    info["n_selected"] = len(sel)
    return sel, info
