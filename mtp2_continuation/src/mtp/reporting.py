"""Shared evaluation + plotting for portfolio-level results."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from .metrics import perf  # noqa: E402

PALETTE = ["#2a6f97", "#e07a5f", "#3d405b", "#81b29a", "#f2cc8f", "#9c6644", "#6d597a", "#b56576",
           "#355070", "#e56b6f", "#43aa8b", "#577590"]


def summarise(daily: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """daily: DataFrame (date x strategy) of portfolio returns. Returns (full_period, yearly)."""
    full = pd.DataFrame({c: perf(daily[c]) for c in daily.columns}).T
    rows = []
    for y, g in daily.groupby(daily.index.year):
        for c in daily.columns:
            rows.append({"year": y, "strategy": c, **perf(g[c])})
    return full, pd.DataFrame(rows)


def plot_equity(daily: pd.DataFrame, path: Path, title: str, log: bool = False) -> None:
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for i, c in enumerate(daily.columns):
        lw = 2.4 if c == "SPY" else 1.5
        ls = "--" if c == "SPY" else "-"
        ax.plot((1 + daily[c].fillna(0)).cumprod(), label=c, lw=lw, ls=ls, color=PALETTE[i % len(PALETTE)])
    if log:
        ax.set_yscale("log")
    ax.set_title(title)
    ax.set_ylabel("Growth of $1")
    ax.grid(alpha=0.3)
    ax.legend(ncol=3, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_drawdown(daily: pd.DataFrame, path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for i, c in enumerate(daily.columns):
        eq = (1 + daily[c].fillna(0)).cumprod()
        ax.plot(eq / eq.cummax() - 1, label=c, lw=1.3, color=PALETTE[i % len(PALETTE)])
    ax.set_title(title)
    ax.set_ylabel("Drawdown")
    ax.grid(alpha=0.3)
    ax.legend(ncol=3, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_yearly_bars(yearly: pd.DataFrame, metric: str, path: Path, title: str) -> None:
    piv = yearly.pivot(index="year", columns="strategy", values=metric)
    fig, ax = plt.subplots(figsize=(12, 5))
    piv.plot(kind="bar", ax=ax, width=0.85, color=PALETTE[: piv.shape[1]])
    ax.axhline(0, color="black", lw=0.8)
    ax.set_title(title)
    ax.set_ylabel(metric)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(ncol=4, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
