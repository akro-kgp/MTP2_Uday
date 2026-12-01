"""Download daily adjusted closes for the S&P 500 universe + SPY + ^VIX from Yahoo Finance.

Output: data/processed/close_adj.parquet (dates x tickers), data/raw/batch_*.parquet caches.
"""
from __future__ import annotations

import sys
import time

import pandas as pd
import yfinance as yf

from mtp.config import PRICES_PARQUET, RAW_DIR, UNIVERSE_CSV, Config


def main() -> None:
    cfg = Config()
    uni = pd.read_csv(UNIVERSE_CSV)
    tickers = sorted({str(s).strip().replace(".", "-") for s in uni["Symbol"]})
    tickers += ["SPY", "^VIX"]
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PRICES_PARQUET.parent.mkdir(parents=True, exist_ok=True)

    frames = []
    batch = 60
    for i in range(0, len(tickers), batch):
        chunk = tickers[i : i + batch]
        cache = RAW_DIR / f"batch_{i // batch:02d}.parquet"
        if cache.exists():
            frames.append(pd.read_parquet(cache))
            continue
        for attempt in range(3):
            try:
                df = yf.download(chunk, start=cfg.data_start, end=cfg.data_end, auto_adjust=True,
                                 progress=False, threads=True, group_by="column")
                close = df["Close"] if isinstance(df.columns, pd.MultiIndex) else df[["Close"]].rename(columns={"Close": chunk[0]})
                close.to_parquet(cache)
                frames.append(close)
                print(f"batch {i // batch}: {close.shape[1]} tickers, {close.notna().any().sum()} with data", flush=True)
                break
            except Exception as e:  # noqa: BLE001
                print(f"batch {i // batch} attempt {attempt} failed: {e}", flush=True)
                time.sleep(5)
        time.sleep(1)

    prices = pd.concat(frames, axis=1)
    prices = prices.loc[:, ~prices.columns.duplicated()].sort_index()
    prices.index = pd.to_datetime(prices.index).tz_localize(None)
    prices = prices.dropna(axis=1, how="all")
    prices.to_parquet(PRICES_PARQUET)
    print("saved", PRICES_PARQUET, prices.shape, prices.index.min().date(), prices.index.max().date())
    missing = sorted(set(tickers) - set(prices.columns))
    print("missing tickers:", missing)
    return 0


if __name__ == "__main__":
    sys.exit(main())
