"""Download the free Tardis.dev monthly sample days (first day of each month, no API key needed).

Data: Binance USD-M futures, top-25-level order-book snapshots + trade tape.
Runs locally or inside a Kaggle notebook (enable Internet in the notebook settings).

Usage:
  python scripts/01_download_tardis.py --out <dir> [--symbols BTCUSDT] [--start 2025-12] [--end 2026-11] [--workers 4]
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import os
import time
from pathlib import Path

import requests

BASE = "https://datasets.tardis.dev/v1/{exchange}/{dtype}/{y}/{m:02d}/01/{symbol}.csv.gz"
DTYPES = ("book_snapshot_25", "trades")


def months(start: str, end: str):
    y, m = map(int, start.split("-"))
    ye, me = map(int, end.split("-"))
    while (y, m) <= (ye, me):
        yield y, m
        m += 1
        if m == 13:
            y, m = y + 1, 1


def fetch(url: str, dest: Path, retries: int = 5) -> str:
    """Resumable download; skips files that are already complete."""
    msg = "incomplete"
    for attempt in range(retries):
        try:
            head = requests.get(url, allow_redirects=False, timeout=60)
            if head.status_code != 302:
                return f"SKIP {dest.name}: HTTP {head.status_code} {head.text[:120]}"
            size = int(head.headers.get("x-dataset-size", 0))
            have = dest.stat().st_size if dest.exists() else 0
            if size and have == size:
                return f"OK   {dest.name} (cached, {size/1e6:.1f} MB)"
            if have > size:
                dest.unlink()
                have = 0
            hdr = {"Range": f"bytes={have}-"} if have else {}
            with requests.get(head.headers["Location"], headers=hdr, stream=True, timeout=120) as r:
                r.raise_for_status()
                mode = "ab" if have and r.status_code == 206 else "wb"
                with open(dest, mode) as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            if not size or dest.stat().st_size == size:
                return f"OK   {dest.name} ({dest.stat().st_size/1e6:.1f} MB)"
        except Exception as e:  # noqa: BLE001
            msg = str(e)[:120]
            time.sleep(5 * (attempt + 1))
            continue
    return f"FAIL {dest.name}: {msg}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--exchange", default="binance-futures")
    ap.add_argument("--symbols", default="BTCUSDT")
    ap.add_argument("--start", default="2025-12")
    ap.add_argument("--end", default="2026-11")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for sym in a.symbols.split(","):
        for y, m in months(a.start, a.end):
            for dt in DTYPES:
                url = BASE.format(exchange=a.exchange, dtype=dt, y=y, m=m, symbol=sym)
                jobs.append((url, out / f"{a.exchange}_{dt}_{y}-{m:02d}-01_{sym}.csv.gz"))
    t0 = time.time()
    with cf.ThreadPoolExecutor(a.workers) as ex:
        for res in ex.map(lambda j: fetch(*j), jobs):
            print(f"[{time.time()-t0:7.0f}s] {res}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    main()
