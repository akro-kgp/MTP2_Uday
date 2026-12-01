# =====================================================================================
# CELL 1 — Setup, configuration and data download
# Kaggle: Accelerator = GPU (T4 or P100), Internet = ON.   Colab: Runtime -> Change runtime type -> T4 GPU. No Google Drive needed.
# Downloads the free Tardis.dev monthly sample days (first day of each month, no API key):
#   Binance USD-M futures BTCUSDT  ·  top-25 order-book snapshots + trade tape  ·  ~1.2 GB total
# =====================================================================================
import os, sys, time, json, math, gc, glob, shutil
import concurrent.futures as cf
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import torch

CFG = dict(
    exchange="binance-futures",
    symbol="BTCUSDT",
    tick=0.1,                    # BTCUSDT futures tick size (USDT)
    grid_ms=250,                 # decision / sampling grid
    levels_book=25,              # levels kept for the simulator
    levels_enc=10,               # levels fed to the encoder (10 x 4 = 40 inputs, as in the paper)
    T=50,                        # encoder lookback (steps) = 12.5 s
    k_dir=10,                    # direction label horizon (steps) = 2.5 s  (paper: k = 10 events)
    H=40,                        # market-making target horizon (steps) = 10 s
    fill_d=[0, 2, 5, 10, 20, 50, 100],  # quote distances (ticks) behind the touch for fill targets
    q=0.01,                      # hypothetical order size (BTC)
    stale_us=2_000_000,          # a grid step whose last snapshot is >2 s old is marked stale
    dates=[f"{y}-{m:02d}-01" for y, m in [(2025, 12)] + [(2026, m) for m in range(1, 12)]],
)
CFG["train"] = CFG["dates"][:7]    # 2025-12 .. 2026-06
CFG["val"] = CFG["dates"][7:9]     # 2026-07, 2026-08
CFG["test"] = CFG["dates"][9:]     # 2026-09, 2026-10, 2026-11

# ---- storage: everything stays on the runtime's own disk. NO Google Drive is mounted or accessed. ----
# Colab: /content/mtp3/...   Kaggle: /kaggle/working/...   (Colab's disk is wiped when the runtime disconnects,
# so download mtp3_out.zip at the end of cell 4 — it contains the trained weights + metrics.)
if os.environ.get("MTP3_BASE"):  # local run (scripts/run_cells.py sets this)
    PLATFORM, BASE = "local", Path(os.environ["MTP3_BASE"])
    SCRATCH = BASE / "scratch"
elif Path("/kaggle/working").exists():
    PLATFORM, BASE, SCRATCH = "kaggle", Path("/kaggle/working"), Path("/tmp/mtp3")
else:
    PLATFORM, BASE, SCRATCH = "colab", Path("/content/mtp3"), Path("/content/mtp3/scratch")
RAW = SCRATCH / "raw"            # raw downloads (re-downloadable)
PROC = SCRATCH / "proc"          # light arrays for training
FULL = BASE / "processed"        # full arrays for the RL stage
OUT = BASE / "out"               # checkpoints + metrics (small)  <-- download this (mtp3_out.zip)
EMB = BASE / "emb"               # frozen-encoder embeddings
for p_ in (RAW, PROC, FULL, OUT, EMB):
    p_.mkdir(parents=True, exist_ok=True)
json.dump(CFG, open(OUT / "config.json", "w"), indent=2)
print("platform:", PLATFORM, "| outputs ->", BASE)

DEV = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", DEV, torch.cuda.get_device_name(0) if DEV == "cuda" else "")


def fetch(dtype: str, date: str) -> str:
    y, m, _ = date.split("-")
    url = f"https://datasets.tardis.dev/v1/{CFG['exchange']}/{dtype}/{y}/{m}/01/{CFG['symbol']}.csv.gz"
    dest = RAW / f"{dtype}_{date}.csv.gz"
    if (PROC / f"{date}.npz").exists():
        return f"skip {dest.name}: day already preprocessed"
    err = ""
    for attempt in range(5):
        try:
            r0 = requests.get(url, allow_redirects=False, timeout=60)
            if r0.status_code != 302:
                return f"SKIP {dest.name}: HTTP {r0.status_code} {r0.text[:150]}"
            size = int(r0.headers.get("x-dataset-size", 0))
            if dest.exists() and dest.stat().st_size == size:
                return f"cached {dest.name}"
            with requests.get(r0.headers["Location"], stream=True, timeout=600) as r:
                r.raise_for_status()
                with open(dest, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            if size == 0 or dest.stat().st_size == size:
                return f"OK   {dest.name} {dest.stat().st_size/1e6:.1f} MB"
            err = "size mismatch"
        except Exception as e:  # noqa: BLE001
            err = str(e)[:150]
        time.sleep(3 * (attempt + 1))
    return f"FAIL {dest.name}: {err}"


t0 = time.time()
jobs = [(dt, d) for d in CFG["dates"] for dt in ("book_snapshot_25", "trades")]
with cf.ThreadPoolExecutor(8) as ex:
    for res in ex.map(lambda j: fetch(*j), jobs):
        print(f"[{time.time()-t0:6.0f}s] {res}")
print("download done;", sum(f.stat().st_size for f in RAW.glob("*.gz")) / 1e9, "GB")
