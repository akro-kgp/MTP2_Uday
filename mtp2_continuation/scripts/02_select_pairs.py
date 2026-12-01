"""Walk-forward pair selection for every test year (formation data only).

Outputs: data/processed/pairs_all.csv, data/processed/selection_info.csv
         + a labelled copy in results/<stamp>_pair_selection/.
"""
from __future__ import annotations

import time

import pandas as pd

from mtp.config import PRICES_PARQUET, PROCESSED_DIR, Config, new_run_dir
from mtp.selection import make_windows, select_pairs


def main() -> None:
    cfg = Config()
    prices = pd.read_parquet(PRICES_PARQUET)
    windows = make_windows(cfg, prices.index)
    run = new_run_dir("pair_selection", cfg, "Walk-forward PCA(80%)+OPTICS+EG/Hurst/half-life/crossing pair selection, "
                      "formation = 3 calendar years before each test year 2018-2025, top-20 pairs by EG p-value.")
    all_pairs, infos = [], []
    for w in windows:
        t0 = time.time()
        sel, info = select_pairs(prices, w, cfg)
        info["seconds"] = round(time.time() - t0, 1)
        print(info, flush=True)
        infos.append(info)
        if not sel.empty:
            all_pairs.append(sel)
    pairs = pd.concat(all_pairs, ignore_index=True)
    info = pd.DataFrame(infos)
    pairs.to_csv(PROCESSED_DIR / "pairs_all.csv", index=False)
    info.to_csv(PROCESSED_DIR / "selection_info.csv", index=False)
    pairs.to_csv(run / "tables" / "selected_pairs_by_year.csv", index=False)
    info.to_csv(run / "tables" / "selection_funnel.csv", index=False)
    print(pairs.groupby("test_year").size())


if __name__ == "__main__":
    main()
