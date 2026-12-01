"""Run the notebook cells locally, in one shared namespace (same code as on Colab/Kaggle).

Usage:  python scripts/run_cells.py --cells 1,2 [--base C:/Users/arkak/mtp3_data]
Big data lives outside OneDrive (default C:/Users/arkak/mtp3_data); each run logs to <base>/logs/.
"""
import argparse, os, sys, time, runpy
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
CELLS = {p.name.split("_")[1]: p for p in sorted((HERE / "kaggle").glob("cell_*.py"))}

ap = argparse.ArgumentParser()
ap.add_argument("--cells", required=True)
ap.add_argument("--base", default="C:/Users/arkak/mtp3_data")
ap.add_argument("--set", action="append", default=[], help="extra globals, e.g. --set RUN_TAG=x")
a = ap.parse_args()
os.environ["MTP3_BASE"] = a.base
g = {"__name__": "__mtp3__"}
for kv in a.set:
    k, v = kv.split("=", 1)
    g[k] = eval(v)  # noqa: S307  (local research runner)
for c in a.cells.split(","):
    path = CELLS[c]
    t0 = time.time()
    print(f"\n######## running {path.name} ########", flush=True)
    code = compile(path.read_text(encoding="utf-8"), str(path), "exec")
    exec(code, g)  # noqa: S102
    print(f"######## {path.name} finished in {time.time()-t0:.0f}s ########", flush=True)
