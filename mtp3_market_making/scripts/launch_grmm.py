"""Launch GRMM training (cell 10) as W parallel worker processes, then optionally the test/report cell (11).

Usage: python scripts/launch_grmm.py --workers 7 --steps 3000000 [--variants GRMM_l0.3,...] [--seeds 0,1,2] [--report]
Logs: <base>/logs/grmm_worker_<k>.log and <base>/logs/grmm_report.log
"""
import argparse, os, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ALL = "GRMM_l0,GRMM_l0.1,GRMM_l0.3,GRMM_l1,noAux_l0.3,noGate_l0.3,noResid_l0.3"
ap = argparse.ArgumentParser()
ap.add_argument("--workers", type=int, default=7)
ap.add_argument("--steps", type=int, default=3_000_000)
ap.add_argument("--variants", default=ALL)
ap.add_argument("--seeds", default="0,1,2")
ap.add_argument("--base", default="C:/Users/arkak/mtp3_data")
ap.add_argument("--report", action="store_true", help="run cell 11 after training")
a = ap.parse_args()
env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONWARNINGS": "ignore", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}
common = ["--base", a.base, "--set", "RUN_BASELINES=False", "--set", "RL_MODE='none'"]
jobs = [(v, int(s)) for s in a.seeds.split(",") for v in a.variants.split(",")]   # seed-major
buckets = [jobs[k :: a.workers] for k in range(a.workers)]
procs = []
for k, b in enumerate(buckets):
    if not b:
        continue
    log = open(Path(a.base) / "logs" / f"grmm_worker_{k}.log", "w")
    cmd = [sys.executable, str(HERE / "scripts" / "run_cells.py"), "--cells", "1,6,8,10", *common,
           "--set", "GRMM_MODE='train'", "--set", f"GRMM_JOBS={b!r}", "--set", f"GRMM_STEPS={a.steps}"]
    procs.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=HERE, env=env))
    print(f"worker {k}: {b}", flush=True)
codes = [p.wait() for p in procs]
print("exit codes:", codes, flush=True)
if a.report and not any(codes):
    with open(Path(a.base) / "logs" / "grmm_report.log", "w") as log:
        code = subprocess.call([sys.executable, str(HERE / "scripts" / "run_cells.py"), "--cells", "1,6,8,10,11",
                                *common, "--set", "GRMM_MODE='none'"], stdout=log, stderr=subprocess.STDOUT,
                               cwd=HERE, env=env)
    print("report exit code:", code)
