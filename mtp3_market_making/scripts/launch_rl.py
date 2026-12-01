"""Launch the RL grid as W parallel worker processes (each runs cells 1, 6, 8 with its own job list).

Usage: python scripts/launch_rl.py --workers 4 --steps 1500000 [--configs R0_paper_S0,...] [--seeds 0,1,2]
Logs: <base>/logs/rl_worker_<k>.log
"""
import argparse, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--steps", type=int, default=1_500_000)
ap.add_argument("--configs", default="R0_paper_S0,R1_paper_S1,R2_agent,R3_hand,R4_dir,R5_mm,R6_hand_mm,R7_residual,R8_paper_reward")
ap.add_argument("--seeds", default="0,1,2")
ap.add_argument("--base", default="C:/Users/arkak/mtp3_data")
a = ap.parse_args()
jobs = [(c, int(s)) for s in a.seeds.split(",") for c in a.configs.split(",")]   # seed-major: every config gets seed 0 first
buckets = [jobs[k :: a.workers] for k in range(a.workers)]
procs = []
for k, b in enumerate(buckets):
    if not b:
        continue
    log = open(Path(a.base) / "logs" / f"rl_worker_{k}.log", "w")
    cmd = [sys.executable, str(HERE / "scripts" / "run_cells.py"), "--cells", "1,6,8", "--base", a.base,
           "--set", "RUN_BASELINES=False", "--set", "RL_MODE='train'", "--set", f"RL_JOBS={b!r}",
           "--set", f"RL_STEPS={a.steps}"]
    procs.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=HERE,
                                  env={**__import__("os").environ, "PYTHONUNBUFFERED": "1", "PYTHONWARNINGS": "ignore",
                                       "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}))
    print(f"worker {k}: {b}")
codes = [p.wait() for p in procs]
print("exit codes:", codes)
