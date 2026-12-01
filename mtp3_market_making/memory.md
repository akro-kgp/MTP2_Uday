# memory.md — durable facts & decisions (read first after a context reset)

## Who / what
- Final-year IIT KGP FE&MF student; MTP due in ~1 week from 2026-11-24. ML/DL focus required; must show exploration + novelty, not pure replication.
- Topic: deep RL market making from LOBs, based on Guo, Lin & Huang 2023 (arXiv 2305.15821), with contributions A–E (see plan.md).
- Previous topic (pairs trading, `../mtp2_continuation`) is parked; user said it is fine to discard it.

## Environment
- Python: reuse venv `C:\Users\arkak\.venvs\mtp2\Scripts\python.exe` (CPU torch 2.15, pandas, numpy). Local GPU is faulty → **GPU work on Kaggle** (user has a phone-verified account). RL + simulation run locally on CPU (16 cores).
- Data lives OUTSIDE OneDrive: `C:\Users\arkak\mtp3_data\{raw,processed}`. Local download speed from Tardis/Wasabi is slow (~0.1–1 MB/s).
- Workflow agreed: **all data loading + training on Kaggle** (user's request, 2026-11-24; do NOT download/train on the PC without asking). I write paste-able cells in `kaggle/` → user runs → returns `mtp3_out.zip` → contents go to `checkpoints/`. Large outputs (processed/, emb/) stay on Kaggle unless needed.

## Data facts
- Tardis free tier: only the 1st day of each month, no API key (other days → HTTP 401). Use GET (HEAD returns 404); header `x-dataset-size` gives file size.
- Binance USD-M BTCUSDT: tick 0.1; price ≈ 77.5k (Nov 2026); snapshots every ~26–52 ms (~2M/day); touch queues ~1–20 BTC, deeper levels often 0.001–0.1 BTC at consecutive ticks.
- Fees (Binance USD-M, to verify before citing): VIP0 maker 0.02% / taker 0.05%; top tiers maker 0; MM programme rebates.

## Key design decisions
- 250 ms grid; encoder lookback 50 steps (12.5 s); top-10 levels → 40 inputs.
- Train/val/test by day: 7/2/3 (chronological).
- Frozen pre-trained encoders → precomputed embeddings → PPO on CPU (end-to-end fine-tuning out of scope; limitation).
- Kaggle cell gotcha: numba `@njit(cache=True)` fails for functions defined in notebook cells → no caching.
- Queue model (targets & later simulator must match): join back of visible queue; same-price opposite-side trades consume queue ahead first; queue ahead = min(queue ahead, visible size) after each step; trade-through fills; beyond visible depth → assume nothing ahead.
- 2026-11-24: user runs the cells on **Google Colab** and **cannot grant Google Drive access** → never mount Drive. Outputs live on the runtime disk `/content/mtp3/...` (wiped on disconnect); user downloads `mtp3_out.zip` via browser (cell 4 auto / cell 5 / Files panel).
- Label computation must use exact integer arithmetic (half-ticks / 0.001-BTC lots); float cumsum over a day gives ~1e-12 noise (bug found 2026-11-24, fixed in v2 cells). Many 2.5 s windows have zero mid change on BTCUSDT futures.
- Pre-training result (2026-11-25): hand-crafted 23-feature linear probe ≥ Attn-LOB on every test target (fill AUC 0.769 vs 0.755; R² vol 0.283 vs 0.199) → key evidence for contribution B. Encoders overfit after 0–1 epochs (non-stationarity; quiet days Jan-1/Aug-1/Nov-1 differ strongly).
- Simulator lives in cell 6 (`sim_step` numba core, state vector of 15 floats) — RL env must reuse it unchanged.
- Baseline sim (2026-11-25): all classical MM policies lose on BTCUSDT perp at 250 ms (adverse selection ≈ −1 bp markout ≫ 0.0065 bp touch capture); val tuning → "don't trade". RL must be compared to a do-nothing benchmark and a signal-skewed AS, not just to losing baselines.
- RL results (2026-11-25, `results.md`): negative headline — nothing beats doing nothing under queue fills; optimistic fills flip sign for 13/48 policies. Do not overclaim profitability anywhere in the thesis; strongest positive findings are A (execution realism) and D (residual improves its base).
- Local run commands: `scripts/run_cells.py --cells ... --set K=V` (data root C:/Users/arkak/mtp3_data); `scripts/launch_rl.py --workers 6 --steps 3000000`; cell 8 `RL_MODE` benchmarks/train/none, `RL_DIRNAME` for pilots.
- GRMM (contribution F, 2026-11-25): cells 10 (train, `GRMM_MODE` train/none, `GRMM_JOBS`/`GRMM_RUNS`/`GRMM_SEEDS`/`GRMM_STEPS`, `GRMM_DIRNAME`) and 11 (test + report, `GRMM_REPORT_DIRNAME`); outputs `<BASE>/grmm/`, `<BASE>/grmm_report/`, `<BASE>/mtp3_grmm.zip`. Needs cell 8 loaded with `RL_MODE="none"` (cell 8 now pip-installs SB3 if missing). Uptime band = 2 bp (`GRMM_UPTIME_BP`); λ in tick-lots per step (1 tick-lot = $0.001). Edge-head labels come from a shadow book with no inventory cap.
