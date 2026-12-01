# progress.md — running log (newest at bottom)

## Status board
| Step | Status |
|---|---|
| Folder + tracking docs | ✅ |
| Data source chosen (Tardis free monthly samples, Binance futures BTCUSDT) | ✅ |
| Data download (12 days) | ➡ moved to Kaggle (cell 1); local download stopped by user request |
| Preprocessing (grid, features, targets) | ✅ written as `kaggle/cell_2_preprocess.py` (not yet executed) |
| Attn-LOB + pre-training + export cells | ✅ `kaggle/cell_3_*`, `cell_4_*` (syntax-checked only) |
| Kaggle pre-training (user) | ⏳ |
| Simulator, baselines, RL | ⏳ |
| Thesis | ⏳ |

## Log
### 2026-11-24
- Pivot from pairs trading to market making (user decision). Read Guo, Lin & Huang 2023 in detail; agreed contributions A–E.
- Verified Tardis free tier (1st of month only). File sizes BTCUSDT futures: book_snapshot_25 34–90 MB/day, trades 10–35 MB/day.
- Created `mtp3_market_making/` with plan/memory/progress/prompt_history/bibliography.
- User asked that all data loading/training happen on Kaggle, not the PC. Stopped the local download (partial files remain in C:/Users/arkak/mtp3_data/raw). A pip install of numba/gymnasium/stable-baselines3 into the venv was interrupted; its state is unknown.
- Wrote 4 paste-able Kaggle cells + `kaggle/README_KAGGLE.md`:
  1. setup + download (12 days, Tardis free tier)
  2. preprocessing: 250 ms grid, 23 hand-crafted features, labels (direction k=10; 14 queue-aware fill targets at 0-100 ticks, H=40; future log-vol; future flow imbalance); saves light arrays + full arrays for RL
  3. Attn-LOB (DeepLOB CNN + Inception + 4-head self-attention, 64-d embedding) pre-trained on `dir` and `mm` tasks with AMP, early stopping
  4. embeddings export, hand-crafted linear probe (B), summary + zip
- Waiting for the user to run them on Kaggle and return `mtp3_out.zip`.
- **Bug found from the user's cell-3 output (alpha = 9.7e-12):** direction labels used a float cumsum of the mid over a whole day (~2.7e10) → ~1e-12 rounding noise; since >1/3 of 2.5 s windows have no mid change, the q33 threshold fell into the noise and ~38% of no-change windows got random up/down labels (reproduced on synthetic data: alpha 9.8e-12, 38% mislabelled). Same noise could make y_vol NaN and y_flow explode in zero-trade windows.
  - Fix v2: labels recomputed with exact integer arithmetic (mid in half-ticks, volume in 0.001-BTC lots) in `exact_targets()` (cell 3, also used by cell 4's probe) and in cell 2. Flat class = mid exactly unchanged over the next 2.5 s when that share ≥ 1/3. Cells 1–2 need not be re-run (cell 3 reloads mid + volumes from the saved arrays).
  - Also: GradScaler deprecation fixed; padding='same' warning silenced (harmless).
- User cannot give Google Drive access → cells v3: Colab outputs stay on the runtime disk (`/content/mtp3/{out,processed,emb,scratch}`); no Drive mount anywhere. Cell 3 refreshes `mtp3_out.zip` after each model; cell 4 triggers a browser download (google.colab.files.download); optional `cell_5_download_results.py` for blocked popups. Consequence: a disconnect wipes everything → full re-run from cell 1; large RL inputs (processed/, emb/) will need re-generating or downloading later.
- **Colab run (v3 cells), cell 3 first output — label fix verified on real data:** alpha = 0 (flat = mid exactly unchanged over next 2.5 s); 47.1% of training windows have no mid change; class shares down/flat/up = 0.263 / 0.471 / 0.267; anchors train/val/test = 2,417,959 / 690,375 / 1,036,169 (matches the 2.42M/0.69M/1.04M estimate); no NaN in y_vol / y_flow. Majority-class (flat) accuracy = 0.471 → the bar for the `dir` encoder is macro-F1 > ~0.33 and accuracy > 0.47.
- **Pre-training results (Colab T4, seed 0, ~2.1 min/epoch, early stopping patience 3):**
  - `dir` (paper task): 135,267 params; best val loss at epoch 1 (val F1 0.606 → 0.586 by epoch 4); **test acc 0.660, macro-F1 0.579** (always-flat baseline: acc 0.471, macro-F1 ≈ 0.21).
  - `mm` (contribution C): 136,112 params; best at **epoch 0** (val AUC 0.799 → 0.713 by epoch 3, val loss rising while train loss falls); **test mean fill AUC 0.755, R² vol 0.199, R² flow 0.041**.
  - Both overfit almost immediately: train loss keeps falling while val loss rises from epoch 0–1 → distribution shift between train months (Dec–Jun) and val months (Jul–Aug) rather than lack of capacity. Val→test AUC drop (0.80 → 0.755) also points to non-stationarity. Candidate fixes (not yet applied): lower LR + intra-epoch validation; causal per-regime normalisation of log sizes (depth relative to its rolling mean).
  - Note: `dir` train loss is class-weighted, val loss is not → their levels are not comparable.

### 2026-11-25
- Received `mtp3_out/` from Colab (copied to `checkpoints/20261124_pretrain_s0/`, registered in `results/INDEX.md`).
- **Contribution B, offline answer — the hand-crafted linear probe matches or beats the deep encoder on every test target:**

  | Target (test, 3 days) | Attn-LOB (deep) | 23 hand-crafted features + linear |
  |---|---|---|
  | direction acc / macro-F1 | 0.660 / 0.579 | **0.672** / 0.576 |
  | mean fill AUC (14 targets) | 0.755 | **0.769** (higher on all 14) |
  | R² future volatility | 0.199 | **0.283** |
  | R² future flow imbalance | 0.041 | **0.084** |

  Caveat: the encoders stopped after 0–1 useful epochs because of train→val/test non-stationarity, so a regularised retrain could narrow the gap; the probe is linear and trained on a 400k subsample.
- **Non-stationarity is visible in the data itself** (preprocess_info.csv): trades/day range 1.06M (2026-01-01, holiday) to 6.8M (2025-12-01); 10 s touch fill rate ranges 0.18 (2026-08-01) to 0.68 (2025-12-01). Low-activity days (Jan-1, Aug-1, Nov-1) look like a different regime. Test set = Sep-1, Oct-1 (busy) + Nov-1 (quiet, a Sunday).
- Fill-rate profile: a 10 s order at the touch fills ~50–65% on busy days; at 100 ticks ($10) ~25–45% → most fills come from price moving through the quote, not queue depletion.
- Data quality: stale share ≤ 0.07%, valid share ≥ 99.85% every day; median spread = 1 tick every day.
- Next (plan Day 2): market-making simulator (fill modes optimistic/queue, fees), AS/GLFT calibration, baseline evaluation → Colab cell 6.
- Wrote **`kaggle/cell_6_simulator_baselines.py`** (contribution A):
  - numba simulator (`sim_step`, reusable for the RL env), with fill modes optimistic (paper) / queue-aware (ours), maker/taker fees, inventory cap 10 lots, post-only quotes and forced taker liquidation at the end of each 10-min episode
  - markout (adverse selection) at 10 s
  - calibration of σ, A, κ on the train days
  - baselines: Fixed_1/2/3, Random, symmetric offsets, AS, GLFT; γ and offset tuned on val per scenario
  - 4 scenarios: S0 paper / S1 queue no-fee / S2 queue + rebate / S3 queue + retail fees
  - **Unit-tested offline on synthetic data (numba stubbed):** queue fills ≤ optimistic fills, inventory cap respected, fees correct, touch order behind a 0.55 BTC queue does not fill. numba compilation itself has not been tested (numba not installed locally).
- Next: user runs cell 6 on Colab and returns `mtp3_sim.zip`; then RL environment + PPO (cells 7+).
- **Baseline simulation results (Colab cell 6; `results/20261125_sim_baselines/`, 424 test episodes × 10 min over 3 test days):**
  - Calibration (train): σ = 27.9 ticks per 250 ms (≈ 2 % daily vol at 77.5k, i.e. one tick ≈ 1/28 of a step's σ → a *very small-tick* market); fill intensity λ(δ) = 0.074·e^(−0.019 δ) per step (log-linear fit R² 0.996).
  - **No baseline is profitable in any scenario — including the paper's optimistic/no-fee setting.** Per-episode PnL (S1 queue, no fee): Fixed_1 −$12.9, Fixed_2 −$12.3, Random −$12.0, Sym_20 −$8.8, Sym_50 −$4.5, Sym_100 −$1.2, AS(γ=1e-4) −$2.1, GLFT(γ=1e-4) −$4.0. Win rate ≤ 12 % except Sym_100 (43 %).
  - Mechanism = adverse selection: PnL decomposes into + spread capture and − holding P&L; holding losses are ≈ 1.7–100× capture at every quote width; 10 s markout ≈ −0.7…−1.1 bp at all widths vs touch capture of 0.5 tick ≈ 0.0065 bp. Quotes are only hit when the price runs through them and keeps going (250 ms reaction time = stale quotes).
  - Validation tuning picks the most conservative settings (AS/GLFT γ = 0.1, Sym_100) → "best" classical policy ≈ do not trade (AS γ=0.1: 0.07 fills/episode, −$0.002).
  - **Contribution A (fill model):** optimistic fills inflate fill counts only at the touch (Fixed_1: 1,509 vs 172 per episode, ×8.8; Random ×3.0; deeper quotes ×1.0) and make touch quoting look less bad (−$9.9 vs −$12.9; markout −0.07 bp vs −0.83 bp): the extra "free" fills an optimistic model hands out are exactly the benign ones that a back-of-queue order never gets.
  - Fees: Fixed_1 −$12.9 (no fee) → −$8.1 with −0.5 bp maker rebate → −$42.7 with retail 2 bp maker fees.
  - Daily pattern: losses ~4× smaller on the quiet day (2026-11-01) because of fewer fills.
  - Interpretation vs the paper: Guo et al. trade Chinese A-shares (large tick ≈ 5–10 bp, 1-tick spreads) where spread capture is large relative to volatility; BTCUSDT perp is the opposite (tick ≈ 0.013 bp). Tick-size-to-volatility ratio is the key economic driver.
- Implication for RL: an RL agent can trivially "beat" these baselines by not trading; the meaningful questions are (i) can a signal-aware agent (direction / fill / volatility predictions) earn positive PnL by avoiding adverse selection, and (ii) does it beat a *do-nothing* benchmark and a signal-skewed AS baseline.
- **User asked me to run the remaining stages autonomously on the PC (2026-11-25).** Feasibility check:
  - Tardis download now ~2.5 MB/s, so all 12 days (1.23 GB) arrived in 4.8 min.
  - 16 cores, 269 GB disk, but only 16.4 GB RAM with ~3 GB free → memory-lean design.
  - Installed numba 0.68.1, gymnasium 1.4.0, stable-baselines3 2.9.2 in the venv.
- Local pipeline = the same notebook cells, run by `scripts/run_cells.py` in one namespace.
  - Data lives in `C:/Users/arkak/mtp3_data`.
  - Cell 1: `MTP3_BASE` env var gives a local mode.
  - Cell 2 v4: lean CSV reader (float32 columns; only the 250 ms grid rows are materialised).
  - Cell 6: calibration cached (Colab calibration.json reused for identical AS/GLFT parameters); `RUN_BASELINES` flag.
- New cells:
  - **cell 7**: memory-mapped per-day store; CPU embeddings from the Colab checkpoints; ridge `alpha_hat` (10 s mid-change forecast) for a signal-skewed AS benchmark.
  - **cell 8**: gym env reusing `sim_step`; PPO; batched evaluator on the identical 424 test episodes; benchmarks (DoNothing, Fixed_1, Sym_100, AS/GLFT/AS-skew tuned on val).
    - RL configs R0–R8: paper replication under S0 and S1; state ablation agent/hand/dir/mm/hand+mm (B, C); residual-on-AS (D); paper vs corrected reward (E).
  - **cell 9**: report with main table, paired bootstrap CIs, figures, and a cross-check vs the Colab baselines.
- **Local run log (2026-11-25):**
  - Cells 1–2 locally: same snapshot/trade counts and valid share as Colab on all 12 days.
  - Cell 7 store built in 62 min on CPU (12 days, 3.6 GB on disk); alpha_hat ridge train R² = 0.0187.
  - Cell 8 gained an `RL_DIRNAME` global so a pilot run writes to `rl_pilot/` and never collides with the real grid.
  - Benchmarks (cell 8, local) reproduce the Colab baselines (Fixed_1 S1 −$12.874 vs −$12.87).
  - **Key contribution-A result:** signal-skewed AS (γ=1e-4, β=4 × alpha_hat) earns **+$3.23/ep in S0 (optimistic fills, 159 fills/ep, markout +0.23 bp)** but **−$1.63/ep in S1 (queue fills, 20 fills/ep, markout −1.05 bp)**. The optimistic fill model turns a weak directional signal (R² 0.019) into apparent profit; under realistic queues it loses. Val tuning in S1–S3 again picks γ=0.1 (≈ do not trade).
  - Pilot PPO (R6_hand_mm, 300k steps, `rl_pilot/`): ~5k env steps/s on CPU; val PnL rose from −$0.17 to +$0.12; test S1 −$0.60/ep (vs AS(1e-4) −$2.10, Sym_100 −$1.22).
  - Full grid launched: 9 configs × 3 seeds × 3M steps, 6 workers.
- **RL grid + report done (2026-11-25), `results/20261125_rl/`, write-up in `results.md`.**
  - 27 runs in 52 min on 6 CPU processes; report cross-check vs Colab = exact (56 pairs, max diff $0).
  - Under queue fills no policy (48 total) has positive test PnL, and every individual RL run is negative in S1–S3; under optimistic fills 13/48 are positive (A).
  - R0 (trained S0) < R1 (trained S1) in all scenarios incl. S0 (A).
  - Agent-only state R2 best RL agent (−$0.08/ep); hand-crafted features overfit (R3 −$0.94); mm encoder > hand-crafted in S2/S3 (B).
  - mm ≈ dir pre-training (C).
  - Residual R7 beats its AS base by +$1.58/ep (S1), most stable trading agent (D).
  - Corrected reward = paper reward in S1, better in S0/S3 (E).
  - cell 9 extended: fig4 shows sign flip (log fills axis), fig6 S0-vs-S1 scatter of all 48 policies, `residual_vs_base.csv`.
- Next (needs user's go-ahead): thesis chapters / slides; optional robustness (more seeds, 50 ms grid, different tick-size instrument).
- 2026-11-25: `walkthrough.md` written — novice-level end-to-end guide (assumes DL knowledge, no MM/RL), all numbers cross-checked against `results/20261125_rl/`.
- 2026-11-25: **GRMM (new agent, contribution F) built** — `cell_10_grmm_train.py` (batched env + shadow book + custom PPO with hybrid Bernoulli/Gaussian policy and auxiliary edge heads), `cell_11_grmm_test.py` (test S0–S3, 50 classical rules with uptime, matched-uptime paired tests, ablations, frontier/gate/val-curve figures, zip), `scripts/launch_grmm.py`.
  - Smoke test passed end to end (4 variants × 49k steps, then cell 11): ~1.3 s per 8,192-step update → ~8 min per 3M-step run locally. Smoke outputs deleted.
  - Design change from smoke test: uptime band 5 bp → 2 bp (at 5 bp, Sym_200 counts as always quoting yet almost never fills). At 2 bp the cheapest full-uptime classical rule on test S1 is Sym_150 (−$0.29/ep).
  - Full run (7 variants × 3 seeds) not yet done — user to run on Colab (or locally on request).
