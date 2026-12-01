# Kaggle run guide: data + encoder pre-training

Four cells (+ an optional 5th download cell for Colab). Paste each `.py` file into its own notebook cell, **in order**, and run them all in the same session.

## 1. Notebook setup (once)
1. Kaggle → **Create → New Notebook**.
2. Right panel → **Session options**:
   - **Accelerator: GPU T4 x2** (or P100). Only one GPU is used.
   - **Internet: On**. This needs a phone-verified account.
3. Delete the default cell, then add 4 code cells and paste into them:

| Cell | File | What it does | Approx. time |
|---|---|---|---|
| 1 | `cell_1_setup_and_download.py` | Config + download of 12 free days (Binance futures BTCUSDT: book top-25 + trades, ~1.2 GB) from Tardis.dev | 2–10 min |
| 2 | `cell_2_preprocess.py` | 250 ms grid, 23 microstructure features, labels: direction + 14 queue-aware fill targets + volatility + flow | 25–40 min |
| 3 | `cell_3_model_and_pretrain.py` | Attn-LOB encoder (CNN + Inception + self-attention) pre-trained twice: `dir` (paper) and `mm` (our C) | 30–60 min |
| 4 | `cell_4_export_and_probe.py` | Embeddings for all days, hand-crafted-feature probe (our B), zips the small outputs | 5–10 min |

## 2. How to run
- **Interactive:** run cells 1 → 4 one by one. If a cell errors, copy the full error text back to me.
- **Unattended (recommended once cell 1 works):** click **Save Version → Save & Run All (Commit)**. The run continues with the browser closed. Outputs appear under the version's **Output** tab.

Optional knobs at the top of cell 3:
- `SEEDS = [0]` → `[0, 1, 2]` for seed variability (about 3× the time).
- `EPOCHS = 12`.

## 3. What to send back
- **`/kaggle/working/mtp3_out.zip`** (small, a few MB). Put its contents in `mtp3_market_making/checkpoints/`. It contains:
  - `attnlob_dir_s0.pt`, `attnlob_mm_s0.pt`: encoder weights + config + normalisation stats + metrics
  - `metrics_*.json`, `pretrain_summary.csv`, `probe_metrics.json`: results for the thesis
  - `norm_stats.json`, `norm_stats_feats.json`, `columns.json`, `config.json`, `preprocess_info.csv`

## 4. What stays on Kaggle (large, for the RL stage)
- `/kaggle/working/processed/<date>_full.npz`: book, trades and features per day, about 1 GB total.
- `/kaggle/working/emb/<task>_s0_<date>.npz`: frozen-encoder embeddings, about 1–1.5 GB.

Later we can either download these, or attach this notebook's output as an input dataset to an RL notebook.

## 5. Sanity checks to look at in the logs
- **Cell 2:** `stale_share` should be close to 0, `valid_share` about 0.98, and `med_spread_tk` about 1 tick. Fill rates should fall as the distance grows (0 → 100 ticks).
- **Cell 3:**
  - The `dir` task should beat chance (macro-F1 > 0.33).
  - For `mm`, mean AUC is expected around 0.6–0.8.
  - Validation loss should drop for at least a few epochs.

## 6. Running on Google Colab (no Google Drive access needed)
The same cells work on Colab. Cell 1 detects Colab automatically. **Nothing is mounted or written to Google Drive.** All files stay on the Colab runtime's own disk under **`/content/mtp3/`**:
- `out/`: weights + metrics
- `processed/`: arrays for RL
- `emb/`: embeddings
- `scratch/`: raw data + training arrays

This needs about 5 GB, and Colab gives about 70 GB.

1. **Runtime → Change runtime type → T4 GPU.**
2. Paste and run cells 1 → 4 in order. **Keep the tab open.**
3. **Getting the trained weights to your computer:**
   - The end of cell 4 triggers a **browser download of `mtp3_out.zip`**. Allow the popup.
   - If the popup is blocked, run **cell 5** (`cell_5_download_results.py`).
   - Or, without code: left sidebar → **Files** (folder icon) → `mtp3` → right-click `mtp3_out.zip` → **Download**.
   - Cell 3 also refreshes `mtp3_out.zip` after each trained model, so you can download the weights even before cell 4 finishes.
4. ⚠️ **Colab wipes `/content` when the runtime disconnects or is recycled.** Download `mtp3_out.zip` before closing.
   - If it disconnects mid-run, start again from cell 1. The whole pipeline re-runs: download 2–10 min, preprocessing 25–40 min, training 30–60 min.
   - Within one live session, finished days are skipped if you re-run a cell.
5. **Send back `mtp3_out.zip`.** Put its contents in `mtp3_market_making/checkpoints/`.

Colab free RAM is about 12 GB. That is enough here: preprocessing peaks at about 4 GB per day, and training holds about 2 GB.

## 7. Stage 2: simulator + baselines (cell 6, CPU only)
`cell_6_simulator_baselines.py` builds the market-making simulator (contribution A) and evaluates the classical baselines. It needs **cells 1 and 2 in the same runtime**, because it reads `/content/mtp3/processed/*_full.npz`. If the runtime was reset, re-run cells 1 → 2 first (about 10 min). **Cells 3–4 are not needed for this stage.**

What it does:
1. **Calibrates** volatility σ (ticks per 250 ms step) and the fill-intensity curve λ(δ) = A·e^(−κδ) on the 7 training days.
2. Runs 10-minute episodes (2,400 steps) on the validation days (2) and test days (3), about 143 episodes per day, for 4 scenarios:

| Scenario | Fill model | Maker / taker fee |
|---|---|---|
| S0_paper_optimistic_nofee | optimistic (Guo et al.) | 0 / 0 |
| S1_queue_nofee | queue-aware (ours) | 0 / 0 |
| S2_queue_rebate | queue-aware | −0.5 bp / 4 bp |
| S3_queue_retail | queue-aware | 2 bp / 5 bp |

3. Policies:
   - From the paper: Fixed_1/2/3 and Random.
   - Symmetric offsets of 1–100 ticks.
   - **Avellaneda–Stoikov** and **GLFT**, each over 6 values of γ. γ and the offset are **tuned on validation**, separately per scenario.

**Output:** `/content/mtp3/sim/` (calibration, per-episode results, γ selection, test summary). It is zipped to **`/content/mtp3/mtp3_sim.zip`**, which downloads automatically. Send that zip back.

**Expected runtime:** about 5–15 min. The first episode takes about 20 s while numba compiles.

## 8. Stage 4: the new agent GRMM (cells 10–11, CPU only)
GRMM = **G**ated **R**esidual **M**arket **M**aker: an actor-critic that decides per side *whether* to quote (gate), *where* to quote (residual on Avellaneda–Stoikov) and predicts its own fill probability and markout (auxiliary heads). See `plan.md` §7.

**Fresh Colab runtime: the cells needed, in order** (one notebook cell each, same runtime):

| Order | File | Put these lines at the top of the cell before pasting | Time (approx.) |
|---|---|---|---|
| 1 | `cell_1_setup_and_download.py` | – | 2–10 min |
| 2 | `cell_2_preprocess.py` | – | 25–40 min |
| 3 | `cell_3_model_and_pretrain.py` | – (needs the T4 GPU) | 30–60 min |
| 4 | `cell_4_export_and_probe.py` | – | 5–10 min |
| 5 | `cell_6_simulator_baselines.py` | `RUN_BASELINES = False` | < 1 min |
| 6 | `cell_7_signals_and_store.py` | – | 10–20 min |
| 7 | `cell_8_rl.py` | `RL_MODE = "none"` (only loads the functions; installs stable-baselines3 if missing) | < 1 min |
| 8 | `cell_10_grmm_train.py` | `GRMM_MODE = "train"` (optional: `GRMM_STEPS = 1_500_000`, `GRMM_SEEDS = [0, 1]`, `GRMM_RUNS = [...]`) | ~10–16 min **per run** |
| 9 | `cell_11_grmm_test.py` | – | 5–10 min |

- The full grid is 7 variants × 3 seeds = 21 runs (≈ 4–5 h on Colab's 2 CPUs). Runs go seed-major, so every variant gets seed 0 first. Each finished run is skipped if you re-run cell 10 in the same session.
- To fit a shorter session, train the core first: `GRMM_RUNS = ["GRMM_l0.3", "noAux_l0.3", "noGate_l0.3", "noResid_l0.3", "GRMM_l0"]`, `GRMM_SEEDS = [0]`, then run cell 11; add seeds/λ values later in the same session.
- Cell 11 can run at any time on whatever runs exist; delete `/content/mtp3/grmm/<run>/test_episodes.csv` if you retrain a run.
- **Output to send back:** `/content/mtp3/mtp3_grmm.zip` (downloads automatically at the end of cell 11; otherwise Files panel → `mtp3` → right-click → Download). It contains `grmm_report/` (tables, figures, classical rules) and `grmm/` (trained models, validation curves, test episodes).
- ⚠️ Colab wipes `/content` on disconnect: download the zip before closing.

**Local alternative (16-core PC, ≈ 30–40 min):** `python scripts/launch_grmm.py --workers 7 --steps 3000000 --report`.
