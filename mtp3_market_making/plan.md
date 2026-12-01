# plan.md — MTP: Deep RL market making from limit order books, under realistic execution

> Started 2026-11-24. About one week. This is an independent topic; the pairs-trading work in `../mtp2_continuation` is parked.
> Base paper: **Guo, Lin & Huang (2023)**, *Market Making with Deep Reinforcement Learning from Limit Order Books*, arXiv:2305.15821 (Attn-LOB encoder + PPO with continuous bias/spread actions).

## 1. Research questions and contributions (A–E agreed with the user)

| ID | Contribution | Research question |
|---|---|---|
| **A** | **Realistic execution**: queue-position-aware fills and maker/taker fees, against the paper's "fill when the market crosses the price, no fees" | How much of the deep-RL market maker's advantage over Avellaneda–Stoikov survives realistic fills and fees? |
| **B** | **State ablation**: raw-LOB deep encoder vs hand-crafted microstructure signals (order-flow imbalance (OFI), micro-price, imbalance, volatility) vs both | Does the deep LOB encoder add value beyond cheap, interpretable signals? |
| **C** | **Market-making-aware pre-training**: predict fill probabilities at several quote distances, future volatility and future order-flow imbalance, instead of up/flat/down direction | Does pre-training on what a market maker actually needs produce a better representation for the RL policy? |
| **D** | **Residual policy on top of Avellaneda–Stoikov (AS)**: RL outputs corrections to the AS reservation price and spread | Does a residual policy train faster and more stably, and give better risk-adjusted P&L than a direct policy? |
| **E** | **Reward correction**: the paper's reward counts trading P&L twice (dampened ΔPnL + TP); replace it with an asymmetrically dampened reward (Spooner et al. 2018) plus an inventory penalty | Does the corrected reward change behaviour and performance? |

## 2. Data (decided 2026-11-24)
- **Source:** Tardis.dev free monthly samples. The first day of each month is downloadable without an API key (verified: other days return HTTP 401).
- **Market:** Binance USD-M perpetual futures **BTCUSDT**, tick size 0.1 USDT.
  - `book_snapshot_25`: top 25 levels per side, a new snapshot about every 26–52 ms (about 2M per day).
  - `trades`: every trade, with the aggressor side.
- **Days (12):** 2025-12-01 … 2026-11-01.
- **Split by day, chronological:**
  - Train: 2025-12 to 2026-06 (7 days)
  - Validation: 2026-07, 2026-08 (2 days)
  - Test: 2026-09, 2026-10, 2026-11 (3 days)
- **Storage:** raw files go to `C:\Users\arkak\mtp3_data\raw` (outside OneDrive). Processed arrays go to `C:\Users\arkak\mtp3_data\processed`.
- **Limitations:**
  - Non-contiguous days, all on the 1st of the month (month-start and weekday effects).
  - Crypto only.
  - The queue model is an approximation, because there are no order-level (L3) messages.

## 3. Pipeline
1. `scripts/01_download_tardis.py`: resumable download. Also runs on Kaggle.
2. `src/mm/lob.py`: raw → **250 ms grid**, taking the last snapshot in each bin.
   - Per step: top-10 book (the encoder input), the paper-style "dynamic" features, hand-crafted microstructure features, per-step trade aggregates, and pre-training targets.
3. `src/mm/encoders.py`: Attn-LOB (DeepLOB-style CNN + Inception + multi-head self-attention, input 50 × 40).
   - Head `dir`: 3-class direction (paper).
   - Head `mm`: multi-task (C).
4. **Kaggle (GPU):** pre-train both encoders and export checkpoints + normalisation stats. The user returns the checkpoints.
5. **Locally (CPU):** compute frozen-encoder embeddings for every step, then the market-making simulator and RL.
6. **Simulator** (`src/mm/sim.py`):
   - One bid and one ask, size q, post-only, on the tick grid.
   - Fill modes: `cross` (paper) or `queue` (A).
   - Fees: 0 / maker −0.5 bp rebate / +2 bp retail; taker fee on liquidation.
   - Inventory cap; forced flat at episode end.
7. **Baselines:** AS and GLFT (σ, A, κ calibrated on training days), fixed-offset levels 1/2/3, random.
8. **RL:** PPO (stable-baselines3, CPU).
   - Policies: direct (paper's bias/spread action) and residual-on-AS (D).
   - States: per the B grid.
   - Rewards: paper vs corrected (E).
   - 3 seeds each.

## 4. Experiments
| Exp | Question | Grid |
|---|---|---|
| E1 | Replication under paper assumptions | `cross` fills, 0 fees: C-PPO(dir-encoder) vs AS / GLFT / fixed / random |
| E2 | Realism (A) | E1 agents re-trained and evaluated under `queue` fills × fee levels |
| E3 | State (B) | inventory+time only · hand-crafted · Attn-LOB(dir) · Attn-LOB(mm) · hand-crafted+Attn-LOB(mm) |
| E4 | Pre-training (C) | dir vs mm encoder (embedded in E3), plus offline probe metrics |
| E5 | Policy (D) | direct vs residual-on-AS |
| E6 | Reward (E) | paper reward vs corrected |
| E7 | **New agent F: GRMM** (gated residual market maker, cells 10–11) | full GRMM at λ ∈ {0, 0.1, 0.3, 1} + ablations at λ=0.3 (no edge heads, no gate, no AS prior), 3 seeds × 3M steps; compared on a PnL-vs-uptime frontier against classical rules |

**Metrics:**
- PnL (USD and normalised by average spread), PnL / mean absolute position, profit per traded volume
- Episode Sharpe (mean / sd of episode PnL), max drawdown
- Fill rate, inventory distribution, adverse selection (mid move after fills), fees paid
- Paired bootstrap confidence intervals across test episodes

## 5. Schedule
| Day | Work |
|---|---|
| 1 (Nov 24) | Data, `lob.py`, encoders, Kaggle package; user runs pre-training |
| 2 | Simulator + fill/fee models, AS/GLFT calibration, baselines (E1 baselines) |
| 3 | Embeddings; PPO direct policy; E1/E2 |
| 4 | E3–E6 grids (3 seeds) |
| 5 | Robustness, figures, results.md |
| 6–7 | Thesis writing |

## 6. Thesis outline
1. Introduction
2. Background: LOB microstructure, market making, AS/GLFT, RL and PPO, deep learning on LOBs
3. Related work
4. Data and realistic simulator (A)
5. Methods: the replicated baseline; C, D and E
6. Experimental design
7. Results and discussion
8. Conclusion and limitations

## 7. Contribution F — GRMM, a new DRL agent (added 2026-11-25)
- **Why:** under queue fills every trading agent loses to adverse selection, and no agent could choose *not* to quote; the encoder is not the bottleneck (B, C), the residual-on-AS prior helps (D).
- **Architecture:** actor trunk → (i) per-side Bernoulli quote gate, (ii) Gaussian residual on AS(γ=1e-4) (R7's map), (iii) auxiliary edge heads (fill probability + markout-if-filled per side) supervised by a shadow book; the gate sees the predicted edge (stop-grad). Separate critic. Own PPO, same hyper-parameters as cell 8.
- **Quoting obligation:** a side is "up" if its order is within 2 bp of mid (5 bp was tried and is too loose: Sym_200 satisfies it at ~zero cost). Reward −= λ·(share of sides down). Sweeping λ gives PnL-vs-uptime points.
- **Pre-registered tests:** (1) GRMM vs the classical rule with best val PnL at ≥ its val uptime (paired test CI); (2) GRMM vs R7; (3) ablations: edge heads, gate, AS prior.
- **Code:** `kaggle/cell_10_grmm_train.py`, `kaggle/cell_11_grmm_test.py`, local `scripts/launch_grmm.py --workers 7 --report`.
