# results.md: deep-RL market making on BTCUSDT perpetual futures under realistic execution

All numbers are on the **test set**: 3 unseen days (2026-09-01, 2026-10-01, 2026-11-01), split into 424 non-overlapping 10-minute episodes. Every policy (classical or RL) plays exactly the same episodes. The same queue simulator scores each one under four execution models:

| Scenario | Fill model | Fees |
|---|---|---|
| **S0** "paper" | optimistic: any trade at or through the quote fills it | none |
| **S1** | queue-aware: we join the back of the visible queue; trades must eat the queue ahead first | none |
| **S2** | queue-aware | maker rebate −0.5 bp, taker 4 bp |
| **S3** | queue-aware | retail: maker 2 bp, taker 5 bp |

Order size is 0.01 BTC (about $775); inventory cap ±0.1 BTC; quotes are refreshed every 250 ms; any open inventory is liquidated with a taker order at the end of the episode. PnL is in USD per 10-minute episode. Confidence intervals (CI) are 95% bootstrap intervals over episodes. "Paired" means the difference is taken episode by episode on identical market paths.

Raw files: `results/20261125_rl/`. The key tables are `report/main_table_test.csv`, `report/paired_comparisons.csv` and `report/residual_vs_base.csv`; figures fig1–fig6 are in `report/`.

---

## 0. Pipeline checks (why the numbers can be trusted)

- **Local = Colab, exactly.**
  - The PC re-ran pre-processing and the simulator. The snapshot counts, trade counts and valid shares are identical on all 12 days.
  - The mean test PnL of all 56 (scenario, policy) baseline pairs equals the Colab run to $0.000000 (`report/crosscheck_colab_vs_local.csv`).
- **The residual agent's base is verified.** With a zero action, the residual policy reproduces Avellaneda–Stoikov (γ = 1e-4) quotes exactly.
- **Same episodes for everyone.** RL agents and benchmarks are scored by the same batched numba evaluator on the same 424 episodes. All comparisons are therefore paired.
- **RL protocol:**
  - PPO (stable-baselines3), 8 parallel environments, 3 M environment steps per run.
  - 3 seeds × 9 configurations = 27 runs.
  - The checkpoint is selected by validation PnL (6 checkpoints per run, on the 2 validation days). The test set is touched once.
  - Training took 52 minutes on 6 CPU processes, at about 5 k steps/s each.

## 1. Headline result

> **Under realistic (queue-aware) execution, not one of 48 policies has a positive mean test PnL:**
> - 39 classical benchmark settings,
> - 9 RL configurations × 3 seeds.
>
> **Under the paper's optimistic fills, 13 of the same 48 look profitable.** That includes four of the RL agents and the signal-skewed Avellaneda–Stoikov rule (+$3.23 per episode, 95% of episodes winning).

| Policy (test) | S0 optimistic | S1 queue | S2 rebate | S3 retail | fills/ep (S0 → S1) |
|---|---|---|---|---|---|
| Do nothing | 0 | **0** | **0** | **0** | 0 |
| AS* (γ tuned on val → 0.1) | −0.002 | −0.002 | −0.018 | −0.037 | 0.08 → 0.07 |
| AS-skew, γ=1e-4, β=4 (S0-tuned) | **+3.23** [2.97, 3.51] | −1.63 | −1.22 | −5.32 | 160 → 20 |
| Fixed at touch (Fixed_1) | −9.91 | −12.87 | −8.08 | −42.70 | 1509 → 172 |
| Symmetric ±100 ticks | −1.24 | −1.22 | −1.59 | −5.37 | 17 → 17 |
| R0 paper replication, trained in S0 | −0.31 | −0.40 | −0.39 | −1.52 | 48 → 5 |
| R1 paper replication, trained in S1 | −0.19 | −0.20 | −0.26 | −1.03 | 17 → 4 |
| R2 agent state only (inventory, time) | −0.08 | **−0.08** | −0.15 | −0.52 | 1.7 → 1.7 |
| R3 hand-crafted features | −0.31 | −0.94 | −1.89 | −4.89 | 37 → 13 |
| R4 `dir`-pretrained encoder | **+0.95** | −0.57 | −1.24 | −3.19 | 118 → 9 |
| R5 `mm`-pretrained encoder | **+1.03** | −0.56 | −1.28 | −3.35 | 101 → 9 |
| R6 hand + `mm` encoder | +0.05 | −0.88 | −1.70 | −5.04 | 84 → 15 |
| R7 residual on AS (hand + `mm`) | **+0.29** | −0.52 | −0.65 | −1.86 | 127 → 6 |
| R8 = R6 with the paper's reward | −0.52 | −0.84 | −1.67 | −4.37 | 43 → 12 |

USD per 10-minute episode, 3-seed mean for the RL rows. The best non-trivial policy in each realistic column is the one that trades least.

**Why (economic mechanism, same as in the baseline study):**
- BTCUSDT perp is a *very small-tick* market. One tick is 0.1 USDT ≈ 0.013 bp, while the 250 ms volatility is about 28 ticks.
- A resting quote is hit mostly when the price runs through it and keeps going. That is adverse selection.
- Every trading policy has a 10-second markout of −0.8 to −1.0 bp under queue fills. Spread capture earns only a few hundredths of a bp per fill.
- PPO discovers this: under S1 the agents learn to quote far away and trade rarely (1.7–15 fills per episode, against 172 for touch quoting).
  - They lose $0.08–0.94 per episode, against $1.2–12.9 for the active classical baselines.
  - None crosses zero. All 27 individual runs (not just the seed means) are negative in S1, S2 and S3.

---

## 2. Contribution A: execution realism changes the conclusions (strongest result)

1. **Optimistic fills manufacture profits.**
   - 13 of 48 policies are profitable in S0; 0 of 48 in S1.
   - The fill model alone changes the *sign* of the result for AS-skew, R4, R5, R6 and R7 (fig 4, fig 6).
2. **Mechanism.** Optimistic fills hand out extra fills, and the extra ones are exactly the benign fills a back-of-queue order would never get.
   - Touch fills are ×8.8 in S0 versus S1 for Fixed_1. Total fills are ×3–23 for the RL agents that trade (R2 barely trades: ×1).
   - Markout improves from about −0.9 bp (S1) to about 0 bp (S0). For AS-skew it is −1.05 bp in S1 and +0.23 bp in S0.
   - A weak directional signal (R² ≈ 0.02 at 10 s) then looks like alpha.
3. **Training in the realistic simulator matters.**
   - The paper agent trained under S1 (R1) beats the identical agent trained under S0 (R0) in every scenario, *including S0 itself*.
   - Paired S1 difference R0 − R1 = −0.21 [−0.30, −0.13].
   - R0 learns to quote near the touch (48 fills per episode in S0). Under real queues that policy collapses.
4. **Rank stability.** Across the 39 benchmark settings, the Spearman rank correlation between S0 and S1 PnL is only 0.63. Hyper-parameters tuned in an optimistic simulator are therefore poorly ranked for live use.

**Fees (S2, S3).**
- A −0.5 bp maker rebate helps touch quoting (Fixed_1 from −12.9 to −8.1). It does not rescue anyone, because the 4 bp taker liquidation at the end costs more for agents that hold inventory.
- Retail fees (S3) multiply every loss by 2–5×.
- Market making on BTCUSDT at this latency is only conceivable for top-tier fee accounts.

## 3. Contribution B: state representation (hand-crafted vs deep LOB encoder)

Paired differences under S1 (positive = first policy better):

| Comparison | S1 | S2 | S3 |
|---|---|---|---|
| R2 agent-only − R3 hand-crafted | **+0.87** [0.59, 1.16] | +1.74 | +4.37 |
| R3 hand-crafted − R5 `mm` encoder | −0.38 [−0.78, 0.01] | **−0.61** [−1.00, −0.20] | **−1.54** [−1.99, −1.13] |
| R6 hand + mm vs R5 mm alone (unpaired means) | −0.88 vs −0.56 | −1.70 vs −1.28 | −5.04 vs −3.35 |

- **More market information made the agent trade more and lose more.**
  - The agent that sees only its inventory and time (R2) is the best RL agent under realistic fills. It is nearly flat at −$0.08 per episode.
  - Adding 23 hand-crafted microstructure features (R3) makes it trade 8× more and lose 12× more.
  - This is consistent with overfitting to the 7 non-stationary training days rather than under-training. The best validation checkpoints come early for R3 and R8 (0.5–2 M of 3 M steps) and for R6 seed 0 (0.5 M). Seed spread is also large (R3 in S1: −0.49 / −1.52 / −0.82).
- **The encoder beat the hand-crafted features inside RL**, even though a linear probe on the hand-crafted features beat the encoder at *prediction* (pre-training stage: fill AUC 0.769 vs 0.755).
  - R5 (`mm` encoder) is better than R3 in all three queue scenarios, significant in S2 and S3.
  - A plausible reading: the 64-d frozen embedding is smoother and lower-variance than the raw z-scored features, so PPO overfits it less.
- Combining both (R6) is no better than the encoder alone.

## 4. Contribution C: market-making-aware pre-training (`mm` vs `dir` objective)

- R4 (`dir` encoder) − R5 (`mm` encoder): S1 −0.01 [−0.24, 0.22]; S2 +0.05; S3 +0.16 [−0.09, 0.42]. **No detectable difference.**
- Pre-training the encoder to predict fills, volatility and flow did not help the downstream agent more than predicting the price direction did.
- Both encoders share the same CNN-attention backbone and the same overfitting after 0–1 epochs. The downstream policy uses the embedding the same way in both cases.
- The cleaner statement for the thesis: *the pre-training objective is second-order compared with the execution model and the amount of state.*

## 5. Contribution D: residual policy on top of Avellaneda–Stoikov

**R7 − its own base AS(γ = 1e-4), paired** (`report/residual_vs_base.csv`):

| | S0 | S1 | S2 | S3 |
|---|---|---|---|---|
| mean improvement | +2.06 [1.84, 2.30] | **+1.58** [1.32, 1.87] | +0.73 [0.56, 0.91] | +5.43 [4.62, 6.33] |
| episodes improved | 92% | 74% | 63% | 81% |

- **The residual agent reliably improves the classical model it sits on.** In S1 it cuts AS(1e-4)'s loss by 75%, from −$2.10 to −$0.52.
- It is also the **most stable of the agents that actually trade**. In S1 the seed s.d. of mean test PnL is $0.06, against $0.13–0.57 for R3–R6 and R8. Only the near-inactive R1 and R2 are tighter. It is the only RL configuration whose 3 seeds all have positive PnL in S0 *and* all lie within $0.07 of their mean in S1 (−0.58 / −0.46 / −0.52).
- Against the direct-action agent with the same state (R6), it is better in S1 (+0.36, CI [−0.04, 0.76], borderline) and clearly better in S2 (+1.05) and S3 (+3.18).
- It still loses against doing nothing. The residual can only skew and scale an AS quote, so it cannot "switch off" as completely as a direct policy can.

## 6. Contribution E: corrected reward (no double-counted trading PnL)

- R6 (corrected reward) − R8 (paper reward), paired:
  | Scenario | Mean diff | 95% CI |
  |---|---|---|
  | S1 | −0.03 | [−0.32, 0.29] |
  | S2 | −0.03 | |
  | S3 | **+0.67** | [0.35, 0.98] |
  | S0 | **+0.56** | [0.21, 0.94] |
- **The correction matters little under queue fills without fees.** Under queue fills the agents rarely trade, so the double-counted trading-PnL term is small.
- It matters where fills are frequent (S0) or costly (S3). The paper's reward counts the spread captured twice, which rewards fills for their own sake. With 2 bp maker fees, those extra fills cost money.
- In S0, R8 trades about half as much as R6 (43 vs 84 fills per episode) yet earns less. The extra reward for fills does not translate into better fills.

## 7. Replication of Guo, Lin & Huang (2023)

- The paper-style agent (paper state, paper action of bias + spread, paper reward) trains without problems. Under the paper's own optimistic, no-fee assumptions (R0 in S0) it still loses (−$0.31 per episode).
- The reported profitability does not transfer from Chinese A-shares to BTCUSDT perp. There, the tick is about 5–10 bp, so spread capture dominates volatility. Here the tick is 0.013 bp, the opposite regime.
- This is a statement about the *market regime and execution model*, not about the RL method.

## 8. Other observations

- **Day effects:** every policy loses least on the quiet test day 2026-11-01 (fewer fills). The busiest day, 2026-09-01, carries most of the losses (`report/pnl_by_day_S1.csv`).
- **Validation is noisy:** with 2 validation days, best-checkpoint selection is noisy. Validation PnL is negative for 25 of 27 runs, and slightly positive for 2 runs at their 0.5 M checkpoint. The realistic-scenario conclusions are robust anyway: every individual run is negative in S1–S3. In S0, R4 and R7 are positive for all 3 seeds, while R3, R5, R6 and R8 vary in sign across seeds.
- **Inventory:** the RL agents keep mean absolute inventory at 0.3–3.3 lots (cap 10). R2, the paper action space (R0, R1) and the residual (R7) hold the least (< 0.5 lots). The feature-rich direct agents hold the most (R3: 3.3 lots).

## 9. What this means for the thesis (one paragraph)

The project replicates a deep-RL market maker and extends it along five axes on a liquid crypto perpetual. The main empirical message is negative but robust and well-explained: at 250 ms latency in a small-tick market, a back-of-queue market maker is adversely selected. No learned or classical policy beats inaction once fills are modelled realistically. The paper's optimistic fill model hides this completely and even makes weak signals look profitable.

The positive methodological findings:
- (A) Execution realism changes both the sign and the ranking of results, so agents must be trained, not just evaluated, in a realistic simulator.
- (D) A residual RL layer reliably and stably improves its classical base model.
- (B) Within RL, a compact pre-trained embedding generalises better than a wide hand-crafted feature set. More state is not better under non-stationarity.
- (E) The paper's reward double-counts the spread, which matters exactly where fills are frequent or costly.
- (C) The pre-training objective is a second-order factor.

## 10. Limitations and possible extensions

- 12 sample days in total (free data tier). Only 3 test days; results are per-episode, not per-day, significant.
- The simulator has no market impact or hidden liquidity, and queue position beyond the visible depth is approximated. A 250 ms decision grid with no latency below that.
- Frozen encoders, with no end-to-end fine-tuning.
- One order size and one instrument.
- Natural extensions:
  - a lower-latency grid (50 ms) to test whether adverse selection falls;
  - a large-tick contract, or a less liquid altcoin perp, to test the tick-size hypothesis directly;
  - an explicit "do not quote" action;
  - risk-sensitive objectives.
