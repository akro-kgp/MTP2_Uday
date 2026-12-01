# Walkthrough: Deep reinforcement learning for market making, under realistic execution

*A plain-language guide to the whole project, from the problem to the results. It assumes you know deep learning reasonably well, but very little about market making or reinforcement learning (RL). Every finance or RL term is explained the first time it appears; there is also a glossary at the end.*

Contents

1. [The problem](#1-the-problem)
2. [Background you need](#2-background-you-need)
3. [Literature review](#3-literature-review)
4. [Our research questions (contributions A–E)](#4-our-research-questions-contributions-ae)
5. [Methods](#5-methods)
6. [Results](#6-results)
7. [What it all means](#7-what-it-all-means)
8. [Limitations and future work](#8-limitations-and-future-work)
9. [Glossary](#9-glossary)
10. [Where everything lives](#10-where-everything-lives)

---

## 1. The problem

### 1.1 What is a market maker?

Think of a **currency exchange booth** at an airport. The booth:

- **buys** dollars from travellers at ₹82 (its *bid* price),
- **sells** dollars to travellers at ₹84 (its *ask* price).

The booth doesn't care where the dollar is going. It earns the ₹2 gap, the **spread**, every time one person sells to it and another buys from it. That is market making: **always stand ready to buy slightly below and sell slightly above the current price, and earn the difference.**

On electronic exchanges, market makers do exactly this with computer programs. They place a buy order slightly below the current price and a sell order slightly above it, thousands of times a day.

### 1.2 Why it is hard: two risks

If market making were only "earn the spread", everyone would do it. Two things go wrong.

**Risk 1: inventory risk.** Suppose many travellers sell dollars to the booth and nobody buys. The booth is now holding a pile of dollars (**inventory**). If the dollar falls before the booth can sell them, it loses money, possibly much more than all the spreads it earned.

**Risk 2: adverse selection (the important one in this project).** Suppose some travellers *know* the dollar is about to crash, for example because they've seen the news first. They rush to sell to the booth. The booth happily buys, the dollar crashes, and the booth loses. The booth trades most often with exactly the people who know more than it does. Its trades are "adversely selected": the fills it gets are biased towards the bad ones.

> A market maker's profit = **spread captured** − **losses from price moves on the inventory it holds** − **fees**.
> The middle term is usually driven by adverse selection.

### 1.3 The decision a market maker makes

At every moment the market maker decides **where to put its buy quote and its sell quote**:

- **Close to the current price (tight):** many fills and more spread income, but also more exposure to informed traders.
- **Far from the price (wide):** few fills, which is safe but earns almost nothing.
- **Skewed:** if it already holds too much inventory, it can move both quotes down. Its sell quote becomes more attractive (so it sheds inventory) and its buy quote less attractive.

This is a **sequential decision problem under uncertainty**. That's why people apply reinforcement learning to it.

### 1.4 What this thesis is about, in one sentence

> A 2023 paper (Guo, Lin & Huang) trained a deep RL agent that reads the raw order book and makes markets profitably. **We rebuilt it on Bitcoin futures data and asked: does it still work when the simulation of order execution is made realistic? And which design choices really matter?**

---

## 2. Background you need

### 2.1 The limit order book (LOB)

An exchange keeps a list of everyone's resting buy and sell orders. This list is the **limit order book**. A small example (BTC futures, price in USDT):

| Bids (people wanting to buy) | | Asks (people wanting to sell) | |
|---|---|---|---|
| **price** | **size (BTC)** | **price** | **size (BTC)** |
| 77 500.0 | 3.2 | 77 500.1 | 1.5 |
| 77 499.9 | 0.4 | 77 500.2 | 0.8 |
| 77 499.8 | 1.1 | 77 500.3 | 2.0 |
| … | … | … | … |

- **Best bid** = 77 500.0 (highest buy price), **best ask** = 77 500.1 (lowest sell price). Together they are called **the touch**.
- **Mid price** = average of the two = 77 500.05.
- **Spread** = 0.1 USDT here.
- **Tick** = the smallest allowed price step. For BTCUSDT futures that's 0.1 USDT. Prices are always multiples of the tick.
- **Levels**: each price row is a level. We use the top 10 or 25 levels on each side.

There are two kinds of orders:

- A **limit order** says "buy 0.01 BTC at 77 499.9 or better". It waits in the book. The person who places it is a **maker** (they *make* liquidity).
- A **market order** says "buy 0.01 BTC now at whatever price". It trades immediately against resting orders. The person who sends it is a **taker** (they *take* liquidity).

A market maker uses **limit orders**, so it is the one being traded against.

### 2.2 The queue: why "my price was touched" does not mean "I got filled"

At each price level, orders wait in a **queue, first come first served**. If you place a buy order at 77 500.0 and 3.2 BTC is already waiting there, **you are at the back of a 3.2 BTC queue**. You get filled only after 3.2 BTC of sell market orders have arrived at that price, or if the price drops through your level.

This detail is the heart of contribution A:

- **Optimistic fill model** (used by many papers, including our base paper): "If any trade happens at my price, I get filled."
- **Queue-aware fill model** (ours): "I get filled only after the queue ahead of me is eaten, or if the price trades through my level."

Why does it matter so much? The times when the queue ahead of you gets fully eaten are exactly the times when a big wave of selling is hitting the market, i.e. when the price is about to drop. The optimistic model gives you lots of extra "easy" fills that in reality would go to the people ahead of you in the queue.

### 2.3 Fees

Exchanges charge a percentage of the traded value. **bp** (basis point) = 0.01%.

- A **maker fee** is paid when your resting order is filled. Large market makers often get a negative maker fee, a **rebate**: the exchange pays them.
- A **taker fee** is paid when you send a market order. It is always positive and higher.

### 2.4 Two numbers that judge a market maker

- **PnL** (profit and loss): money made or lost. We report USD per 10-minute episode.
- **Markout**: after each fill, how far the price moves in the next 10 seconds, measured from the market maker's point of view. For example, you bought and the price then fell by 1 bp: markout = −1 bp. **A negative average markout = adverse selection.**

### 2.5 Reinforcement learning, for someone who knows deep learning

In supervised DL you have inputs *x* and correct labels *y*, and you minimise a loss. In **RL there are no labels**. An **agent** interacts with an **environment** and learns from a numerical **reward**.

The loop, once every 250 ms in our case:

```
observe state s_t  →  policy network π(a | s_t) outputs action a_t  →  environment moves forward
      ↑                                                                    │
      └──────────────  new state s_{t+1}  and reward r_t  ←────────────────┘
```

| RL term | In our project | DL analogy |
|---|---|---|
| **State** *s* | what the agent sees: its inventory, time left, plus market information (features or an encoder embedding) | the input vector |
| **Action** *a* | where to place the buy and sell quotes (2 numbers in [−1, 1], mapped to prices) | the network's output |
| **Reward** *r* | change in profit, minus a penalty for holding inventory | something like a (negative) per-step loss, but delayed and noisy |
| **Episode** | one 10-minute trading session (2 400 steps) | one "sequence" |
| **Policy** π | the neural network mapping state → action | the model |
| **Goal** | maximise the total reward over the episode | minimise the loss |

The difficulty compared with supervised learning: an action's consequences show up **later** (a fill now may lose money 10 seconds later). The agent must work out which actions were responsible: the **credit-assignment** problem.

**PPO (Proximal Policy Optimisation)**, the algorithm we use, works like this:

1. Run the current policy for a while and collect (state, action, reward) experience.
2. Estimate for each action whether it turned out **better or worse than average**. This is the "advantage", computed with a second network, the **critic**, which predicts expected future reward.
3. Update the policy by gradient ascent to make better-than-average actions more likely, but **clip** the update so the policy cannot change too much in one step. That clipping is the "proximal" part and is what makes PPO stable.

So PPO is essentially **policy-gradient training with a trust region**: two MLPs (actor and critic) trained with Adam on self-generated data.

### 2.6 The classical (non-learning) solution: Avellaneda–Stoikov

Before RL, mathematicians solved a simplified version of market making on paper. **Avellaneda & Stoikov (2008)** assume:

- the price moves randomly (Brownian motion with volatility σ),
- a quote at distance δ from the mid gets filled at random times, with intensity **A·e^(−κδ)**. Quotes further away are filled exponentially less often.

Their solution has two intuitive parts:

1. **Reservation price** = mid − (inventory) × γσ²(time left). If you hold a long position, shift your whole quote pair **down** to sell it off. γ is the **risk aversion**: higher γ means more nervous about inventory.
2. **Optimal spread** = γσ²(time left) + (2/γ)·ln(1 + γ/κ). Quote wider when the market is volatile or when you are risk-averse.

**GLFT** (Guéant, Lehalle & Fernandez-Tapia, 2013) is a refined version with inventory limits. These formulas are our main classical **benchmarks**.

---

## 3. Literature review

The literature this project builds on falls into four groups.

### 3.1 Classical market-making models (the theory)

| Paper | What it says | How we use it |
|---|---|---|
| **Avellaneda & Stoikov (2008)**, Quantitative Finance | Closed-form optimal quotes with inventory risk (above) | Benchmark "AS"; also the base of our residual agent (contribution D) |
| **Guéant, Lehalle & Fernandez-Tapia (2013)**, Math. & Financial Economics | Solves the same problem with an inventory cap; gives approximations used in industry | Benchmark "GLFT" |
| **Cartea, Jaimungal & Penalva (2015)**, *Algorithmic and High-Frequency Trading* (book) | Textbook treatment of market making with adverse selection and trading signals | Background theory for the thesis |

**Limitation of this group:** the models assume simple, stable markets (constant volatility, random fills that don't depend on anything). Real order flow is clustered and informed.

### 3.2 Reinforcement learning for market making

| Paper | Main idea | Relevance |
|---|---|---|
| **Spooner et al. (2018)**, AAMAS | First well-known RL market maker on real order book data. Key insight: **reward design matters**. They dampen the reward from inventory gains so the agent doesn't learn to speculate. | Our corrected reward (contribution E) uses their asymmetric dampening idea |
| **Spooner & Savani (2020)**, IJCAI | Train against an adversary that controls the market, giving a more robust agent | Shows robustness/non-stationarity is a known issue |
| **Sadighian (2019)** | PPO/A2C agents on crypto order books; compares many reward functions | Crypto + PPO precedent |
| **Gašperov & Kostanjčar (2021)**, IEEE Access | Deep RL market maker that uses predictive signals | Precedent for adding signals to the state (contribution B) |
| **Falces Marín et al. (2022)**, PLOS ONE | RL **adjusts the Avellaneda–Stoikov formula** instead of choosing prices from scratch; tested on BTC data | Inspiration for our residual policy (contribution D) |
| **Gašperov et al. (2021)**, survey, Mathematics | Reviews RL market making; the main open problem is that methods assume a **stationary** market | Our results confirm this problem (section 6.5) |
| **Guo, Lin & Huang (2023)**, arXiv 2305.15821 | **Our base paper** (see 3.4) | We replicate and extend it |

### 3.3 Deep learning on order books (the "DL" side)

| Paper | Main idea | Relevance |
|---|---|---|
| **Zhang, Zohren & Roberts (2019)**, *DeepLOB* | CNN + Inception + LSTM on the raw 10-level book to predict price direction | Our encoder follows this design (with attention instead of the LSTM) |
| **Ntakaris et al. (2018)**, FI-2010 | Standard benchmark dataset for order-book prediction | Context: most DL-on-LOB work is about *prediction*, not *trading* |
| **Prata et al. (2024)**, LOBCAST | Re-tests 15 deep LOB models: **all lose much of their accuracy on new data** | Warns that deep LOB predictors are fragile; consistent with our encoder results |
| **Cont, Kukanov & Stoikov (2014)** | Short-term price moves are roughly linear in **order flow imbalance (OFI)** | OFI is one of our hand-crafted features |
| **Stoikov (2018)**, micro-price | A better "fair price" than the mid, adjusted by queue imbalance | Micro-price is one of our hand-crafted features |

### 3.4 The base paper: Guo, Lin & Huang (2023)

What they do:

1. **Encoder ("Attn-LOB"):** a CNN + attention network reads the last 50 snapshots of the top 10 levels of the order book. It is **pre-trained** to predict whether the price goes up, stays flat, or goes down.
2. **RL agent (PPO):** the state is the encoder output plus "market state" features and the agent's own inventory. The action is two numbers: a **bias** (how far to shift quotes against inventory) and a **spread** (how wide to quote).
3. **Reward:** change in profit (dampened) + trading profit − inventory penalty.
4. **Result:** the agent beats Avellaneda–Stoikov and simple fixed strategies on Chinese stock data.

What we question:

- **Execution:** fills are optimistic (any trade at your price fills you) and fees are ignored.
- **The reward double-counts profit:** "change in profit" already includes the trading profit, and they add the trading profit again.
- **Pre-training target:** "will the price go up?" is not what a market maker really needs. It needs "will my quote get filled?" and "how risky is the next minute?".
- **Is the deep encoder necessary?** Cheap hand-crafted signals may do as well.
- **Learning from scratch vs refining a known formula.**

### 3.5 The gap we fill

Most RL market-making papers test in simulators with **optimistic fills** and **no fees**, on **one** state design. Nobody has checked systematically how much of the claimed profit survives realistic queue-aware execution, or which design choices matter once it does. That is our thesis.

---

## 4. Our research questions (contributions A–E)

| ID | Name | Question | How we test it |
|---|---|---|---|
| **A** | Realistic execution | Do results survive queue-aware fills and real fees? | Score *every* policy under 4 execution scenarios S0–S3; train the paper agent under both optimistic and realistic fills |
| **B** | State representation | Does the deep order-book encoder beat cheap hand-crafted features? | RL agents with 5 different states: inventory only / hand-crafted / encoder (dir) / encoder (mm) / both |
| **C** | Market-making-aware pre-training | Is an encoder pre-trained on "will my quote fill, how volatile, which way is flow going" better than one pre-trained on price direction? | Compare the `mm` encoder with the `dir` encoder, inside RL and with a linear probe |
| **D** | Residual policy | Is it better for RL to **adjust** Avellaneda–Stoikov than to choose prices from scratch? | Residual agent vs direct agent with the same state |
| **E** | Corrected reward | Does removing the double-counted profit change behaviour? | Same agent trained with the paper's reward vs ours |

---

## 5. Methods

The pipeline has four stages:

```
 Raw data ─► (1) Pre-process ─► (2) Pre-train encoders ─► (3) Simulator + benchmarks ─► (4) RL agents ─► Report
             250 ms grid          Colab GPU                 numba, CPU                    PPO, CPU
```

### 5.1 Data

- **Source:** Tardis.dev free samples (the first day of every month is free).
- **Market:** Binance USD-M perpetual futures, **BTCUSDT**, one of the most liquid markets in the world. A *perpetual future* is a contract that tracks the Bitcoin price and never expires; for our purposes, treat it as "Bitcoin".
- **What we have for each day:**
  - **order-book snapshots**, top 25 levels on each side, a new snapshot every 26–52 ms (about 2 million per day);
  - **all trades**, with price, size and whether the buyer or the seller was the aggressor (1–7 million per day).
- **12 days:** 2025-12-01 to 2026-11-01. Split **by day, in time order** (never shuffle time series):
  - **Train:** 7 days (Dec–Jun) — used to fit everything.
  - **Validation:** 2 days (Jul, Aug) — used to choose hyper-parameters and checkpoints.
  - **Test:** 3 days (Sep, Oct, Nov) — touched once, at the end.

Some useful numbers about this market:

- Price ≈ 77 500 USDT and tick = 0.1 USDT. So **one tick ≈ 0.013 bp**, a tiny fraction of the price.
- Typical price movement in 250 ms ≈ **28 ticks**. The price moves many ticks between two decisions.

Keep these two numbers in mind: they explain most of the results.

### 5.2 Pre-processing

1. **Time grid:** we make decisions every **250 ms**. For each grid point we take the last order-book snapshot at or before that time. That gives about 345 000 steps per day.
2. **Encoder input:** for the last 50 steps (12.5 s), the top 10 levels × (price distance from the touch, log size) on each side. That is a **50 × 40 "image"**, like a 1-channel picture for the CNN.
3. **23 hand-crafted features**, the textbook microstructure signals: spread, order-book imbalance at several depths, micro-price offset, order flow imbalance (OFI), trade flow imbalance, recent returns, realised volatility at several horizons, RSI, trade counts and depth.
4. **Labels for pre-training** (section 5.3).

**A bug worth telling in the viva.** The first version computed price changes with floating-point cumulative sums over a whole day. Tiny rounding errors (about 10⁻¹²) meant "no change" windows were often labelled "up" or "down". This happened to 38% of them on synthetic tests. Fix: do all price arithmetic in **integer ticks**. After the fix, 47.1% of 2.5-second windows have *exactly* zero mid-price change. That is itself a sign of how this market behaves: the price is either still, or it jumps by many ticks.

### 5.3 Stage 2: pre-training the order-book encoder (contributions B and C)

**Architecture ("Attn-LOB")**, a DeepLOB-style network:

```
50×40 input ─► CNN blocks (combine price & size, then bid & ask, then levels)
            ─► Inception module (parallel 3-, 5-step convolutions + pooling)
            ─► linear projection to 64-d per time step + positional embedding
            ─► Transformer encoder layer (4-head self-attention)
            ─► [last step ; mean over steps] ─► 64-d embedding  ─► task head
```

We train **two encoders** with the same backbone but different targets:

| Encoder | Target | Type |
|---|---|---|
| `dir` (paper) | Will the mid price be down / flat / up in 2.5 s? | 3-class classification |
| `mm` (ours, contribution C) | (a) Would a quote at distance d = 0, 2, 5, 10, 20, 50, 100 ticks get filled within 10 s, on the bid and on the ask? (14 binary targets, computed with the **same queue model** as the simulator) (b) future 10 s volatility (c) future trade flow imbalance | multi-task: 14 × binary + 2 × regression |

- **Training:** Google Colab GPU, Adam, mixed precision, early stopping on validation loss.
- **Linear probe:** a plain linear/logistic model on the 23 hand-crafted features, fitted to the same targets. It answers "how much does the deep network add beyond simple features?"
- **After training:** the encoders are **frozen**. Their 64-d embeddings plus head outputs are precomputed for every step of every day and stored on disk. RL then uses them as fixed input features. This is cheaper than end-to-end training and is also what the paper does.

### 5.4 Stage 3: the market simulator

RL needs an environment to practise in. We replay the **real recorded market** and insert our hypothetical market maker into it.

**Each 250 ms step:**

1. The agent chooses a bid price and an ask price (one order of **0.01 BTC ≈ $775** each).
   - Orders are **post-only**: a quote that would cross the market is pushed back to the touch.
   - The **inventory cap** is ±0.1 BTC (10 lots); beyond it, the quote on that side is pulled.
2. The simulator replays the real trades that happened during the next 250 ms and decides whether our quotes were filled. It uses one of the **fill models** below.
3. Inventory, cash and fees are updated.

**Episode:** 10 minutes = 2 400 steps. At the end, any leftover inventory is closed with a market order (paying the taker fee). The test set has **424 episodes** (3 days, non-overlapping, skipping periods with stale data).

**Queue model (contribution A), simplified:**

- When we place a quote at a price, we join the **back** of the queue that is visible there.
- Real trades at our price first eat the queue **ahead of us**; only the rest can fill us.
- If the price trades **through** our level (e.g. trades happen below our buy price), we are filled.
- If the visible queue shrinks (people cancel), our position improves accordingly.
- If we keep the same price next step, we **keep our place** in the queue.

**The four scenarios** (every policy is scored under all four):

| Scenario | Fills | Maker fee | Taker fee | Meaning |
|---|---|---|---|---|
| **S0** | optimistic | 0 | 0 | the base paper's assumptions |
| **S1** | queue-aware | 0 | 0 | realistic fills, no fees |
| **S2** | queue-aware | −0.5 bp (rebate) | 4 bp | a professional market maker's fee deal |
| **S3** | queue-aware | 2 bp | 5 bp | an ordinary retail account |

The simulator is written in **numba** (compiled Python). That makes it fast enough to run about 5 000 RL steps per second on a CPU.

### 5.5 Benchmarks (the classical policies)

| Name | What it does |
|---|---|
| **DoNothing** | never quotes. PnL is always 0. *The bar any market maker must clear.* |
| **Fixed_1** | always quotes at the touch (best bid / best ask) |
| **Sym_k** | quotes mid ± k ticks (k = 1 … 100) |
| **Random** | random distances |
| **AS(γ)** | Avellaneda–Stoikov with risk aversion γ |
| **GLFT(γ)** | Guéant–Lehalle–Fernandez-Tapia with risk aversion γ |
| **AS-skew(γ, β)** | AS, but the quote centre is shifted by β × (a linear regression forecast of the next 10 s price move from the hand-crafted features). A *signal-aware* classical policy. |

- **Calibration:** the parameters σ (volatility), A and κ (how fast fill probability decays with distance) are estimated on the **train** days.
  - Result: σ ≈ 27.9 ticks per step; fill probability ≈ 0.074 · e^(−0.019 × distance) per step.
  - The exponential fits extremely well (R² = 0.996).
- **Tuning:** γ and β are chosen on the **validation** days separately for each scenario. Those picks are marked with a * (e.g. AS*).

### 5.6 Stage 4: the RL agents

**State options (contribution B):**

| State | Contents | Size |
|---|---|---|
| `agent` | inventory, time left in the episode | 2 |
| `hand` | agent + 23 hand-crafted features | 25 |
| `dir` | agent + `dir` encoder embedding (64) + its 3 class probabilities | 69 |
| `mm` | agent + `mm` encoder embedding (64) + its 16 predictions | 82 |
| `hand_mm` | agent + hand-crafted + `mm` encoder | 105 |
| `paper` | agent + `dir` encoder + 9 "market state" features (volatility, flow, RSI), as in the base paper | 78 |

**Action options (contribution D).** The network always outputs 2 numbers in [−1, 1]. They are turned into prices in one of three ways:

| Action type | Number 1 | Number 2 |
|---|---|---|
| `paper` | a **bias** 0–100 ticks that shifts quotes against the current inventory | a **total spread** 0–500 ticks, symmetric |
| `direct` | a free **centre shift** ±100 ticks | a **half-spread** 0–250 ticks |
| `residual` | a centre shift ±100 ticks **added to the Avellaneda–Stoikov quotes** | a multiplier ×¼ … ×4 on the AS spread |

For `residual`, an output of (0, 0) gives back **exactly** the AS(γ = 10⁻⁴) quotes. The agent only learns *corrections* to a sensible starting point.

**Reward options (contribution E).** All terms are measured in "ticks × lots" so that numbers are about 1, which is good for training.

- **Paper reward:** `r = ΔPnL − max(0, η·ΔPnL) + TradingPnL − ζ·inventory²`
  - ΔPnL = change in marked-to-market profit this step. This *already includes* the spread earned from fills.
  - TradingPnL = the spread earned from fills this step, **added a second time**.
  - The max(0, η·ΔPnL) term damps profits but not losses, with η = 0.5. It discourages gambling on price direction.
- **Corrected reward (ours):** `r = ΔPnL − max(0, η·HoldingPnL) − ζ·inventory²`
  - No double counting.
  - Only the *inventory-holding* gains are damped (the Spooner et al. idea). The agent is rewarded for earning the spread, not for betting on direction.

**The 9 configurations we train** (each with 3 random seeds, so 27 runs):

| Config | State | Action | Reward | Trained under | Tests |
|---|---|---|---|---|---|
| R0 | paper | paper | paper | S0 (optimistic) | replication of the base paper |
| R1 | paper | paper | paper | S1 (queue) | A: does training in the realistic simulator help? |
| R2 | agent | direct | corrected | S1 | B: no market information at all |
| R3 | hand | direct | corrected | S1 | B: hand-crafted features |
| R4 | dir | direct | corrected | S1 | B/C: paper-style encoder |
| R5 | mm | direct | corrected | S1 | B/C: our market-making encoder |
| R6 | hand_mm | direct | corrected | S1 | B: everything |
| R7 | hand_mm | **residual** | corrected | S1 | D (compare with R6) |
| R8 | hand_mm | direct | **paper** | S1 | E (compare with R6) |

**Training details:**

- PPO from stable-baselines3; actor and critic are MLPs with 2 × 128 hidden units.
- 8 parallel environments; observations and rewards are normalised with running statistics.
- Learning rate 3·10⁻⁴; discount γ = 0.99; 3 million steps per run (about 208 hours of simulated trading).
- Each training episode starts at a random time on a random **training** day.
- Every 500 000 steps the agent is evaluated on the **validation** days, and the best checkpoint is kept, like early stopping.
- The kept checkpoint is evaluated **once** on the test days, under all four scenarios.
- All 27 runs took **52 minutes** on 6 CPU processes.

### 5.7 How we compare policies fairly (statistics)

- **Same episodes for everyone.** Every policy, classical or RL, trades exactly the same 424 test episodes. So we can compare two policies **episode by episode** (a *paired* comparison). This removes most of the market noise: both see the same crash or the same calm.
- **Bootstrap confidence intervals:** resample the 424 episodes with replacement 2 000 times and take the 2.5% and 97.5% quantiles of the mean. If a 95% CI excludes 0, the difference is unlikely to be luck.
- **Seeds:** RL results are averaged over 3 training seeds, and we report how much the seeds disagree.
- **Sanity check:** the whole pipeline was run twice, once on Colab and once on the local PC. All 56 baseline results agree to the cent.

---

## 6. Results

### 6.1 Pre-training: does the deep encoder learn anything?

Test-set results (unseen days):

| Target | Deep encoder | Linear model on 23 hand-crafted features |
|---|---|---|
| Direction (3-class), accuracy | 0.660 | **0.672** |
| Direction, macro-F1 | **0.579** | 0.576 |
| Fill prediction, mean AUC (14 targets) | 0.755 | **0.769** |
| Future volatility, R² | 0.199 | **0.283** |
| Future flow imbalance, R² | 0.041 | **0.084** |

- The encoders do learn: an AUC of 0.755 is well above chance (0.5).
- But **a simple linear model on hand-crafted features is as good or better on every target.** In other words, at the prediction stage the deep network adds nothing over textbook features.
- Both encoders **overfit after 0–1 epochs**: validation loss starts rising almost at once. The 12 days are very different from each other (quiet days have 1 M trades, busy days 3–7 M), so patterns learned on some days don't carry over. This matches the LOBCAST finding (section 3.3).

### 6.2 Classical benchmarks: everyone loses

Under realistic fills without fees (S1), USD per 10-minute episode:

| Policy | PnL | Fills/episode |
|---|---|---|
| Fixed_1 (quote at the touch) | −12.87 | 172 |
| AS(γ = 10⁻⁴) | −2.10 | 29 |
| GLFT(γ = 10⁻⁴) | −4.01 | 59 |
| Sym_100 (quote ±100 ticks away) | −1.22 | 17 |
| AS* (γ tuned on validation = 0.1) | −0.002 | 0.07 |
| DoNothing | 0 | 0 |

- **Under realistic fills (S1–S3), every classical setting loses money.** Under the optimistic S0, only some signal-skewed settings look profitable (section 6.4 explains why that is an illusion).
- When we tune γ on validation days, it picks the **most cautious setting**, which barely trades. The optimiser's honest answer is "don't play".

**Why? Adverse selection beats spread income by a huge margin.**

- If you quote at the touch, each fill earns about half a tick ≈ **0.0065 bp**.
- But after a fill, the price moves against you by about **0.8–1 bp** on average within 10 seconds (the markout). That is over 100× larger.
- Your quote gets hit almost only when the price is running through it and keeps going. With 250 ms between decisions, your quotes are always a little stale.

### 6.3 The headline result

**Under realistic fills, none of 48 policies makes money. Under optimistic fills, 13 of the same 48 do.** The 48 are 39 classical settings plus 9 RL agents.

Test PnL in USD per 10-minute episode (RL = mean of 3 seeds):

| Policy | S0 optimistic | S1 queue | S2 rebate | S3 retail |
|---|---|---|---|---|
| DoNothing | 0 | **0** | **0** | **0** |
| AS-skew (signal-aware classical) | **+3.23** | −1.63 | −1.22 | −5.32 |
| Fixed_1 | −9.91 | −12.87 | −8.08 | −42.70 |
| R0 paper agent, trained optimistic | −0.31 | −0.40 | −0.39 | −1.52 |
| R1 paper agent, trained realistic | −0.19 | −0.20 | −0.26 | −1.03 |
| R2 inventory+time only | −0.08 | **−0.08** | −0.15 | −0.52 |
| R3 hand-crafted | −0.31 | −0.94 | −1.89 | −4.89 |
| R4 `dir` encoder | **+0.95** | −0.57 | −1.24 | −3.19 |
| R5 `mm` encoder | **+1.03** | −0.56 | −1.28 | −3.35 |
| R6 hand + `mm` | +0.05 | −0.88 | −1.70 | −5.04 |
| R7 residual on AS | **+0.29** | −0.52 | −0.65 | −1.86 |
| R8 R6 with paper reward | −0.52 | −0.84 | −1.67 | −4.37 |

Things to notice:

- **The RL agents learn the right instinct.** Under realistic fills they trade much less: 1.7–15 fills per episode instead of 172 at the touch. They lose $0.08–0.94 per episode, against $1.2–12.9 for the classical policies that actively quote.
- **But none crosses zero.** All 27 individual runs lose money in S1, S2 and S3.
- The best RL agent under realistic fills is the one that **sees no market information at all** (R2). It basically learned to sit far away and trade very rarely.

### 6.4 Contribution A: realistic execution changes the conclusions

This is the strongest finding of the thesis.

1. **Optimistic fills turn losers into winners.** The signal-aware AS-skew policy makes +$3.23 per episode with optimistic fills, winning in 95% of episodes. With queue fills it loses $1.63. The same happens to RL agents R4, R5 and R7.
2. **Why?** With optimistic fills, the policy gets about **8× more fills**, and the extra fills are the "nice" ones. Average markout goes from about −1 bp (queue) to about 0 bp (optimistic). A weak predictive signal (it explains only 2% of the variance of the next 10 s price move) suddenly looks like a money machine.
3. **Training in the realistic simulator matters, not just testing in it.** The paper agent trained with optimistic fills (R0) learns to quote close to the touch. It does worse than the identical agent trained with queue fills (R1) in **every** scenario, even the optimistic one. The paired difference in S1 is −$0.21, with 95% CI [−0.30, −0.13].
4. **Rankings change too.** Across the 39 classical settings, the rank correlation between "how good under optimistic fills" and "how good under queue fills" is only 0.63. Tuning a strategy in an optimistic simulator picks the wrong strategy.
5. **Fees:**
   - A maker rebate (S2) helps quote-at-the-touch strategies (Fixed_1 improves from −12.9 to −8.1) but saves nobody.
   - Retail fees (S3) multiply losses by 2–5×.

> **Lesson:** if you evaluate a market maker with optimistic fills, you can "discover" profits that do not exist.

### 6.5 Contribution B: what should the agent see?

Paired differences (positive = first policy better), USD per episode:

| Comparison | S1 | S2 | S3 |
|---|---|---|---|
| R2 (no market info) − R3 (hand-crafted) | **+0.87** | +1.74 | +4.37 |
| R3 (hand-crafted) − R5 (`mm` encoder) | −0.38 (borderline) | **−0.61** | **−1.54** |

- **More information made the agent worse.**
  - Adding 23 market features (R3) made the agent trade about 8× more and lose about 12× more than the "blind" agent (R2).
  - The features let the agent fit patterns in the 7 training days that don't hold on new days. This is the **non-stationarity** problem from the survey (section 3.2).
  - The 3 seeds of R3 also disagree a lot (−0.49, −1.52, −0.82), another sign of overfitting.
- **Surprise: inside RL, the deep encoder beats the hand-crafted features.** R5 is better than R3, significantly so with fees. That is the *opposite* of the pre-training result (6.1), where hand-crafted features predicted better.
  - A plausible explanation: the encoder's 64-d embedding is smoother and lower-variance than 23 raw features. It gives PPO less noise to overfit to.
  - Takeaway: **"better prediction" ≠ "better decisions"**.
- Giving the agent both (R6) is not better than the encoder alone.

### 6.6 Contribution C: does market-making-aware pre-training help?

- R4 (`dir` encoder) vs R5 (`mm` encoder), paired difference in S1: −$0.01, 95% CI [−0.24, 0.22]. **No detectable difference** in any scenario.
- So the choice of pre-training target matters much less than the execution model and the amount of state. An honest negative result. A likely reason is that both encoders share the same backbone and the same early overfitting, so they end up with similar representations.

### 6.7 Contribution D: residual RL on top of Avellaneda–Stoikov

The residual agent R7 compared with its own starting point, AS(γ = 10⁻⁴), on identical episodes:

| | S0 | S1 | S2 | S3 |
|---|---|---|---|---|
| Improvement (USD/episode) | +2.06 | **+1.58** | +0.73 | +5.43 |
| Episodes improved | 92% | 74% | 63% | 81% |

All 95% CIs are well above zero.

- **RL reliably improves the classical formula.** In S1 it cuts AS's loss by 75%, from −$2.10 to −$0.52.
- It is the **most stable** of the agents that actually trade: its 3 seeds give −0.58, −0.46 and −0.52.
- It beats the from-scratch agent with the same inputs (R6) in S2 and S3 (+$1.05 and +$3.18), and probably in S1 (+$0.36, CI just touches 0).
- It still doesn't beat doing nothing, because it can only *adjust* AS and cannot fully switch off.

> **Lesson:** "RL on top of a known model" is a safer engineering choice than "RL from scratch".

### 6.8 Contribution E: fixing the reward

R6 (corrected reward) vs R8 (paper reward), paired:

| Scenario | Difference | Verdict |
|---|---|---|
| S1 (realistic, no fees) | −$0.03, CI [−0.32, 0.29] | no difference |
| S3 (retail fees) | **+$0.67**, CI [0.35, 0.98] | corrected better |
| S0 (optimistic) | **+$0.56**, CI [0.21, 0.94] | corrected better |

- The paper's reward pays the agent **twice** for every spread it captures, so it rewards fills for their own sake.
- When fills are rare (S1) that hardly matters.
- When fills are frequent (S0) or expensive (S3), the extra "fill-seeking" behaviour costs money.

### 6.9 Replication verdict for the base paper

- The paper-style agent trains without problems.
- But even under the paper's own optimistic, no-fee assumptions, it **loses money** on BTCUSDT (−$0.31 per episode).
- The paper used Chinese stocks. There, one tick is about **5–10 bp** of the price, so earning one tick of spread is a big deal compared with the price noise. On BTCUSDT one tick is **0.013 bp**, several hundred times smaller relative to the price, while the price moves about 28 ticks every 250 ms.
- **The paper's market is "large-tick"; ours is "small-tick".** In a small-tick market, spread income is tiny and adverse selection dominates.

---

## 7. What it all means

**The one-paragraph story of the thesis:**

> We rebuilt a published deep-RL market maker on Bitcoin futures and extended it in five ways. With realistic queue-aware fills, no policy — classical or learned, with or without a deep order-book encoder — beats simply not trading, because at a 250 ms reaction time in a small-tick market, a market maker at the back of the queue is mostly filled by better-informed traders. The optimistic fill model used in the base paper hides this completely: it makes 13 of 48 policies look profitable and even turns a weak 2%-R² signal into an apparent money machine. Within this picture, four design lessons emerge: (A) agents must be trained, not only tested, in a realistic simulator; (B) more market information makes RL agents overfit non-stationary data, though a compact pre-trained embedding overfits less than raw features; (D) residual RL on top of Avellaneda–Stoikov reliably improves it and is the most stable design; (E) the paper's reward double-counts profit, which matters exactly when fills are frequent or costly. (C) The choice of pre-training target is a second-order factor.

**Is a negative headline result acceptable?** Yes, and it's arguably the most useful kind here:

1. It is **robust**: every one of the 27 RL runs loses under realistic fills, and all comparisons use paired statistics on identical episodes.
2. It is **explained**: we measured the mechanism (markout ≈ −1 bp against ≈ 0.0065 bp spread income), not only the outcome.
3. It **warns the field**: many papers use optimistic fills, and we show quantitatively what that hides.

**Things an examiner is likely to ask, and the honest answers:**

| Question | Answer |
|---|---|
| "Only 3 test days?" | Yes: free data has one day per month. Results hold on each test day separately and for every seed, but more days would be better. |
| "Isn't 250 ms too slow? Real market makers react in microseconds." | Yes, and that's the point: the conclusion applies to non-colocated (slower) participants, which includes anyone a student could realistically be. |
| "Is your queue model too pessimistic?" | It keeps your queue position when you don't move your quote and gives fills when the price trades through. It ignores hidden orders, so it is an approximation, but a much better one than "any touch fills you". |
| "Why does the paper's method work for them?" | Large tick (Chinese stocks) vs small tick (BTC). This is an explanation we haven't yet tested directly; see future work. |
| "Why didn't RL learn to do nothing?" | It almost did (R2: 1.7 fills per episode). Our action spaces have no explicit "don't quote" option, so the agent has to quote very far away instead. |

---

## 8. Limitations and future work

**Limitations:**

- **Data:** 12 non-consecutive days (the first of each month), one instrument, crypto only.
- **Simulator:**
  - our orders don't move the market (no market impact);
  - no hidden orders;
  - queue position is approximated from snapshots (exchange order-level data was not available);
  - fixed 250 ms decision interval, one order size.
- **Learning:** the encoders are frozen (no end-to-end training with RL); only 3 seeds; validation uses only 2 days.

**Natural next steps:**

1. **Test the tick-size explanation directly:** run the same pipeline on a large-tick instrument, e.g. a low-priced coin where one tick is about 1 bp. If market making becomes profitable there, our explanation is confirmed.
2. **Faster decisions** (50 ms grid): does adverse selection shrink?
3. **Add a "don't quote" action**, so the agent can learn *when* to trade, not just *how far away* to quote.
4. **Day-clustered confidence intervals** (resampling whole days rather than episodes) for extra statistical caution.
5. **Risk-sensitive objectives** (e.g. penalising PnL variance) and more seeds.

---

## 9. Glossary

| Term | Meaning |
|---|---|
| **Adverse selection** | You get filled mostly when it's bad for you, because the counterparty knows more |
| **Ask / offer** | price at which someone is willing to sell |
| **AS** | Avellaneda–Stoikov (2008), the classic market-making formula |
| **bp (basis point)** | 0.01% |
| **Bid** | price at which someone is willing to buy |
| **Bootstrap CI** | confidence interval obtained by resampling the data many times |
| **Episode** | one 10-minute trading session in the simulator |
| **Fill** | your order actually trades |
| **GLFT** | Guéant–Lehalle–Fernandez-Tapia (2013), AS with an inventory limit |
| **Inventory** | the position you're holding (positive = long, you own BTC) |
| **Limit order** | an order that waits in the book at a chosen price |
| **LOB** | limit order book: the list of all waiting orders |
| **Maker / taker** | maker = rests a limit order and gets traded against; taker = sends a market order and trades immediately |
| **Market order** | an order that trades immediately at the best available price |
| **Markout** | price move after your fill, from your point of view; negative = adverse selection |
| **Mid price** | (best bid + best ask) / 2 |
| **Non-stationarity** | the market's statistical behaviour changes over time, so the past is a poor guide |
| **OFI** | order flow imbalance: net buying pressure at the touch |
| **Paired comparison** | comparing two policies on the same episodes, then looking at the differences |
| **Perpetual future** | a futures contract with no expiry that tracks the spot price |
| **PnL** | profit and loss |
| **Post-only** | an order that is cancelled rather than allowed to trade immediately as a taker |
| **PPO** | Proximal Policy Optimisation: a stable policy-gradient RL algorithm |
| **Queue position** | how much volume is ahead of your order at the same price |
| **Rebate** | negative fee: the exchange pays you for providing liquidity |
| **Reservation price** | the AS "fair price" shifted against your inventory |
| **Residual policy** | RL that outputs corrections to an existing formula rather than raw actions |
| **Risk aversion γ** | how strongly a policy dislikes holding inventory |
| **Spread** | best ask − best bid; also, what a market maker earns per round trip |
| **Tick** | minimum price increment (0.1 USDT for BTCUSDT) |
| **Touch** | the best bid and best ask |

---

## 10. Where everything lives

| What | Where |
|---|---|
| Plan, decisions, progress log | `plan.md`, `memory.md`, `progress.md` |
| Detailed results write-up (more numbers than here) | `results.md` |
| Notebook cells (data → pre-training → simulator → RL → report) | `kaggle/cell_1 … cell_9` |
| Scripts to run cells locally / launch the RL grid | `scripts/run_cells.py`, `scripts/launch_rl.py` |
| Pre-trained encoder weights and metrics | `checkpoints/20261124_pretrain_s0/` |
| Classical baseline results (Colab) | `results/20261125_sim_baselines/` |
| RL results, tables, figures, logs, trained agents | `results/20261125_rl/` (figures in `report/fig1…fig6`) |
| Paper list | `bibliography.md` |

**Figures worth looking at first:**

- `fig6_optimistic_vs_queue_scatter.png`: every policy's optimistic-fill PnL against its realistic-fill PnL. The whole thesis in one picture.
- `fig4_fill_model_and_fees.png`: the same policies across S0 → S3; watch the profits vanish.
- `fig1_pnl_by_policy_S1.png`: all policies under realistic fills, with confidence intervals.
- `fig2_pnl_decomposition_S1.png`: spread income (green) vs inventory losses (red) for each policy.
