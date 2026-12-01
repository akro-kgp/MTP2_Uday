# Market-making papers — shortlist for topic selection

> Purpose: choose a market-making MTP topic that can be built and written in about one week.
> Status: bibliographic details are verified against arXiv, journal and RePEc pages (Nov 2026). Paper **contents** are summarised from abstracts. **I have not read the full texts yet**, so check the key claims before citing them.
> Difficulty for a one-week MTP: 🟢 easy to replicate · 🟡 doable with care · 🔴 risky in one week

---

## A. Foundations: the models every market-making thesis starts from

| # | Paper | Link | Core idea | Why it matters for you | Difficulty |
|---|---|---|---|---|---|
| A1 | **Avellaneda & Stoikov (2008)**, *High-frequency trading in a limit order book*, Quantitative Finance 8(3), 217–224 | [PDF (NYU)](https://math.nyu.edu/%7Eavellane/HighFrequencyTrading.pdf) | A dealer chooses bid/ask quotes to maximise the expected utility of terminal wealth. The mid price is Brownian motion, and orders arrive as a Poisson process whose intensity decays exponentially with distance from the mid. Result: a **reservation price** that moves against inventory, plus an optimal spread. | The benchmark used by nearly every RL market-making paper. It is the baseline you must implement. | 🟢 closed-form formulas plus a simple simulation |
| A2 | **Guéant, Lehalle & Fernandez-Tapia (2013)**, *Dealing with the inventory risk: a solution to the market making problem*, Math. & Financial Economics 7(4), 477–507 | [arXiv 1105.3115](https://arxiv.org/abs/1105.3115) | Solves the A1 problem with inventory limits. The HJB equation reduces to a linear ODE system, and the paper gives closed-form approximations of the optimal quotes ("GLFT"), reportedly used by banks in practice. | A stronger, more realistic analytical baseline than A1. Having both makes a convincing comparison table. | 🟢 the ODE system or the approximations are easy to code |
| A3 | **Cartea, Jaimungal & Penalva (2015)**, *Algorithmic and High-Frequency Trading* (Cambridge University Press), market-making chapters | [book data page](https://sebastian.statistics.utoronto.ca/books/algo-and-hf-trading/data) | Textbook treatment of market making with inventory penalties, adverse selection and alpha signals. The companion page provides sample data. | The cleanest source for the theory chapter of your thesis. | 🟢 reading only |

---

## B. Reinforcement-learning market makers (the ML/DL core)

| # | Paper | Link | Core idea | What a one-week replication would look like | Difficulty |
|---|---|---|---|---|---|
| B1 | **Spooner, Fearnley, Savani & Koukorinis (2018)**, *Market Making via Reinforcement Learning*, AAMAS 2018 | [arXiv 1804.04216](https://arxiv.org/abs/1804.04216) | Builds a high-fidelity limit order book (LOB) simulator from real data. A temporal-difference RL agent with tile coding and a reward that penalises inventory beats simple benchmarks and an online-learning approach. | The classic paper in this area. Its main idea is the **reward design** (damping the inventory term) more than any particular algorithm. Easy to reproduce in an Avellaneda–Stoikov-style simulator. | 🟡 |
| B2 | **Spooner & Savani (2020)**, *Robust Market Making via Adversarial Reinforcement Learning*, IJCAI 2020 | [arXiv 2003.01820](https://arxiv.org/abs/2003.01820) · [IJCAI](https://www.ijcai.org/proceedings/2020/633) | Turns the A1 model into a zero-sum game between the market maker and an adversary that controls drift and fill rates. The adversarially trained agent becomes risk-averse without hand-made penalties and is more robust to model misspecification. | A thesis-sized idea: train a normal RL agent and an adversarial one, then test both on market conditions they were not trained on. Clean experiments in a simulator, with no data problems. | 🟡 |
| B3 | **Gašperov & Kostanjčar (2021)**, *Market Making With Signals Through Deep Reinforcement Learning*, IEEE Access 9, 61611–61622 | [DOAJ record](https://doaj.org/article/2bd8cb9c10244a3f91218ee47bde0cff) | Model-free deep RL that uses predictive signals, with ideas from adversarial RL and neuroevolution. Reported on historical data: **20–30% higher terminal wealth with about 60% of the benchmarks' inventory risk**. Uses partial dependence plots to explain what the agent learned. | Shows how to add an **alpha signal** to an RL market maker and how to *interpret* the learned policy. That kind of interpretation goes over well in a viva. | 🟡 |
| B4 | **Gašperov & Kostanjčar (2022)**, *Deep RL for Market Making Under a Hawkes Process-Based LOB Model*, IEEE Control Systems Letters 6 | [arXiv 2207.09951](https://arxiv.org/abs/2207.09951) | Replaces Poisson order arrivals with **Hawkes processes**, which capture clustering (one order makes the next more likely). Trains deep RL in this richer simulator, where closed-form AS quotes are no longer optimal. | A natural step up from AS: "when order flow clusters, does RL beat the analytical formulas?" Hawkes simulation is about 50 lines of code. | 🟡 |
| B5 | **Falces Marín, Díaz Pardo de Vera & López Gonzalo (2022)**, *A reinforcement learning approach to improve the performance of the Avellaneda–Stoikov market-making algorithm*, PLOS ONE 17(12): e0277042 | [PMC open access](https://pmc.ncbi.nlm.nih.gov/articles/PMC9767337/) | The RL agent does **not** set prices directly. It adjusts the AS risk-aversion parameter and skews the AS output. The baseline is AS with parameters tuned by a genetic algorithm ("Gen-AS"). Backtested on 30 days of BTC-USD Level-2 tick data; the RL variants beat Gen-AS on Sharpe, Sortino and P&L-to-MAP but show some large drawdowns. | **The most directly replicable design.** RL that tunes a known formula is easier to train and easier to explain than RL that chooses prices from scratch. Open access, with real crypto data. | 🟢🟡 |
| B6 | **Gašperov, Begušić, Posedel Šimović & Kostanjčar (2021)**, *Reinforcement Learning Approaches to Optimal Market Making* (survey), Mathematics 9(21), 2689 | [MDPI open access](https://www.mdpi.com/2227-7390/9/21/2689) | Survey of RL market making. Main open problem it identifies: nearly all methods assume a **stationary** market. | Your literature-review chapter in one paper. The "non-stationarity" gap it names is a ready-made research motivation. | 🟢 reading only |
| B7 | **Sadighian (2019)**, *Deep Reinforcement Learning in Cryptocurrency Market Making* | [arXiv 1911.08647](https://arxiv.org/abs/1911.08647) | Two policy-gradient agents (A2C, PPO) trained on crypto LOB and order-flow features, with several reward functions compared. | Useful for **reward-function comparison** and crypto LOB feature engineering. | 🟡 |
| B8 | **Guo, Lin & Huang (2023)**, *Market Making with Deep Reinforcement Learning from Limit Order Books* | [arXiv 2305.15821](https://arxiv.org/abs/2305.15821) | An RL agent whose state encoder is a CNN + attention network over raw LOB snapshots ("Attn-LOB"). Code is on GitHub. | Shows how to plug a deep LOB encoder into RL. Heavier on data and compute. | 🔴 in one week |
| B9 | *Integrating Tick-level Data and Periodical Signal for High-frequency Market Making* (2023) | [arXiv 2306.17179](https://arxiv.org/abs/2306.17179) | Deep RL using tick-level crypto LOB data plus periodic prediction signals. Defines inventory risk and adverse-selection risk explicitly, with AS as the baseline. | Good for framing inventory risk versus adverse selection. | 🔴 |
| B10 | *Resolving Latency and Inventory Risk in Market Making with Reinforcement Learning* (2025) | [arXiv 2505.12465](https://arxiv.org/abs/2505.12465) | Recent paper with latency added to the problem. **Only the title and references have been seen so far.** | Read it before deciding, as evidence of what is current. | ? |

---

## C. Signals: short-term price prediction from the order book

| # | Paper | Link | Core idea | Role in a market-making thesis | Difficulty |
|---|---|---|---|---|---|
| C1 | **Cont, Kukanov & Stoikov (2014)**, *The Price Impact of Order Book Events*, J. Financial Econometrics 12(1), 47–88 | [arXiv 1011.6402](https://arxiv.org/abs/1011.6402) | Short-term price changes are roughly **linear in order flow imbalance (OFI)**: net buying pressure at the best quotes, with a slope inversely proportional to depth. Tested on 50 NYSE stocks. | The simplest strong predictor. A market maker that skews its quotes by OFI reduces adverse selection. Needs only Level-1 data. | 🟢 |
| C2 | **Stoikov (2018)**, *The micro-price: a high-frequency estimator of future prices*, Quantitative Finance 18(12), 1959–1966 | [RePEc](https://ideas.repec.org/a/taf/quantf/v18y2018i12p1959-1966.html) · [slides](https://www.ma.imperial.ac.uk/~ajacquie/Gatheral60/Slides/Gatheral60%20-%20Stoikov.pdf) | A "fair price" that adjusts the mid for queue imbalance and the spread. Empirically a better short-term predictor than the mid or the weighted mid. | Quote around the **micro-price instead of the mid**. A one-line change to AS that you can test directly. | 🟢 |
| C3 | **Cartea, Donnelly & Jaimungal (2018)**, *Enhancing Trading Strategies with Order Book Signals*, Applied Mathematical Finance 25(1), 1–35 | [RePEc](https://ideas.repec.org/a/taf/apmtfi/v25y2018i1p1-35.html) · [Oxford ORA](https://ora.ox.ac.uk/objects/uuid:006addde-3a03-4d75-89c1-04b59026e1c0/files/me4008e0ecca779b45d59231ebca3e69c) | Volume imbalance from Nasdaq data predicts the sign of the next market order and price moves. Built into optimal market making, it **reduces adverse-selection costs and increases profit**. | The analytical template for "market making with an alpha signal". It is the analytical counterpart to B3. | 🟡 |
| C4 | **Zhang, Zohren & Roberts (2019)**, *DeepLOB: Deep Convolutional Neural Networks for Limit Order Books*, IEEE Trans. Signal Processing 67(11) | [arXiv 1808.03668](https://arxiv.org/abs/1808.03668) | CNN + Inception + LSTM over the raw 10-level LOB to predict mid-price direction. State of the art on FI-2010 at the time; transfers to London Stock Exchange stocks. | The standard deep-learning model for LOB prediction. You could use it as the signal generator feeding a market maker. | 🟡 |
| C5 | **Ntakaris et al. (2018)**, *Benchmark Dataset for Mid-Price Forecasting of LOB Data with ML Methods* ("FI-2010"), J. Forecasting 37(8) | [arXiv 1705.03233](https://arxiv.org/abs/1705.03233) | Public dataset: 5 Nasdaq Nordic stocks, 10 days, 10 LOB levels, 144 features, direction labels at 5 horizons. | **Free and ready to use.** Limitation: features are normalised, so you cannot simulate realistic fills from it. Good for prediction, poor for a P&L backtest. | 🟢 for prediction |
| C6 | **Prata et al. (2024)**, *LOB-Based Deep Learning Models for Stock Price Trend Prediction: A Benchmark Study* (LOBCAST), Artificial Intelligence Review 57 | [arXiv 2308.01915](https://arxiv.org/abs/2308.01915) · [code](https://github.com/FilipAlexander/LOBCAST) | Re-tests 15 deep LOB models. **All of them lose a lot of performance on new data.** | A key reality check: deep LOB prediction is fragile. Read it before choosing an option that depends on deep prediction. | 🟢 reading only |

---

## D. Data and tools (what decides whether a topic is doable in a week)

| Resource | What you get | Cost | Notes |
|---|---|---|---|
| [mbt-gym](https://github.com/jjjerome/mbt_gym) (Jerome, Sánchez-Betancourt, Savani & Herdegen, ICAIF 2023, [arXiv 2209.07823](https://arxiv.org/abs/2209.07823)) | Ready-made gym environments for AS-type market making and execution, vectorised for fast RL training | Free | **Biggest time-saver.** Covers both the AS baseline and an RL environment. Check the licence and maintenance status first. |
| [Binance public data](https://github.com/binance/binance-public-data/) (data.binance.vision) | Daily/monthly trades and aggTrades for spot and futures (USD-M and COIN-M), from about 2020 | Free | Enough to **calibrate** volatility and fill intensity (the A and k parameters). Whether bookTicker (best bid/ask) is available is unconfirmed; check the directory listing. |
| [hftbacktest](https://github.com/nkaz001/hftbacktest) | Tick-level replay backtester with queue-position and latency modelling; Python bindings | Free | The realistic way to backtest a market maker on real crypto LOB data. Learning curve of about 1 day. |
| FI-2010 (C5) | Normalised 10-level LOB, labelled | Free | Prediction only. |
| [LOBSTER](https://vdc.univie.ac.at/data-access/lobster) | Reconstructed Nasdaq LOB (message + book files) | Paid. Free samples exist but their scope is unconfirmed | Gold standard for equities, if IIT KGP has access. |

---

## E. Three candidate topics built from these papers

| Topic | Built on | Thesis question | Data | Main risk |
|---|---|---|---|---|
| **T1: RL-tuned Avellaneda–Stoikov** | A1, A2, B5, B6 | Can an RL agent that adjusts AS's risk aversion and skew online beat static and genetic-algorithm-tuned AS/GLFT on risk-adjusted P&L? | Simulator calibrated to Binance trades | Low. The safest option, very presentable. |
| **T2: Robust market making under model misspecification** | A1, B2, B4, B6 | Do adversarially trained agents (B2) stay profitable when volatility, drift or order clustering (Hawkes, B4) differ from training, compared with AS/GLFT and a standard RL agent? | Fully simulated | Medium. The novelty is clear (it addresses B6's non-stationarity gap), but RL training needs care. |
| **T3: Signal-aware market making** | A1, C1, C2, C3 (+ C4 optional) | Does skewing quotes with order flow imbalance or the micro-price reduce adverse selection, and does a learned signal add anything beyond them? | Binance trades + best bid/ask, or LOBSTER | Medium. Real-data fill simulation must be done carefully (hftbacktest). |

**Suggested reading order (about 3 hours):** A1 → A2 (§1–3) → B6 → B5 → B2 → C1 → C6.

---

## F. Sources behind the new agent (GRMM, contribution F) — added 2026-11-25
> Found via web search, Nov 2026. Summaries are from abstracts and search snippets; **full texts not read yet**.

| # | Paper | Link | Relevance to GRMM |
|---|---|---|---|
| F1 | **Wang, Ventre & Polukarov (2023)**, *Robust Market Making: To Quote, or not To Quote*, ICAIF '23 | [arXiv 2508.16588](https://arxiv.org/abs/2508.16588v1) | Closest prior work for the gate: adversarially trained agents may refuse to quote or quote one side; occasional refusal reportedly improves returns/Sharpe. Discrete actions, synthetic market, no queue model. |
| F2 | *ARL-Based Multi-Action Market Making with Hawkes Processes and Variable Volatility* (2025) | [arXiv 2508.16589](https://arxiv.org/html/2508.16589v1) | Follow-up of F1 with Hawkes order flow. |
| F3 | **Niu et al. (2024)**, *IMM: An Imitative RL Approach with Predictive Representation Learning for Automatic Market Making*, IJCAI-24 | [IJCAI](https://www.ijcai.org/proceedings/2024/0663) · [arXiv 2308.08918](https://arxiv.org/abs/2308.08918v1) | Learns from signal-based experts + predictive representation learning to reduce adverse selection. GRMM differs: residual on AS instead of imitation, and auxiliary fill/markout targets. |
| F4 | **Fu, Xu et al. (2025)**, *Cooperative Market Making (CMM), Hájek-MoE* | [arXiv 2511.07110](https://arxiv.org/html/2511.07110v3) | Mixture of experts for market making (distilled LLM features). Related "expert mixture" idea. |
| F5 | **Arroyo, Cartea, Moreno-Pino & Zohren (2024)**, *Deep attentive survival analysis in limit order books: estimating fill probabilities with convolutional-transformers*, Quantitative Finance 24(1) | [arXiv 2306.05479](https://arxiv.org/abs/2306.05479) | Supervised fill-probability model; GRMM puts fill prediction inside the RL agent as an auxiliary head. |
| F6 | **Sun et al. (2022)**, *DeepScalper: A Risk-Aware RL Framework for Intraday Trading* | [arXiv 2201.09058](https://arxiv.org/abs/2201.09058) | Auxiliary (volatility) prediction task in a trading agent; reported lower seed variance. |
| F7 | **Jaderberg et al. (2017)**, *Reinforcement Learning with Unsupervised Auxiliary Tasks* (UNREAL), ICLR | [arXiv 1611.05397](https://arxiv.org/abs/1611.05397) | General origin of auxiliary losses in deep RL. |
| F8 | **Masson, Ranchod & Konidaris (2016)**, *Reinforcement Learning with Parameterized Actions*, AAAI | [arXiv 1509.01644](https://arxiv.org/abs/1509.01644) | Hybrid discrete-continuous action spaces (gate + price), the action type GRMM uses. |
| F9 | **Silver et al. (2018)** / **Johannink et al. (2019)**, *Residual Policy Learning* / *Residual Reinforcement Learning for Robot Control* | [arXiv 1812.06298](https://arxiv.org/abs/1812.06298) · [arXiv 1812.03201](https://arxiv.org/abs/1812.03201) | Origin of "learn a correction on top of a known controller" (contribution D, reused in GRMM). |
| F10 | **Jiang et al. (2025)**, *Resolving Latency and Inventory Risk in Market Making with RL* (RELAVER) | [arXiv 2505.12465](https://arxiv.org/abs/2505.12465v1) | Uses queue position / order hold time in the state; future-work pointer for GRMM. |
| F11 | **Pleines et al. (2022)**, *Generalization, Mayhems and Limits in Recurrent PPO* | [arXiv 2205.11104](https://arxiv.org/abs/2205.11104) | Reference if a recurrent GRMM variant is added. |
