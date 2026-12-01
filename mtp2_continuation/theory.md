# theory.md — The MTP explained from scratch

> **Who this is for:** someone who knows basic statistics and Python but has never worked on pairs trading or time-series deep learning.
> Read top to bottom: every section builds on the one before. Formulas are given in plain words first.
> Results live in [results.md](results.md); the code map is in [README.md](README.md).

---

## 0. The one-paragraph summary

Some pairs of stocks (e.g. two banks, two oil companies) tend to move together. When they temporarily drift apart, a **pairs trader** bets that the gap will close: buy the cheap one, sell the expensive one. My BTP2 built several classical rules for deciding *when* to place this bet. This MTP asks a sharper question: **can machine-learning and deep-learning models forecast how the gap will move, and does that forecast make the trading better after realistic costs?** To answer it honestly I first rebuilt the BTP2 backtest so that it never uses future information and always pays trading costs, then compared seven forecasting models — from a "nothing changes" guess up to a Transformer — on 8 years (2018–2025) of S&P 500 data.

---

## 1. Background: what is pairs trading?

### 1.1 The intuition
Imagine two stocks A and B that are driven by the same economic forces (same industry, same customers, same costs). Their prices will wiggle independently day to day, but over weeks they should stay "tied together". If A suddenly rises 5% while B stays flat, with no news to explain it, we suspect the gap is temporary. A pairs trader then:

- **sells A** (the one that looks expensive), and
- **buys B** (the one that looks cheap),

and closes both positions once the gap is back to normal. Because one leg is long and the other short, the trade does not care much whether the whole market goes up or down — it is **market-neutral**. Profit comes only from the gap closing. This is called **statistical arbitrage**: it is not risk-free like true arbitrage, but it is a bet with a statistical edge.

### 1.2 The spread
We measure the gap with the **spread**. We work with *log* prices (so a 1% move means the same thing for a \$10 and a \$500 stock):

$$S_t = \log P^A_t - \alpha - \beta \log P^B_t$$

- $\beta$ (the **hedge ratio**) says how many units of B "match" one unit of A.
- $\alpha$ is a constant offset.
- Both are estimated by ordinary least squares (OLS) regression of $\log P^A$ on $\log P^B$ — **using past data only**.

If the pair is good, $S_t$ bounces around a stable average. We standardise it into a **z-score**:

$$z_t = \frac{S_t - \text{mean}(S)}{\text{sd}(S)}$$

so $z_t = +2$ means "the spread is 2 standard deviations above normal — A is unusually expensive relative to B".

### 1.3 Cointegration — the statistical word for "tied together"
Two price series are each a **random walk** (non-stationary: they wander without a fixed mean). If some combination of them — our spread $S_t$ — is **stationary** (it keeps returning to a fixed mean), the series are **cointegrated**. That is exactly the property a pairs trader needs.

- **Engle–Granger test:** regress A on B, then test whether the residual (the spread) has a unit root. A small p-value (< 0.05) means "the spread looks stationary → cointegrated".
- **KPSS test:** the mirror image — its null hypothesis *is* stationarity, so a small p-value means "the spread has stopped being stationary". We use it as a safety switch.

### 1.4 Mean reversion and the OU process
A stationary spread is often modelled as an **Ornstein–Uhlenbeck (OU) process** — a "spring" pulling the spread back to its mean $\mu$:

$$dS_t = \theta(\mu - S_t)\,dt + \sigma\,dW_t$$

- $\theta$ = strength of the pull (bigger = faster reversion),
- $\sigma$ = size of random shocks.

Observed daily, the OU process is an AR(1) regression $S_{t+1} = a + bS_t + \varepsilon_t$ with $b = e^{-\theta}$. Two useful summaries:

- **Half-life** $= \ln 2 / \theta$: how many days it takes, on average, to close half of the gap. A pair with a 500-day half-life is useless for trading; one with 5–60 days is attractive.
- **Equilibrium sd** $\sigma_{eq} = \sigma/\sqrt{2\theta}$: the "normal" width of the spread.

### 1.5 Hurst exponent and mean crossings
Two extra sanity checks on a candidate spread:

- **Hurst exponent H:** measures how the spread's typical move grows with the time horizon. $H = 0.5$ is a random walk, $H < 0.5$ is mean-reverting, $H > 0.5$ is trending. We require $H < 0.5$.
- **Mean crossings:** how often the spread crosses its mean. A spread that crosses only twice a year gives too few trading opportunities; we require ≥ 12 per year.

---

## 2. What BTP2 did, and what was wrong with it

BTP2 implemented the full pipeline: pick pairs from the S&P 500 by clustering, then trade them with five rule families (Bollinger bands, z-score rule, OU, cointegration, copula). It reported annual returns of +20–30%. An audit for this MTP found that those numbers were not achievable in reality:

| # | Problem in BTP2 | Why it matters | Fix in the MTP |
|---|---|---|---|
| 1 | Pairs **and** hedge ratio chosen on the same data they were tested on | Pure look-ahead: you cannot know in 2024 which pairs will be cointegrated in 2024 | Strict **walk-forward**: choose on the past 3 years, test on the next year |
| 2 | Copula rule ranked prices using the whole test period and compared to the test-period median | Look-ahead again; the rule "knew" the future average | Copula fitted on the formation period only; test points mapped with the formation ECDF |
| 3 | No copula family was actually fitted | The "copula strategy" was not a copula strategy | Gaussian, Clayton, Gumbel, Frank fitted; best chosen by AIC |
| 4 | Bollinger and Cointegration classes were identical code | Two "different" strategies gave identical results | Re-implemented separately (Bollinger: rolling band; Cointegration: rolling OLS + KPSS guard) |
| 5 | Zero transaction costs | Frequent-trading rules look great without costs | 7 bp per unit traded (5 bp commission + 2 bp slippage), plus 0/2/15 bp sensitivity |
| 6 | PCA computed but its output was not used for clustering | Clustering on raw noisy data | Cluster on PCA loadings, as in the literature |
| 7 | OU fitted by plain OLS, single pair, single period | Weak and anecdotal evidence | Exact OU maximum likelihood; 8 test years × ~20 pairs |

**Key lesson that motivates the MTP:** once look-ahead is removed and costs are charged, the classical rules roughly break even. So the interesting question is whether better *prediction* can recover an edge.

---

## 3. The research questions

- **RQ1 (forecasting):** Can ML/DL models forecast the next move of a pair's spread better than (a) a "no change" guess and (b) the classical OU and ARIMA models?
- **RQ2 (trading):** Does using those forecasts to make trading decisions improve risk-adjusted returns **after costs** compared with the classical rules?
- **RQ3 (why):** When the models fail or succeed, what is the reason? Which inputs carry the signal?

---

## 4. Data and the experimental protocol

### 4.1 Data
- Daily dividend- and split-adjusted closing prices for the S&P 500 constituents (496 of 505 tickers available) plus SPY (the S&P 500 ETF), July 2014 – December 2025, from Yahoo Finance.
- *Limitation to state in the thesis:* we use **today's** list of S&P 500 members, so companies that went bankrupt or were removed earlier are missing (**survivorship bias**). This flatters long-only strategies more than market-neutral ones, but it should be acknowledged.

### 4.2 Walk-forward evaluation — the single most important design choice
A model must never be evaluated on data it (or the researcher) has already seen. We roll a window through time:

```
 formation (3 years)                       test (1 year)
|-------------------------------|--valid--|=============|
 2015      2016      2017      (last 126 d)  2018           ← window 1
           2016      2017      2018            2019         ← window 2
                         ...                                 ...
                                               2025         ← window 8
```

- **Formation period (3 calendar years):** choose pairs, estimate $\alpha, \beta$, spread mean/sd, OU and copula parameters, train every ML model.
- **Validation (last 126 trading days ≈ 6 months of formation):** used *only* for early stopping of neural nets and for calibrating trading thresholds.
- **Test year:** everything is frozen; we only apply it. This is the only period from which results are reported.
- Eight windows give 8 independent out-of-sample years, 2018–2025, which include very different regimes (2020 COVID crash, 2022 rate-hike bear market, 2023–24 AI rally).

### 4.3 Pair selection (identical every window)
1. **Universe:** stocks with ≥ 98% price coverage in the formation period.
2. **PCA:** compute daily returns, run principal component analysis, keep enough components to explain 80% of variance (52–117 components depending on the year). Each stock is then described by its **loadings** — "how much it is exposed to each hidden market factor".
3. **OPTICS clustering:** a density-based clustering algorithm groups stocks with similar loadings (22–35 clusters per year). Stocks that fit no cluster are labelled noise and dropped. This cuts the search from ~110,000 possible pairs to a few hundred economically sensible ones.
4. **Statistical filters** on each within-cluster pair (formation data only): Engle–Granger p < 0.05, Hurst < 0.5, half-life between 1 and 252 days, ≥ 12 mean crossings per year, $\beta > 0$.
5. **Ranking:** keep the 20 pairs with the lowest p-value, with no stock used in more than 3 pairs (diversification).

Funnel per year: ~455–486 stocks → 187–372 candidate pairs → 18–46 pass all filters → **18–20 traded** (158 pair-years total).

### 4.4 Turning a position into a profit-and-loss
For a pair with hedge ratio $\beta$ and position $p \in \{-1, 0, +1\}$ (+1 = long the spread = long A, short B):

- Weights: $w_A = \frac{p}{1+|\beta|}$, $w_B = \frac{-p\beta}{1+|\beta|}$ — total gross exposure is 1 (one rupee/dollar of capital per pair).
- Daily return: $r_t = w_{A,t-1} r^A_t + w_{B,t-1} r^B_t - \text{cost}_t$ — the position decided at yesterday's close earns today's return (no look-ahead).
- **Cost:** $7\text{ bp} \times (|\Delta w_A| + |\Delta w_B|)$. Opening and later closing a position therefore costs ~14 bp round trip.
- **Execution delay** (robustness): with delay 1, a decision made at day-$t$ close is executed only at day $t+1$ close.
- **Portfolio:** equal-weight average of all pairs' daily returns.

---

## 5. The classical trading rules (baselines, from BTP2, corrected)

All rules produce a position path $p_t \in \{-1,0,+1\}$ per pair. A common building block is the **band machine**: enter short when $z > $ entry, enter long when $z < -$entry, exit when $|z| <$ exit.

| Rule | Signal it watches | Entry / exit | Idea |
|---|---|---|---|
| **Bollinger** | z-score w.r.t. a *rolling 20-day* mean/sd of the spread | ±2.0 / 0.5 | Adapts to slowly drifting spreads |
| **z-rule 1.5** | same rolling-20 z-score | ±1.5 / 0.5 | More trades, smaller moves |
| **OU** | $(S_t - \mu)/\sigma_{eq}$ with exact-MLE OU parameters from formation | ±2.0 / 0.5 | Theory-based "fair value" |
| **Cointegration** | residual of a *rolling 60-day* OLS regression, standardised | band; **flat when KPSS p < 0.05** | Re-estimates the hedge daily and stops trading when the relationship breaks |
| **Copula (daily)** | conditional probabilities from a fitted copula | enter when one stock is in its lowest 5% given the other and vice versa | Captures non-linear / tail dependence |
| **Copula (MPI)** | *cumulative* mispricing index built from the same probabilities | enter at ±0.6, exit when it crosses 0 | Accumulates small mispricings instead of reacting to one day |

### 5.1 Copulas in one page
A **copula** describes how two random variables depend on each other *separately from their individual distributions*.

1. Convert each stock's daily return into a uniform number between 0 and 1 using its formation-period **empirical CDF** (ECDF): $u = $ "what fraction of past returns were smaller than today's?".
2. Fit a copula $C(u, v)$ to the pairs $(u_t, v_t)$. We try four families, each with one parameter $\theta$ obtained from Kendall's rank correlation $\tau$:
   - **Gaussian** — symmetric, no extra tail dependence;
   - **Clayton** — stronger dependence in crashes (lower tail);
   - **Gumbel** — stronger dependence in rallies (upper tail);
   - **Frank** — symmetric, lighter tails.
   The family with the lowest **AIC** (fit quality penalised for complexity) wins. Gaussian won 111 of 158 pair-years.
3. The copula gives **conditional probabilities** $h_1 = P(U \le u \mid V = v)$: "given B's move today, how unusual is A's move?". $h_1$ near 0 means A did much worse than B would suggest → A looks cheap.
4. **Daily rule (Liew & Wu 2013):** long A/short B when $h_1 \le 0.05$ and $h_2 \ge 0.95$.
5. **MPI rule (Xie et al. 2016):** add up $m_1 = \sum (h_1 - 0.5)$ and $m_2 = \sum (h_2 - 0.5)$ over days. A single odd day barely moves the index; a persistent mispricing accumulates. Trade when the index exceeds ±0.6; exit and reset when it crosses back through 0.

---

## 6. The new part: forecasting the spread

### 6.1 What exactly do we forecast?
The target is the **change in the z-score over the next $h$ days**:

$$y_t = z_{t+h} - z_t$$

with $h = 1$ (main) and $h = 5$ (ablation). A positive forecast means "the spread will rise". Forecasting the *change* (not the level) is important: levels are highly persistent, so a model can look accurate on levels just by copying today's value.

We forecast three **quantiles** of $y_t$ — the 10%, 50% (median) and 90% points — rather than a single number. This gives both a central forecast and an uncertainty band ("80% prediction interval").

### 6.2 Inputs (features)
For each pair and day $t$, the model sees the last **40 trading days** of 6 channels, all scaled with formation statistics and clipped at ±6:

| Channel | Meaning |
|---|---|
| `z` | spread level as a z-score (**see §6.6 for the two versions**) |
| `dz` | yesterday-to-today change of z |
| `zroll` | 20-day rolling z-score (what Bollinger/z-rule look at) |
| `ra`, `rb` | daily returns of stock A and stock B |
| `spy` | daily return of the market (SPY) |

So one training example is a small "image" of shape 40 × 6 plus the target $y_t$.

**Pooling:** instead of one model per pair (only ~600 examples each — far too few for a neural net), we train **one global model per window on all ~20 pairs together** (~11,800 training examples). The model learns the general shape of spread dynamics rather than the quirks of one pair.

**Purging:** the last $h$ days before the validation block are removed from training so that no training target overlaps a validation input.

### 6.3 The seven forecasters (from simplest to most complex)

| Model | Type | How it forecasts |
|---|---|---|
| **Naive** | benchmark | $\hat y = 0$: "nothing will change". For random walks this is the best possible forecast, so beating it is the real test |
| **OU** | classical | Expected pull toward the formation mean: $\hat y = (\mu_z - z_t)(1-b^h)$, with exact-MLE parameters |
| **ARIMA(p,0,q)** | classical | Linear autoregressive/moving-average model on z; orders $p,q \le 2$ chosen by AIC on formation data, then frozen |
| **GBM** | machine learning | Histogram gradient-boosted trees (an ensemble of decision trees, each fixing the previous ones' errors), one per quantile; inputs = last 10 days of all channels + 4 summary statistics |
| **LSTM** | deep learning | Long Short-Term Memory recurrent network (32 hidden units): reads the 40 days in order and keeps a "memory" of what mattered |
| **TCN** | deep learning | Temporal Convolutional Network: 4 layers of *causal* 1-D convolutions with dilations 1, 2, 4, 8 (sees up to ~60 days back, never forward) |
| **Transformer** | deep learning | 2-layer encoder with 4 attention heads: every day in the window can directly "attend to" every other day, learning which past days matter for today |

All three neural nets share a **monotone quantile head**: it outputs the median and two positive offsets, so the 10% quantile can never exceed the 90% quantile.

### 6.4 How the neural nets are trained
- **Pinball (quantile) loss:** for quantile $q$ and error $e = y - \hat y_q$, loss $= \max(qe, (q-1)e)$. Minimising it makes $\hat y_q$ the true $q$-quantile. For $q = 0.5$ it is half the absolute error.
- Optimiser Adam (learning rate $10^{-3}$, weight decay $10^{-5}$), batch 256, gradient clipping, dropout 0.1.
- **Early stopping:** train up to 60 epochs, stop when validation loss has not improved for 8 epochs, keep the best weights.
- **Seed ensemble:** each net is trained with 3 random seeds and the forecasts averaged — reduces the luck of initialisation.

### 6.5 From forecasts to trades — two rules
Every forecaster is plugged into the *same* two rules, so differences come only from forecast quality.

- **R1 — trade the forecast directly** (in the spirit of Sarmento & Horta 2020): go long the spread when the forecast is above the 90th percentile of validation forecasts, short when below the 10th; exit when the forecast changes sign.
- **R2 — forecast-filtered mean reversion:** start from the classical z-rule (enter at |zroll| > 1.5, exit at |z| < 0.5) but **only take the trade if the forecast agrees** that the spread will revert and the forecast is larger than the median validation forecast. The forecast acts as a *filter* that should remove bad trades.

### 6.6 Two input variants — "formation" vs "local"
- **Formation features (main design):** `z` is measured against the formation-period mean of the spread.
- **Local features (post-hoc ablation):** `z` is replaced by $z_t - \overline{z}_{t-59..t}$, i.e. distance from its own *recent 60-day* average.

The local variant was added **after** the diagnostics in [results.md](results.md) showed why the formation version fails. Because the choice used information from the test period, the thesis must present it as a diagnostic-driven ablation, not as the pre-registered main result.

---

## 7. How results are evaluated

### 7.1 Forecast quality
| Metric | Meaning | Better |
|---|---|---|
| RMSE / MAE | typical size of the forecast error | lower |
| Directional accuracy | % of days the forecast got the sign of the move right (50% = coin flip) | higher |
| $R^2_{OOS}$ vs zero | $1 - \frac{\sum (y-\hat y)^2}{\sum y^2}$: improvement over the naive "no change" forecast. 0 = as good as naive; negative = worse | higher |
| Pinball loss | quality of the whole quantile forecast (10/50/90%) | lower |
| 80% coverage | how often $y$ fell inside the 10–90% band; ideal = 0.80 | close to 0.80 |
| Information coefficient (IC) | Spearman rank correlation between forecast and outcome | higher |

**Diebold–Mariano (DM) test** with the Harvey–Leybourne–Newbold correction: are the squared errors of model A significantly different from those of model B? A positive statistic for "A vs naive" means A is worse than naive; the p-value says how sure we can be.

### 7.2 Trading quality
| Metric | Meaning |
|---|---|
| Annual return, volatility | average yearly profit and its variability |
| **Sharpe ratio** | return ÷ volatility, annualised — return per unit of risk. Reported without a risk-free rate because the long-short positions are self-financing |
| Sharpe standard error (Lo 2002) | ≈ $\sqrt{(1 + \tfrac12 SR^2)/T_{years}}$ ≈ **0.35 for 8 years** — differences smaller than this are not statistically meaningful |
| Sortino | like Sharpe but only penalises downside volatility |
| Max drawdown, Calmar | worst peak-to-trough loss; return ÷ max drawdown |
| Turnover, trades, holding period | how actively the rule trades — drives costs |
| Cost sensitivity | everything re-computed at 0, 2, 7, 15 bp and with 1-day delay |

---

## 8. Glossary

| Term | Plain meaning |
|---|---|
| bp (basis point) | 0.01%. 7 bp on ₹1 lakh traded = ₹70 |
| Look-ahead bias | accidentally using information that would not have been available at decision time |
| Walk-forward | train on the past, test on the next unseen period, roll forward, repeat |
| Stationary | statistical properties (mean, variance) do not change over time |
| Formation period | the history used to pick pairs and fit every model |
| Ablation | an experiment that changes one ingredient to see its effect |
| Post-hoc | decided after seeing results — useful but weaker evidence |
| Quantile | the value below which a given % of outcomes fall |
| Seed | the random number that sets a neural net's starting weights |
| Early stopping | stop training when performance on held-out data stops improving, to avoid memorising noise (overfitting) |
| AIC | model-selection score: fit quality minus a penalty for extra parameters |
| ECDF | empirical cumulative distribution function — "rank of today's value among past values" |
