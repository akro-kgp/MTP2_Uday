# =====================================================================================
# CELL 8 — Reinforcement-learning market maker (PPO) on the cell-6 simulator
#   Replication of Guo, Lin & Huang (2023) + contributions B (state), C (mm-pretrained encoder), D (residual policy
#   on Avellaneda–Stoikov), E (corrected reward). Every agent and benchmark is scored on the SAME test episodes as the
#   cell-6 baselines, under all four fill/fee scenarios.
# Needs: cells 1, 6 (RUN_BASELINES may be False) and 7 (store) in this runtime/namespace.
# Globals that control what runs (set before running the cell):
#   RL_MODE  = "benchmarks" | "train"            RL_RUNS = list of config names   RL_SEEDS = [0, 1, 2]
#   RL_STEPS = PPO timesteps per run (default 1_500_000)
# Writes <BASE>/rl/benchmarks/*.csv and <BASE>/rl/<config>_s<seed>/{model.zip, vecnorm.pkl, val_curve.csv, test_episodes.csv}
# =====================================================================================
import pickle
try:
    import stable_baselines3  # noqa: F401  (not preinstalled on Colab)
except ImportError:
    os.system("pip install -q stable-baselines3 gymnasium")
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

RLDIR = BASE / globals().get("RL_DIRNAME", "rl")       # e.g. RL_DIRNAME="rl_pilot" for a throw-away pilot run
RLDIR.mkdir(parents=True, exist_ok=True)
META = json.load(open(BASE / "store" / "meta.json"))
FEATN = META["feat_names"]
DYN_IDX = [FEATN.index(k) for k in ("tfi_4", "tfi_20", "tfi_120", "rv_20", "rv_120", "rv_480",
                                    "rsi_1200", "rsi_2400", "rsi_7200")]   # paper's "dynamic market state" analogue
L_EP, Q, MAXL, MKH = SIMCFG["ep_len"], SIMCFG["q"], SIMCFG["max_lots"], SIMCFG["markout_h"]
RLC = dict(eta=0.5, zeta=0.01,                         # paper's reward hyper-parameters
           max_bias=100.0, max_spread=500.0,           # paper action: bias in [0,100] ticks, full spread in [0,500] ticks
           max_skew=100.0, max_half=250.0,             # direct action: centre skew +-100 ticks, half-spread [0,250]
           gamma_base=1e-4,                            # residual action: AS(gamma=1e-4) base quotes, skew +-100, x[1/4,4]
           n_envs=8, lr=3e-4, n_steps=1024, batch=2048, n_epochs=5, gamma=0.99, gae=0.95, net=[128, 128], n_evals=6)

CONFIGS = {
    # name                state       action      reward       training scenario
    "R0_paper_S0": dict(state="paper", action="paper", reward="paper", scen="S0_paper_optimistic_nofee"),
    "R1_paper_S1": dict(state="paper", action="paper", reward="paper", scen="S1_queue_nofee"),
    "R2_agent": dict(state="agent", action="direct", reward="corrected", scen="S1_queue_nofee"),
    "R3_hand": dict(state="hand", action="direct", reward="corrected", scen="S1_queue_nofee"),
    "R4_dir": dict(state="dir", action="direct", reward="corrected", scen="S1_queue_nofee"),
    "R5_mm": dict(state="mm", action="direct", reward="corrected", scen="S1_queue_nofee"),
    "R6_hand_mm": dict(state="hand_mm", action="direct", reward="corrected", scen="S1_queue_nofee"),
    "R7_residual": dict(state="hand_mm", action="residual", reward="corrected", scen="S1_queue_nofee"),
    "R8_paper_reward": dict(state="hand_mm", action="direct", reward="paper", scen="S1_queue_nofee"),
}


# ----------------------------- data -----------------------------
class DayStore:
    KEYS = ("bid1", "ask1", "bid_off", "ask_off", "bid_sz", "ask_sz", "stale", "tr_ptr", "tr_px", "tr_qty", "tr_side",
            "mid_tk", "featz", "alpha", "emb_dir", "head_dir", "emb_mm", "head_mm")

    def __init__(self, date):
        self.date = date
        for k in self.KEYS:  # memory-mapped: processes share the OS page cache
            setattr(self, k, np.asarray(np.load(BASE / "store" / date / f"{k}.npy", mmap_mode="r")))
        self.N = len(self.mid_tk)
        cst = np.r_[0, np.cumsum(self.stale.astype(np.int64))]
        s = np.arange(CFG["T"], self.N - L_EP - MKH - 2)
        self.train_starts = s[(cst[s + L_EP + MKH + 1] - cst[s]) == 0]
        self.eval_starts = episode_starts(self.stale, L_EP, MKH)   # identical to cell 6

    def sim_args(self):
        return (self.mid_tk, self.bid1, self.ask1, self.bid_off, self.ask_off, self.bid_sz, self.ask_sz, self.tr_ptr,
                self.tr_px, self.tr_qty, self.tr_side)


_DAYS = {}


def day(d):
    if d not in _DAYS:
        _DAYS[d] = DayStore(d)
    return _DAYS[d]


def obs_dim(state):
    return {"agent": 2, "hand": 25, "dir": 69, "mm": 82, "hand_mm": 105, "paper": 2 + 67 + 9}[state]


def build_obs(D, t, inv_lots, k_frac, state):
    """t, inv_lots, k_frac: 1-D arrays (one entry per episode). Returns float32 [n, obs_dim]."""
    parts = [np.stack([inv_lots / MAXL, k_frac], 1)]
    if state in ("hand", "hand_mm"):
        parts.append(D.featz[t])
    if state in ("dir", "paper"):
        parts += [D.emb_dir[t].astype(np.float32), D.head_dir[t].astype(np.float32)]
    if state in ("mm", "hand_mm"):
        parts += [D.emb_mm[t].astype(np.float32), D.head_mm[t].astype(np.float32)]
    if state == "paper":
        parts.append(D.featz[t][:, DYN_IDX])
    return np.concatenate(parts, 1).astype(np.float32)


def map_actions(kind, a, mid, inv_lots, k_rem):
    """a in [-1,1]^2 -> integer bid/ask prices in ticks (post-only + inventory cap applied inside sim_step)."""
    a = np.clip(np.asarray(a, np.float64), -1.0, 1.0)
    if kind == "paper":                       # Guo et al.: reservation = mid - sign(inv) * bias, symmetric spread
        u = (a + 1.0) / 2.0
        r = mid - np.sign(inv_lots) * u[:, 0] * RLC["max_bias"]
        h = u[:, 1] * RLC["max_spread"] / 2.0
        lo, hi = r - h, r + h
    elif kind == "direct":                    # free centre skew + half-spread, learned from scratch
        c = a[:, 0] * RLC["max_skew"]
        h = (a[:, 1] + 1.0) / 2.0 * RLC["max_half"]
        lo, hi = mid + c - h, mid + c + h
    else:                                     # residual on Avellaneda–Stoikov (contribution D); a = 0 -> AS exactly
        g, s2, k = RLC["gamma_base"], CAL["sigma2"], CAL["kappa"]
        r = mid - inv_lots * g * s2 * k_rem
        h = 0.5 * (g * s2 * k_rem + (2.0 / g) * np.log(1.0 + g / k))
        c = a[:, 0] * RLC["max_skew"]
        m = 4.0 ** a[:, 1]
        lo, hi = r + c - h * m, r + c + h * m
    return np.floor(lo).astype(np.int64), np.ceil(hi).astype(np.int64)


def liquidate(st, D, e, taker_fee):
    inv = st[INV]
    if inv > 0:
        px = D.bid1[e] * TICK
        fee = inv * px * taker_fee
        st[CASH] += inv * px - fee
        st[FEES] += fee
    elif inv < 0:
        px = D.ask1[e] * TICK
        fee = -inv * px * taker_fee
        st[CASH] -= -inv * px + fee
        st[FEES] += fee


# ----------------------------- environment -----------------------------
class MMEnv(gym.Env):
    metadata = {}

    def __init__(self, dates, cfg, seed):
        super().__init__()
        self.D_list = [day(d) for d in dates]
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        sc = SIMCFG["scenarios"][cfg["scen"]]
        self.mode, self.mf, self.tf = int(sc["mode"]), sc["maker_bp"] * 1e-4, sc["taker_bp"] * 1e-4
        self.observation_space = spaces.Box(-np.inf, np.inf, (obs_dim(cfg["state"]),), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (2,), np.float32)

    def _obs(self):
        t = self.start + self.i
        return build_obs(self.D, np.array([t]), np.array([self.st[INV] / Q]), np.array([(L_EP - self.i) / L_EP]),
                         self.cfg["state"])[0]

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.D = self.D_list[self.rng.integers(len(self.D_list))]
        self.start = int(self.rng.choice(self.D.train_starts))
        self.i = 0
        self.st = np.zeros(N_STATE)
        self.st[BP] = self.st[AP] = -1.0
        self.mtm = 0.0
        return self._obs(), {}

    def step(self, action):
        D, t = self.D, self.start + self.i
        inv_lots = self.st[INV] / Q
        pb, pa = map_actions(self.cfg["action"], np.asarray(action)[None], D.mid_tk[t : t + 1], np.array([inv_lots]),
                             np.array([L_EP - self.i], np.float64))
        capt0 = self.st[CAPT]
        sim_step(self.st, t, int(pb[0]), int(pa[0]), self.mode, self.mf, Q, MAXL, MKH, *D.sim_args(), TICK)
        s = t + 1
        tp = (self.st[CAPT] - capt0) / (TICK * Q)                         # spread captured this step (tick-lots)
        hp = self.st[INV] / Q * (D.mid_tk[s] - D.mid_tk[t])               # inventory P&L this step (tick-lots)
        self.i += 1
        done = self.i >= L_EP
        if done:
            liquidate(self.st, D, self.start + L_EP, self.tf)
            self.st[INV] = 0.0
        mtm = self.st[CASH] + self.st[INV] * D.mid_tk[s] * TICK
        dpnl = (mtm - self.mtm) / (TICK * Q)
        self.mtm = mtm
        inv_l = self.st[INV] / Q
        if self.cfg["reward"] == "paper":    # Guo et al.: dampened dPnL + trading PnL - inventory penalty
            r = dpnl - max(0.0, RLC["eta"] * dpnl) + tp - RLC["zeta"] * inv_l ** 2
        else:                                # corrected (E): asymmetric dampening of the inventory P&L only (Spooner 2018)
            r = dpnl - max(0.0, RLC["eta"] * hp) - RLC["zeta"] * inv_l ** 2
        obs = np.zeros(self.observation_space.shape, np.float32) if done else self._obs()
        return obs, float(r), done, False, {}


# ----------------------------- batched evaluation (same episodes as cell 6) -----------------------------
@njit
def step_batch(ST, t_arr, pb, pa, mode, mf, q, max_lots, mk_h, mid_tk, bid1, ask1, bid_off, ask_off, bid_sz, ask_sz,
               tr_ptr, tr_px, tr_qty, tr_side, tick):
    for e in range(ST.shape[0]):
        sim_step(ST[e], t_arr[e], pb[e], pa[e], mode, mf, q, max_lots, mk_h, mid_tk, bid1, ask1, bid_off, ask_off,
                 bid_sz, ask_sz, tr_ptr, tr_px, tr_qty, tr_side, tick)


@njit
def quotes_batch(policy, p0, p1, p2, p3, t_arr, k_rem, inv_lots, mid_tk, bid1, ask1, bid_off, ask_off):
    n = t_arr.shape[0]
    pb = np.empty(n, np.int64)
    pa = np.empty(n, np.int64)
    for e in range(n):
        b, a = policy_quotes(policy, p0, p1, p2, p3, t_arr[e], k_rem, inv_lots[e], mid_tk, bid1, ask1, bid_off, ask_off)
        pb[e] = b
        pa[e] = a
    return pb, pa


def eval_day(D, quote_fn, scen):
    sc = SIMCFG["scenarios"][scen]
    starts = D.eval_starts
    E = len(starts)
    ST = np.zeros((E, N_STATE))
    ST[:, BP] = ST[:, AP] = -1.0
    peak, maxdd = np.zeros(E), np.zeros(E)
    args = D.sim_args()
    for i in range(L_EP):
        t = starts + i
        pb, pa = quote_fn(D, t, ST[:, INV] / Q, L_EP - i)
        step_batch(ST, t, pb, pa, int(sc["mode"]), sc["maker_bp"] * 1e-4, Q, MAXL, MKH, *args, TICK)
        mtm = ST[:, CASH] + ST[:, INV] * D.mid_tk[t + 1] * TICK
        peak = np.maximum(peak, mtm)
        maxdd = np.maximum(maxdd, peak - mtm)
    term = ST[:, INV].copy()
    for e in range(E):
        liquidate(ST[e], D, starts[e] + L_EP, sc["taker_bp"] * 1e-4)
    mk = np.where(ST[:, MK_N] > 0, ST[:, MK_SUM] / np.maximum(ST[:, MK_N], 1), np.nan)
    return pd.DataFrame(dict(date=D.date, start=starts, pnl=ST[:, CASH], n_fills=ST[:, NFILL], volume=ST[:, VOL],
                             fees=ST[:, FEES], map_lots=ST[:, ABSPOS] / L_EP, term_inv_lots=term / Q, markout_bps=mk,
                             capture=ST[:, CAPT], max_dd=maxdd))


def eval_policy(quote_fn, dates, scen, label):
    df = pd.concat([eval_day(day(d), quote_fn, scen) for d in dates], ignore_index=True)
    df["scenario"], df["policy"] = scen, label
    return df


def analytic_qf(policy, p0, p1=0.0, p2=0.0, p3=0.0, beta=0.0):
    def qf(D, t, inv_lots, k_rem):
        pb, pa = quotes_batch(policy, float(p0), float(p1), float(p2), float(p3), t, float(k_rem), inv_lots,
                              D.mid_tk, D.bid1, D.ask1, D.bid_off, D.ask_off)
        if beta != 0.0:   # signal-skewed AS: shift both quotes by beta * alpha_hat (predicted 10 s mid change, ticks)
            sh = np.round(beta * D.alpha[t]).astype(np.int64)
            pb, pa = pb + sh, pa + sh
        return pb, pa
    return qf


def none_qf(D, t, inv_lots, k_rem):
    n = len(t)
    return np.full(n, -1, np.int64), np.full(n, -1, np.int64)


def rl_qf(model, vecnorm, cfg):
    def qf(D, t, inv_lots, k_rem):
        obs = build_obs(D, t, inv_lots, np.full(len(t), k_rem / L_EP), cfg["state"])
        a, _ = model.predict(vecnorm.normalize_obs(obs), deterministic=True)
        return map_actions(cfg["action"], a, D.mid_tk[t], inv_lots, np.float64(k_rem))
    return qf


# ----------------------------- benchmarks (re-computed with the batched evaluator) -----------------------------
def run_benchmarks():
    out = RLDIR / "benchmarks"
    out.mkdir(exist_ok=True)
    s2, k, A = CAL["sigma2"], CAL["kappa"], CAL["A"]
    pols = {"DoNothing": none_qf, "Fixed_1": analytic_qf(0, 0), "Sym_100": analytic_qf(4, 100)}
    for g in SIMCFG["gammas"]:
        pols[f"AS_g{g:g}"] = analytic_qf(2, g, s2, k)
        pols[f"GLFT_g{g:g}"] = analytic_qf(3, g, s2, k, A)
        for b in (0.5, 1.0, 2.0, 4.0):
            pols[f"ASskew_g{g:g}_b{b:g}"] = analytic_qf(2, g, s2, k, beta=b)
    rows = []
    t0 = time.time()
    for split, dates in (("val", CFG["val"]), ("test", CFG["test"])):
        for scen in SIMCFG["scenarios"]:
            for name, qf in pols.items():
                df = eval_policy(qf, dates, scen, name)
                df["split"] = split
                rows.append(df)
            print(f"  benchmarks {split} {scen} done ({time.time()-t0:.0f}s)", flush=True)
    bench = pd.concat(rows, ignore_index=True)
    bench.to_csv(out / "episodes.csv", index=False)
    # tune gamma / beta on validation (episode Sharpe), per scenario and family
    vs = summarise(bench[bench.split == "val"])
    sel = []
    for scen in SIMCFG["scenarios"]:
        for fam in ("AS_", "GLFT_", "ASskew_"):
            c = vs[(vs.scenario == scen) & vs.policy.str.startswith(fam)]
            b = c.loc[c.sharpe_ep.fillna(-np.inf).idxmax()]
            sel.append(dict(scenario=scen, family=fam.rstrip("_"), chosen=b.policy, val_sharpe_ep=b.sharpe_ep,
                            val_pnl_mean=b.pnl_mean))
    pd.DataFrame(sel).to_csv(out / "selection.csv", index=False)
    summarise(bench[bench.split == "test"]).to_csv(out / "summary_test_all.csv", index=False)
    print(pd.DataFrame(sel).to_string(index=False))


# ----------------------------- PPO training -----------------------------
def train_run(name, seed, total_steps):
    cfg = CONFIGS[name]
    run_dir = RLDIR / f"{name}_s{seed}"
    if (run_dir / "test_episodes.csv").exists():
        print("skip (done)", run_dir.name)
        return
    run_dir.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    venv = DummyVecEnv([lambda i=i: MMEnv(CFG["train"], cfg, seed * 1000 + i) for i in range(RLC["n_envs"])])
    venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=RLC["gamma"])
    model = PPO("MlpPolicy", venv, learning_rate=RLC["lr"], n_steps=RLC["n_steps"], batch_size=RLC["batch"],
                n_epochs=RLC["n_epochs"], gamma=RLC["gamma"], gae_lambda=RLC["gae"], ent_coef=0.0, clip_range=0.2,
                policy_kwargs=dict(net_arch=RLC["net"]), seed=seed, device="cpu", verbose=0)
    chunk = total_steps // RLC["n_evals"]
    best, curve, t0 = -np.inf, [], time.time()
    for k in range(RLC["n_evals"]):
        model.learn(chunk, reset_num_timesteps=(k == 0))
        venv.training = False
        val = eval_policy(rl_qf(model, venv, cfg), CFG["val"], cfg["scen"], name)
        venv.training = True
        score = float(val.pnl.mean())
        curve.append(dict(steps=(k + 1) * chunk, val_pnl_mean=score, val_fills=float(val.n_fills.mean()),
                          val_map=float(val.map_lots.mean()), sec=round(time.time() - t0)))
        print(f"[{name} s{seed}] {(k+1)*chunk:>9,} steps  val PnL/ep ${score:8.3f}  fills/ep {val.n_fills.mean():7.1f}"
              f"  ({time.time()-t0:.0f}s)", flush=True)
        if score > best:
            best = score
            model.save(run_dir / "model.zip")
            venv.save(run_dir / "vecnorm.pkl")
    pd.DataFrame(curve).to_csv(run_dir / "val_curve.csv", index=False)
    model = PPO.load(run_dir / "model.zip", device="cpu")
    vn = VecNormalize.load(run_dir / "vecnorm.pkl", DummyVecEnv([lambda: MMEnv(CFG["train"], cfg, 0)]))
    vn.training = False
    test = pd.concat([eval_policy(rl_qf(model, vn, cfg), CFG["test"], scen, name) for scen in SIMCFG["scenarios"]],
                     ignore_index=True)
    test["seed"] = seed
    test.to_csv(run_dir / "test_episodes.csv", index=False)
    s = summarise(test)
    print(s[["scenario", "pnl_mean", "pnl_se", "fills_per_ep", "map_lots", "markout_bps"]].round(4).to_string(index=False))


RL_MODE = globals().get("RL_MODE", "train")
if RL_MODE == "benchmarks":
    run_benchmarks()
elif RL_MODE == "train":
    jobs = globals().get("RL_JOBS") or [(n, s) for n in globals().get("RL_RUNS", list(CONFIGS))
                                        for s in globals().get("RL_SEEDS", [0, 1, 2])]
    for name, seed in jobs:
        train_run(name, int(seed), int(globals().get("RL_STEPS", 1_500_000)))
