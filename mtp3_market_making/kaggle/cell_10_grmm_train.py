# =====================================================================================
# CELL 10 — GRMM: Gated Residual Market Maker (new DRL agent) — BUILD + TRAIN
#
#   Architecture (actor-critic, trained with our own PPO = same hyper-parameters as cell 8):
#     state (hand_mm, 105-d) ─► actor trunk MLP ─┬─► edge heads (auxiliary, supervised by the simulator):
#                                                │     fill logit per side  (will this side's quote fill next step?)
#                                                │     markout per side     (mid 10 s later minus our price, if filled)
#                                                ├─► gate head: Bernoulli(quote bid), Bernoulli(quote ask)
#                                                │     input = [trunk, predicted edge (stop-gradient)]
#                                                └─► residual head: Gaussian(skew, spread-scale) on top of
#                                                      Avellaneda–Stoikov(gamma=1e-4)   (exactly R7's action map)
#     state ─► critic MLP ─► V(s)
#   Quote per side = gate open ? AS quote + residual : no quote.
#
#   Edge-head labels come from a SHADOW book: a copy of the simulator that always quotes the same prices, so a
#   label exists even when the real gate is closed ("what would have happened had I quoted this side").
#
#   Quoting obligation (uptime): a side counts as "quoted" when its order is live within UPTIME_BP of the mid.
#   Reward = R7's corrected reward  - lam * (share of the two sides NOT quoted)   [tick-lots per step]
#   Sweeping lam traces a PnL-vs-uptime frontier that is compared with classical rules in cell 11.
#
# Needs (same runtime): cell 1, cell 6 with RUN_BASELINES=False, cell 7 store on disk, cell 8 with RL_MODE="none".
# Globals (set before running):  GRMM_MODE = "train" | "none"      GRMM_STEPS = 3_000_000
#                                GRMM_RUNS = list of variant names  GRMM_SEEDS = [0, 1, 2]   (or GRMM_JOBS)
# Writes <BASE>/grmm/<variant>_s<seed>/{model.pt, val_curve.csv}. Finished runs are skipped on re-run.
# =====================================================================================
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal, Bernoulli

GDIR = BASE / globals().get("GRMM_DIRNAME", "grmm")
GDIR.mkdir(parents=True, exist_ok=True)
GSTATE = "hand_mm"                       # same state as R6/R7/R8
GSCEN = "S1_queue_nofee"                 # training scenario (as R2–R8)
GC = dict(uptime_bp=float(globals().get("GRMM_UPTIME_BP", 2.0)),   # obligation band: within 2 bp of mid (~155 ticks)
          #   (5 bp was tested and is too loose: quoting 200 ticks away counts as "quoting" yet almost never fills)
          n_envs=64, n_steps=128,        # 8192 samples per update (cell 8: 8 envs x 1024)
          batch=2048, n_epochs=5, lr=3e-4, gamma=0.99, gae=0.95, clip=0.2, vf_coef=0.5, max_grad=0.5,
          ent_gate=0.005,                # small entropy bonus on the gate only (keeps it from collapsing early)
          aux_coef=0.5, w_fill=1.0, w_mk=0.25, mk_scale=100.0,   # markout targets in units of 100 ticks
          gate_bias0=2.0,                # gate starts ~88% open -> the agent starts close to R7
          hidden=128, n_evals=6)

GVARIANTS = {
    # name           gate   edge heads  action map   lam (uptime penalty, tick-lots/step)
    "GRMM_l0":      dict(gate=True,  aux=True,  action="residual", lam=0.0),
    "GRMM_l0.1":    dict(gate=True,  aux=True,  action="residual", lam=0.1),
    "GRMM_l0.3":    dict(gate=True,  aux=True,  action="residual", lam=0.3),
    "GRMM_l1":      dict(gate=True,  aux=True,  action="residual", lam=1.0),
    "noAux_l0.3":   dict(gate=True,  aux=False, action="residual", lam=0.3),   # ablation: no edge heads
    "noGate_l0.3":  dict(gate=False, aux=True,  action="residual", lam=0.3),   # ablation: always quote (R7 + heads)
    "noResid_l0.3": dict(gate=True,  aux=True,  action="direct",   lam=0.3),   # ablation: no AS prior (R6 map)
}


# ----------------------------- simulator helpers -----------------------------
@njit
def step_rows(ST, rows, t_arr, pb, pa, mode, mf, q, max_lots, mk_h, mid_tk, bid1, ask1, bid_off, ask_off, bid_sz,
              ask_sz, tr_ptr, tr_px, tr_qty, tr_side, tick):
    """sim_step for ST[rows[j]] (in place); returns the filled quantity per side."""
    n = rows.shape[0]
    fb = np.zeros(n)
    fa = np.zeros(n)
    for j in range(n):
        b, a = sim_step(ST[rows[j]], t_arr[j], pb[j], pa[j], mode, mf, q, max_lots, mk_h, mid_tk, bid1, ask1,
                        bid_off, ask_off, bid_sz, ask_sz, tr_ptr, tr_px, tr_qty, tr_side, tick)
        fb[j] = b
        fa[j] = a
    return fb, fa


def clamp_post_only(D, t, pb, pa):
    """Prices after the simulator's post-only clamp (used for uptime and markout labels)."""
    return np.minimum(pb, D.ask1[t].astype(np.int64) - 1), np.maximum(pa, D.bid1[t].astype(np.int64) + 1)


def quoted_mask(D, t, pb, pa):
    """Per side: order requested AND within the uptime band around the mid."""
    m = D.mid_tk[t].astype(np.float64)
    band = GC["uptime_bp"] * 1e-4 * m
    pbc, pac = clamp_post_only(D, t, pb, pa)
    return (pb >= 0) & (np.abs(pbc - m) <= band), (pa >= 0) & (np.abs(pac - m) <= band)


# ----------------------------- batched training environment -----------------------------
class GBatchEnv:
    """n parallel episodes of the cell-6 simulator (same dynamics, reward and resets as cell 8's MMEnv)."""

    def __init__(self, dates, v, seed, n):
        self.Ds = [day(d) for d in dates]
        self.v, self.n = v, n
        self.rng = np.random.default_rng(seed)
        sc = SIMCFG["scenarios"][GSCEN]
        self.mode, self.mf, self.tf = int(sc["mode"]), sc["maker_bp"] * 1e-4, sc["taker_bp"] * 1e-4
        self.ST, self.SH = np.zeros((n, N_STATE)), np.zeros((n, N_STATE))     # real book, shadow book
        self.di, self.start = np.zeros(n, np.int64), np.zeros(n, np.int64)
        self.i, self.mtm = np.zeros(n, np.int64), np.zeros(n)
        for k in range(n):
            self._reset(k)

    def _reset(self, k):
        self.di[k] = self.rng.integers(len(self.Ds))
        self.start[k] = int(self.rng.choice(self.Ds[self.di[k]].train_starts))
        self.i[k] = 0
        for A in (self.ST, self.SH):
            A[k] = 0.0
            A[k, BP] = A[k, AP] = -1.0
        self.mtm[k] = 0.0

    def _groups(self):
        for d in np.unique(self.di):
            yield self.Ds[d], np.nonzero(self.di == d)[0]

    def obs(self):
        out = np.empty((self.n, obs_dim(GSTATE)), np.float32)
        for D, rows in self._groups():
            out[rows] = build_obs(D, self.start[rows] + self.i[rows], self.ST[rows, INV] / Q,
                                  (L_EP - self.i[rows]) / L_EP, GSTATE)
        return out

    def step(self, a, g):
        n = self.n
        r, done = np.zeros(n), np.zeros(n, bool)
        lab, on = np.zeros((n, 4)), np.zeros((n, 2))
        for D, rows in self._groups():
            t = self.start[rows] + self.i[rows]
            s = t + 1
            pb, pa = map_actions(self.v["action"], a[rows], D.mid_tk[t], self.ST[rows, INV] / Q,
                                 (L_EP - self.i[rows]).astype(np.float64))
            gb, ga = g[rows, 0] > 0.5, g[rows, 1] > 0.5
            rpb, rpa = np.where(gb, pb, -1), np.where(ga, pa, -1)
            ob, oa = quoted_mask(D, t, rpb, rpa)
            on[rows, 0], on[rows, 1] = ob, oa
            args = D.sim_args()
            step_rows(self.ST, rows, t, rpb, rpa, self.mode, self.mf, Q, MAXL, MKH, *args, TICK)
            fb, fa = step_rows(self.SH, rows, t, pb, pa, self.mode, self.mf, Q, 10 ** 9, MKH, *args, TICK)
            pbc, pac = clamp_post_only(D, t, pb, pa)
            sm = np.minimum(s + MKH, D.N - 1)
            lab[rows, 0], lab[rows, 1] = fb > 0, fa > 0
            lab[rows, 2] = D.mid_tk[sm] - pbc                    # markout of a bid fill (ticks, + = good)
            lab[rows, 3] = pac - D.mid_tk[sm]                    # markout of an ask fill
            hp = self.ST[rows, INV] / Q * (D.mid_tk[s] - D.mid_tk[t])
            self.i[rows] += 1
            for k in rows[self.i[rows] >= L_EP]:
                liquidate(self.ST[k], D, self.start[k] + L_EP, self.tf)
                self.ST[k, INV] = 0.0
            mtm = self.ST[rows, CASH] + self.ST[rows, INV] * D.mid_tk[s] * TICK
            dpnl = (mtm - self.mtm[rows]) / (TICK * Q)
            self.mtm[rows] = mtm
            inv_l = self.ST[rows, INV] / Q
            r[rows] = (dpnl - np.maximum(0.0, RLC["eta"] * hp) - RLC["zeta"] * inv_l ** 2
                       - self.v["lam"] * (1.0 - (ob.astype(float) + oa) / 2.0))
            done[rows] = self.i[rows] >= L_EP
        for k in np.nonzero(done)[0]:
            self._reset(k)
        return r, done, lab, on


# ----------------------------- network -----------------------------
def _init(layer, gain, bias=0.0):
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.constant_(layer.bias, bias)
    return layer


class GRMMNet(nn.Module):
    def __init__(self, obs_n, v):
        super().__init__()
        h, g2 = GC["hidden"], np.sqrt(2.0)
        self.gate_on, self.aux = v["gate"], v["aux"]
        self.trunk = nn.Sequential(_init(nn.Linear(obs_n, h), g2), nn.Tanh(), _init(nn.Linear(h, h), g2), nn.Tanh())
        self.critic = nn.Sequential(_init(nn.Linear(obs_n, h), g2), nn.Tanh(), _init(nn.Linear(h, h), g2), nn.Tanh(),
                                    _init(nn.Linear(h, 1), 1.0))
        self.mu = _init(nn.Linear(h, 2), 0.01)
        self.log_std = nn.Parameter(torch.zeros(2))
        self.fill = _init(nn.Linear(h, 2), 0.01, float(np.log(0.005 / 0.995)))   # fills are rare (~0.5%/step)
        self.mk = _init(nn.Linear(h, 2), 0.01)
        self.gate = _init(nn.Linear(h + 6, 2), 0.01, GC["gate_bias0"])

    def forward(self, x):
        z = self.trunk(x)
        fl, mk = self.fill(z), self.mk(z)
        if self.aux:   # predicted edge per side = P(fill) * markout-if-filled; the gate sees it, without gradient
            ex = torch.cat([fl, mk, 100.0 * torch.sigmoid(fl) * mk], 1).detach()
        else:
            ex = torch.zeros(x.shape[0], 6)
        return self.mu(z), self.gate(torch.cat([z, ex], 1)), fl, mk

    def value(self, x):
        return self.critic(x).squeeze(-1)

    def dist_terms(self, mu, gl, a, g):
        nd = Normal(mu, self.log_std.exp())
        lp, ent = nd.log_prob(a).sum(1), nd.entropy().sum(1)
        gent = torch.zeros_like(lp)
        if self.gate_on:
            bd = Bernoulli(logits=gl)
            lp = lp + bd.log_prob(g).sum(1)
            gent = bd.entropy().sum(1)
        return lp, ent, gent


class RMS:
    """Running mean/variance (as SB3's VecNormalize)."""

    def __init__(self, shape):
        self.mean, self.var, self.count = np.zeros(shape), np.ones(shape), 1e-4

    def update(self, x):
        bm, bv, bc = x.mean(0), x.var(0), x.shape[0]
        d, tot = bm - self.mean, self.count + bc
        self.mean = self.mean + d * bc / tot
        self.var = (self.var * self.count + bv * bc + d ** 2 * self.count * bc / tot) / tot
        self.count = tot


def norm_obs(x, mean, var):
    return np.clip((x - mean) / np.sqrt(var + 1e-8), -10.0, 10.0).astype(np.float32)


# ----------------------------- evaluation (cell-8 evaluator + uptime) -----------------------------
def eval_day_u(D, quote_fn, scen):
    acc = dict(b=0.0, a=0.0)

    def wrapped(D_, t, inv_lots, k_rem):
        pb, pa = quote_fn(D_, t, inv_lots, k_rem)
        ob, oa = quoted_mask(D_, t, pb, pa)
        acc["b"], acc["a"] = acc["b"] + ob, acc["a"] + oa
        return pb, pa

    df = eval_day(D, wrapped, scen)
    df["uptime_bid"], df["uptime_ask"] = acc["b"] / L_EP, acc["a"] / L_EP
    df["uptime"] = (df.uptime_bid + df.uptime_ask) / 2.0
    return df


def eval_policy_u(quote_fn, dates, scen, label):
    df = pd.concat([eval_day_u(day(d), quote_fn, scen) for d in dates], ignore_index=True)
    df["scenario"], df["policy"] = scen, label
    return df


def grmm_qf(net, mean, var, v, log=None, log_every=10):
    """Deterministic GRMM policy: Gaussian mean, gate open iff logit > 0. `log` collects gate probabilities."""
    def qf(D, t, inv_lots, k_rem):
        obs = build_obs(D, t, inv_lots, np.full(len(t), k_rem / L_EP), GSTATE)
        with torch.no_grad():
            mu, gl, fl, mk = net(torch.from_numpy(norm_obs(obs, mean, var)))
        a = np.clip(mu.numpy(), -1.0, 1.0)
        pb, pa = map_actions(v["action"], a, D.mid_tk[t], inv_lots, np.float64(k_rem))
        if v["gate"]:
            gate = gl.numpy() > 0.0
            pb, pa = np.where(gate[:, 0], pb, -1), np.where(gate[:, 1], pa, -1)
        if log is not None and (L_EP - k_rem) % log_every == 0:
            pg = torch.sigmoid(gl).numpy() if v["gate"] else np.ones((len(t), 2))
            log.append(pd.DataFrame(dict(date=D.date, t=t, k_rem=k_rem, inv=inv_lots, alpha=D.alpha[t],
                                         rv_20=D.featz[t][:, FEATN.index("rv_20")], p_bid=pg[:, 0], p_ask=pg[:, 1],
                                         pfill_bid=torch.sigmoid(fl[:, 0]).numpy(),
                                         pfill_ask=torch.sigmoid(fl[:, 1]).numpy(),
                                         mk_bid=mk[:, 0].numpy() * GC["mk_scale"],
                                         mk_ask=mk[:, 1].numpy() * GC["mk_scale"])))
        return pb, pa
    return qf


def penalised_score(df, lam):
    """Episode objective in USD: PnL minus the uptime penalty the agent was trained with."""
    return float(df.pnl.mean() - lam * TICK * Q * L_EP * (1.0 - df.uptime.mean()))


# ----------------------------- PPO training -----------------------------
def train_grmm(name, seed, total_steps):
    v = GVARIANTS[name]
    run_dir = GDIR / f"{name}_s{seed}"
    if (run_dir / "val_curve.csv").exists():
        print("skip (done)", run_dir.name)
        return
    run_dir.mkdir(exist_ok=True)
    torch.manual_seed(seed)
    torch.set_num_threads(int(globals().get("GRMM_THREADS", 2)))
    rng = np.random.default_rng(seed + 12345)
    n, T = GC["n_envs"], GC["n_steps"]
    env = GBatchEnv(CFG["train"], v, seed, n)
    od = obs_dim(GSTATE)
    net = GRMMNet(od, v)
    opt = torch.optim.Adam(net.parameters(), lr=GC["lr"], eps=1e-5)
    orms, rrms, ret_acc = RMS((od,)), RMS(()), np.zeros(n)
    n_upd = max(1, total_steps // (n * T))
    eval_at = set(np.linspace(n_upd / GC["n_evals"], n_upd, GC["n_evals"]).round().astype(int))
    best, curve, t0 = -np.inf, [], time.time()
    raw = env.obs()
    for u in range(1, n_upd + 1):
        B_o, B_a, B_g, B_lp, B_v, B_r, B_d, B_lab = [], [], [], [], [], [], [], []
        up_sum = 0.0
        for _ in range(T):
            orms.update(raw)
            o = norm_obs(raw, orms.mean, orms.var)
            with torch.no_grad():
                ot = torch.from_numpy(o)
                mu, gl, _, _ = net(ot)
                a = mu + net.log_std.exp() * torch.randn_like(mu)
                g = torch.bernoulli(torch.sigmoid(gl)) if v["gate"] else torch.ones_like(gl)
                lp, _, _ = net.dist_terms(mu, gl, a, g)
                val = net.value(ot)
            r, d, lab, on = env.step(a.numpy(), g.numpy())
            up_sum += on.mean()
            ret_acc = ret_acc * GC["gamma"] + r
            rrms.update(ret_acc)
            rn = np.clip(r / np.sqrt(rrms.var + 1e-8), -10.0, 10.0)
            ret_acc[d] = 0.0
            B_o.append(o); B_a.append(a.numpy()); B_g.append(g.numpy()); B_lp.append(lp.numpy())
            B_v.append(val.numpy()); B_r.append(rn); B_d.append(d); B_lab.append(lab)
            raw = env.obs()
        with torch.no_grad():
            last_v = net.value(torch.from_numpy(norm_obs(raw, orms.mean, orms.var))).numpy()
        V, R, Dn = np.array(B_v), np.array(B_r), np.array(B_d, dtype=float)
        adv, gae = np.zeros_like(R), np.zeros(n)
        for k in reversed(range(T)):
            nv = last_v if k == T - 1 else V[k + 1]
            nt = 1.0 - Dn[k]
            delta = R[k] + GC["gamma"] * nv * nt - V[k]
            gae = delta + GC["gamma"] * GC["gae"] * nt * gae
            adv[k] = gae
        ret = adv + V
        f = lambda x: torch.as_tensor(np.asarray(x).reshape(n * T, *np.asarray(x).shape[2:]), dtype=torch.float32)
        O, A, G, LP0, ADV, RET, LAB = f(B_o), f(B_a), f(B_g), f(B_lp), f(adv), f(ret), f(B_lab)
        stats = []
        for _ in range(GC["n_epochs"]):
            perm = torch.from_numpy(rng.permutation(n * T))
            for j in range(0, n * T, GC["batch"]):
                idx = perm[j : j + GC["batch"]]
                mu, gl, fl, mk = net(O[idx])
                lp, ent, gent = net.dist_terms(mu, gl, A[idx], G[idx])
                ad = ADV[idx]
                ad = (ad - ad.mean()) / (ad.std() + 1e-8)
                ratio = torch.exp(lp - LP0[idx])
                pg = -torch.min(ad * ratio, ad * torch.clamp(ratio, 1 - GC["clip"], 1 + GC["clip"])).mean()
                vl = F.mse_loss(net.value(O[idx]), RET[idx])
                lb = LAB[idx]
                bce = F.binary_cross_entropy_with_logits(fl, lb[:, :2])
                filled = lb[:, :2] > 0.5
                hub = (F.huber_loss(mk[filled], lb[:, 2:][filled] / GC["mk_scale"]) if filled.any()
                       else torch.zeros(()))
                aux = GC["w_fill"] * bce + GC["w_mk"] * hub
                loss = pg + GC["vf_coef"] * vl - GC["ent_gate"] * gent.mean() + (GC["aux_coef"] * aux if v["aux"] else 0.0)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), GC["max_grad"])
                opt.step()
                stats.append((pg.item(), vl.item(), bce.item(), hub.item(), gent.mean().item()))
        if u in eval_at:
            net.eval()
            valdf = eval_policy_u(grmm_qf(net, orms.mean, orms.var, v), CFG["val"], GSCEN, name)
            net.train()
            score = penalised_score(valdf, v["lam"])
            st = np.mean(stats, 0)
            curve.append(dict(steps=u * n * T, val_score=score, val_pnl_mean=float(valdf.pnl.mean()),
                              val_uptime=float(valdf.uptime.mean()), val_fills=float(valdf.n_fills.mean()),
                              train_uptime=up_sum / T, pg_loss=st[0], v_loss=st[1], aux_bce=st[2], aux_huber=st[3],
                              gate_entropy=st[4], std0=float(net.log_std.exp()[0]), std1=float(net.log_std.exp()[1]),
                              sec=round(time.time() - t0)))
            print(f"[{name} s{seed}] {u*n*T:>9,} steps  val score ${score:8.3f}  PnL ${valdf.pnl.mean():8.3f}  "
                  f"uptime {valdf.uptime.mean():5.2f}  fills/ep {valdf.n_fills.mean():6.1f}  "
                  f"bce {st[2]:.4f}  ({time.time()-t0:.0f}s)", flush=True)
            if score > best:
                best = score
                torch.save(dict(state=net.state_dict(), obs_mean=orms.mean, obs_var=orms.var, variant=name, v=v,
                                GC=GC, seed=seed, steps=u * n * T), run_dir / "model.pt")
    pd.DataFrame(curve).to_csv(run_dir / "val_curve.csv", index=False)


def load_grmm(run_dir):
    ck = torch.load(run_dir / "model.pt", map_location="cpu", weights_only=False)
    net = GRMMNet(obs_dim(GSTATE), ck["v"])
    net.load_state_dict(ck["state"])
    net.eval()
    return net, ck["obs_mean"], ck["obs_var"], ck["v"]


GRMM_MODE = globals().get("GRMM_MODE", "train")
if GRMM_MODE == "train":
    _jobs = globals().get("GRMM_JOBS") or [(nm, s) for s in globals().get("GRMM_SEEDS", [0, 1, 2])
                                            for nm in globals().get("GRMM_RUNS", list(GVARIANTS))]   # seed-major
    for _nm, _s in _jobs:
        train_grmm(_nm, int(_s), int(globals().get("GRMM_STEPS", 3_000_000)))
