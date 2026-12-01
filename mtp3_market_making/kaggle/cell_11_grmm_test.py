# =====================================================================================
# CELL 11 — GRMM: TEST + REPORT (uptime-vs-PnL frontier, ablations, gate behaviour)
#   1. Tests every trained GRMM run (best-val checkpoint) on the 424 test episodes under S0–S3 (+ val S1 for matching).
#   2. Evaluates a family of classical rules with different uptimes on the same episodes:
#        DoNothing, AS / GLFT (6 gammas), symmetric offsets, ASskew, and AS with a quote gate driven by the ridge
#        forecast alpha_hat ("one-sided": drop the side the forecast says will be run over; "calm": quote only when
#        |alpha_hat| is small) or a random gate.
#   3. Matched comparison: each GRMM variant vs the classical rule with the best VAL PnL among those whose VAL uptime
#      is at least the variant's VAL uptime (minus 0.02). Paired bootstrap CIs on the TEST episodes.
#   4. Ablations (paired): full GRMM vs no edge heads / no gate / no AS prior; GRMM vs R7, AS(1e-4), DoNothing.
#   5. Figures: frontier per scenario, gate-open probability vs forecast and volatility, validation curves.
# Needs: cells 1, 6 (RUN_BASELINES=False), 8 (RL_MODE="none"), 10 (GRMM_MODE="none" if training already ran).
# Writes <BASE>/grmm/<run>/test_episodes.csv, <BASE>/grmm_report/*, and zips the report to <BASE>/mtp3_grmm.zip
# =====================================================================================
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

GREP = BASE / globals().get("GRMM_REPORT_DIRNAME", "grmm_report")
GREP.mkdir(parents=True, exist_ok=True)
SCEN = list(SIMCFG["scenarios"])
SHORT = {"S0_paper_optimistic_nofee": "S0 optimistic, no fee", "S1_queue_nofee": "S1 queue, no fee",
         "S2_queue_rebate": "S2 queue, rebate", "S3_queue_retail": "S3 queue, retail fee"}
t_start = time.time()

# ---- 1. test every trained run ----
runs = sorted(p for p in GDIR.iterdir() if (p / "model.pt").exists() and (p / "val_curve.csv").exists())
print(f"{len(runs)} trained GRMM runs found in {GDIR}")
for rd in runs:
    if (rd / "test_episodes.csv").exists():
        continue
    name, seed = rd.name.rsplit("_s", 1)
    net, mu_, var_, v = load_grmm(rd)
    qf = grmm_qf(net, mu_, var_, v)
    parts = [eval_policy_u(qf, CFG["val"], GSCEN, name).assign(split="val")]
    parts += [eval_policy_u(qf, CFG["test"], sc, name).assign(split="test") for sc in SCEN]
    df = pd.concat(parts, ignore_index=True)
    df["seed"] = int(seed)
    df.to_csv(rd / "test_episodes.csv", index=False)
    print(f"  tested {rd.name} ({time.time()-t_start:.0f}s)", flush=True)
G = pd.concat([pd.read_csv(rd / "test_episodes.csv") for rd in runs], ignore_index=True) if runs else pd.DataFrame()

# ---- 2. classical rules with different uptimes ----
def gated_qf(base, rule, th):
    def qf(D, t, inv_lots, k_rem):
        pb, pa = base(D, t, inv_lots, k_rem)
        al = np.asarray(D.alpha[t], np.float64)
        if rule == "onesided":      # forecast says price falls -> don't bid; rises -> don't offer
            pb, pa = np.where(al < -th, -1, pb), np.where(al > th, -1, pa)
        elif rule == "calm":        # quote both sides only when the forecast is weak
            off = np.abs(al) > th
            pb, pa = np.where(off, -1, pb), np.where(off, -1, pa)
        else:                       # random gate, keep each side with probability th (deterministic hash of t)
            hb = (t.astype(np.int64) * 2654435761) % 1000
            ha = ((t.astype(np.int64) + 7919) * 2654435761) % 1000
            pb, pa = np.where(hb < th * 1000, pb, -1), np.where(ha < th * 1000, pa, -1)
        return pb, pa
    return qf


cl_path = GREP / "classical_episodes.csv"
if cl_path.exists():
    C = pd.read_csv(cl_path)
else:
    s2, k, A = CAL["sigma2"], CAL["kappa"], CAL["A"]
    absal = np.abs(np.concatenate([np.asarray(day(d).alpha, np.float64) for d in CFG["val"]]))
    qs = {f"q{int(p*100)}": float(np.quantile(absal, p)) for p in (0.25, 0.5, 0.75, 0.9)}
    pols = {"DoNothing": none_qf}
    for g in SIMCFG["gammas"]:
        pols[f"AS_g{g:g}"] = analytic_qf(2, g, s2, k)
        pols[f"GLFT_g{g:g}"] = analytic_qf(3, g, s2, k, A)
    for o in (1, 5, 20, 50, 100, 120, 140, 150, 200, 300):   # 120-150: just inside the 2 bp band
        pols[f"Sym_{o}"] = analytic_qf(4, o)
    for b in (1.0, 2.0, 4.0):
        pols[f"ASskew_g0.0001_b{b:g}"] = analytic_qf(2, 1e-4, s2, k, beta=b)
    for g in (1e-5, 1e-4):
        base = analytic_qf(2, g, s2, k)
        for qn, th in qs.items():
            pols[f"AS_g{g:g}_onesided_{qn}"] = gated_qf(base, "onesided", th)
            pols[f"AS_g{g:g}_calm_{qn}"] = gated_qf(base, "calm", th)
        for p in (0.25, 0.5, 0.75):
            pols[f"AS_g{g:g}_random_{p:g}"] = gated_qf(base, "random", p)
    parts = []
    for nm, qf in pols.items():
        parts.append(eval_policy_u(qf, CFG["val"], GSCEN, nm).assign(split="val"))
        for sc in SCEN:
            parts.append(eval_policy_u(qf, CFG["test"], sc, nm).assign(split="test"))
    C = pd.concat(parts, ignore_index=True)
    C["seed"] = -1
    C.to_csv(cl_path, index=False)
    json.dump(qs, open(GREP / "alpha_thresholds.json", "w"), indent=2)
    print(f"classical rules: {len(pols)} policies evaluated ({time.time()-t_start:.0f}s)", flush=True)


def family(p):
    if p == "DoNothing":
        return "DoNothing"
    for key in ("onesided", "calm", "random"):
        if f"_{key}_" in p:
            return f"AS+{key} gate"
    return p.split("_")[0]


# R7 (cell 8) for reference, if its runs exist in this runtime
r7 = [p / "test_episodes.csv" for p in sorted(RLDIR.glob("R7_residual_s*")) if (p / "test_episodes.csv").exists()]
R7 = pd.concat([pd.read_csv(p) for p in r7], ignore_index=True).assign(split="test") if r7 else pd.DataFrame()
if len(R7) and "uptime" not in R7:
    R7["uptime"] = np.nan

# ---- 3. one per-episode table: seed-averaged agents + classical rules ----
KEY = ["split", "scenario", "policy", "date", "start"]
COLS = ["pnl", "n_fills", "uptime", "markout_bps", "map_lots"]
agents = pd.concat([x for x in (G, R7) if len(x)], ignore_index=True)
EPA = agents.groupby(KEY)[COLS].mean().reset_index() if len(agents) else pd.DataFrame(columns=KEY + COLS)
EP = pd.concat([EPA, C[KEY + COLS]], ignore_index=True)


def boot_ci(x, n=2000, seed=0):
    x = np.asarray(x, np.float64)
    m = np.random.default_rng(seed).integers(0, len(x), (n, len(x)))
    return tuple(np.percentile(x[m].mean(1), [2.5, 97.5]))


def paired(split, scen, a, b):
    x = EP[(EP.split == split) & (EP.scenario == scen) & (EP.policy == a)].set_index(["date", "start"]).pnl
    y = EP[(EP.split == split) & (EP.scenario == scen) & (EP.policy == b)].set_index(["date", "start"]).pnl
    j = x.index.intersection(y.index)
    if len(j) == 0:
        return None
    d = (x[j] - y[j]).values
    lo, hi = boot_ci(d)
    return dict(scenario=scen, a=a, b=b, n=len(d), mean_diff=float(d.mean()), ci95_lo=lo, ci95_hi=hi,
                a_better_share=float((d > 0).mean()))


# summary table (test) with seed spread for the agents
seed_pnl = agents[agents.split == "test"].groupby(["scenario", "policy", "seed"]).pnl.mean() if len(agents) else None
rows = []
for (scen, pol), g in EP[EP.split == "test"].groupby(["scenario", "policy"]):
    lo, hi = boot_ci(g.pnl)
    sd = np.nan
    if seed_pnl is not None and (scen, pol) in seed_pnl.droplevel("seed").index:
        sd = float(seed_pnl.loc[(scen, pol)].std())
    rows.append(dict(scenario=scen, policy=pol, family=family(pol) if pol in set(C.policy) else "agent", n_ep=len(g),
                     pnl_mean=g.pnl.mean(), ci95_lo=lo, ci95_hi=hi, seed_sd=sd, uptime=g.uptime.mean(),
                     fills_per_ep=g.n_fills.mean(), markout_bps=g.markout_bps.mean(), map_lots=g.map_lots.mean()))
SUM = pd.DataFrame(rows).sort_values(["scenario", "pnl_mean"], ascending=[True, False])
SUM.to_csv(GREP / "summary_test.csv", index=False)

# ---- 4. matched-uptime comparison (comparator chosen on VAL S1) ----
val = EP[(EP.split == "val") & (EP.scenario == GSCEN)].groupby("policy")[["pnl", "uptime"]].mean()
cval = val[val.index.isin(set(C.policy))]
gnames = sorted(G.policy.unique()) if len(G) else []
match, cmp = [], []
for gname in gnames:
    u = float(val.loc[gname, "uptime"])
    cand = cval[cval.uptime >= u - 0.02]
    comp = cand.pnl.idxmax()
    match.append(dict(variant=gname, val_uptime=u, val_pnl=float(val.loc[gname, "pnl"]), comparator=comp,
                      comp_val_uptime=float(cand.loc[comp, "uptime"]), comp_val_pnl=float(cand.loc[comp, "pnl"])))
    for sc in SCEN:
        for other in (comp, "DoNothing", "AS_g0.0001"):
            r = paired("test", sc, gname, other)
            if r:
                cmp.append(dict(r, kind="matched-uptime" if other == comp else "reference"))
MATCH = pd.DataFrame(match)
MATCH.to_csv(GREP / "matched_comparators.csv", index=False)
ABL = [("GRMM_l0.3", "noAux_l0.3"), ("GRMM_l0.3", "noGate_l0.3"), ("GRMM_l0.3", "noResid_l0.3"),
       ("GRMM_l0", "R7_residual"), ("noGate_l0.3", "R7_residual")]
for a, b in ABL:
    for sc in SCEN:
        r = paired("test", sc, a, b)
        if r:
            cmp.append(dict(r, kind="ablation"))
CMP = pd.DataFrame(cmp)
CMP.to_csv(GREP / "paired_comparisons.csv", index=False)

# ---- 5. figures ----
fam_style = {"DoNothing": ("k", "*"), "AS": ("#4C72B0", "o"), "GLFT": ("#55A868", "s"), "Sym": ("#8C8C8C", "^"),
             "ASskew": ("#DD8452", "D"), "AS+onesided gate": ("#C44E52", "v"), "AS+calm gate": ("#8172B3", "P"),
             "AS+random gate": ("#937860", "x")}
fig, axs = plt.subplots(2, 2, figsize=(13, 10))
for ax, sc in zip(axs.ravel(), SCEN):
    s = SUM[SUM.scenario == sc]
    cs = s[s.family != "agent"]
    for fam, (col, mk) in fam_style.items():
        f = cs[cs.family == fam]
        if len(f):
            ax.scatter(f.uptime, f.pnl_mean, c=col, marker=mk, s=28, alpha=0.75, label=fam)
    env = cs.sort_values("uptime", ascending=False)                     # classical envelope: best PnL at >= uptime
    env = env.assign(best=env.pnl_mean.cummax()).sort_values("uptime")
    ax.step(env.uptime, env.best, where="post", color="grey", lw=1, ls="--", label="classical envelope")
    ag = s[s.family == "agent"]
    for _, r in ag.iterrows():
        col = "#C44E52" if r.policy.startswith("GRMM") else ("#2CA02C" if r.policy.startswith("R7") else "#1F77B4")
        ax.errorbar(r.uptime, r.pnl_mean, yerr=[[r.pnl_mean - r.ci95_lo], [r.ci95_hi - r.pnl_mean]], fmt="o",
                    color=col, ms=7, capsize=3, zorder=5)
        ax.annotate(r.policy, (r.uptime, r.pnl_mean), fontsize=7, xytext=(4, 4), textcoords="offset points")
    ax.axhline(0, color="k", lw=0.7)
    ax.set_yscale("symlog", linthresh=0.5)
    ax.set_xlabel(f"uptime (share of time a quote is live within {GC['uptime_bp']:g} bp of mid, per side)")
    ax.set_ylabel("mean PnL per 10-min episode (USD, symlog)")
    ax.set_title(SHORT[sc] + " — test")
axs[0, 0].legend(fontsize=7, loc="lower left")
fig.tight_layout()
fig.savefig(GREP / "fig_g1_frontier.png", dpi=150)
plt.close(fig)

# gate behaviour of the headline variant (seed 0): P(gate open) vs forecast and volatility, test S1
gate_run = next((GDIR / f"{nm}_s0" for nm in ("GRMM_l0.3", "GRMM_l0.1", "GRMM_l1", "GRMM_l0")
                 if (GDIR / f"{nm}_s0" / "model.pt").exists()), None)
if gate_run is not None:
    net, mu_, var_, v = load_grmm(gate_run)
    LOG = []
    eval_policy_u(grmm_qf(net, mu_, var_, v, log=LOG, log_every=10), CFG["test"], GSCEN, gate_run.name)
    GL = pd.concat(LOG, ignore_index=True)
    GL.to_csv(GREP / "gate_log_test_S1.csv.gz", index=False)
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax, col, lab in ((axs[0], "alpha", "forecast alpha_hat (ticks, decile bins)"),
                         (axs[1], "rv_20", "short-term volatility rv_20 (z-score, decile bins)"),
                         (axs[2], "inv", "inventory (lots)")):
        key = GL[col].round().clip(-MAXL, MAXL) if col == "inv" else pd.qcut(GL[col], 10, duplicates="drop")
        b = GL.groupby(key, observed=True)[["p_bid", "p_ask"]].mean()
        x = np.arange(len(b))
        ax.plot(x, b.p_bid, marker="o", label="P(quote bid)")
        ax.plot(x, b.p_ask, marker="s", label="P(quote ask)")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{i.mid:.1f}" if hasattr(i, "mid") else f"{i:g}" for i in b.index], rotation=45, fontsize=7)
        ax.set_ylim(-0.02, 1.02); ax.set_xlabel(lab); ax.set_ylabel("gate-open probability")
    axs[0].legend()
    fig.suptitle(f"When does the gate close? {gate_run.name}, test days, S1")
    fig.tight_layout()
    fig.savefig(GREP / "fig_g2_gate_behaviour.png", dpi=150)
    plt.close(fig)
    # edge-head sanity: predicted fill probability vs alpha (should rise on the side the price moves towards)
    GL.groupby(pd.qcut(GL.alpha, 10, duplicates="drop"), observed=True)[
        ["pfill_bid", "pfill_ask", "mk_bid", "mk_ask", "p_bid", "p_ask"]].mean().to_csv(GREP / "edge_heads_by_alpha.csv")

# validation curves
if runs:
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.5))
    for rd in runs:
        c = pd.read_csv(rd / "val_curve.csv")
        axs[0].plot(c.steps / 1e6, c.val_score, marker="o", ms=3, label=rd.name)
        axs[1].plot(c.steps / 1e6, c.val_uptime, marker="o", ms=3)
    axs[0].axhline(0, color="k", lw=0.7)
    axs[0].set_ylabel("val score (USD/ep, PnL - uptime penalty)"); axs[1].set_ylabel("val uptime")
    for ax in axs:
        ax.set_xlabel("PPO timesteps (millions)")
    axs[0].legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(GREP / "fig_g3_val_curves.png", dpi=150)
    plt.close(fig)

# ---- 6. print the headline ----
pd.set_option("display.width", 200)
s1 = SUM[SUM.scenario == GSCEN]
print("\n=== S1 test: agents and key classical rules ===")
keep = s1[(s1.family == "agent") | s1.policy.isin(["DoNothing", "AS_g0.0001", "AS_g0.1", "ASskew_g0.0001_b4"])
          | s1.policy.isin(MATCH.comparator if len(MATCH) else [])]
print(keep[["policy", "pnl_mean", "ci95_lo", "ci95_hi", "seed_sd", "uptime", "fills_per_ep", "markout_bps"]]
      .round(3).to_string(index=False))
if len(MATCH):
    print("\n=== matched-uptime comparators (chosen on val S1) ===")
    print(MATCH.round(3).to_string(index=False))
if len(CMP):
    print("\n=== paired test differences, S1 (a - b, USD/episode) ===")
    print(CMP[CMP.scenario == GSCEN][["kind", "a", "b", "mean_diff", "ci95_lo", "ci95_hi", "a_better_share"]]
          .round(3).to_string(index=False))

import zipfile
with zipfile.ZipFile(BASE / "mtp3_grmm.zip", "w", zipfile.ZIP_DEFLATED) as zf:   # report + trained runs (small)
    for p in list(GREP.rglob("*")) + list(GDIR.rglob("*")):
        if p.is_file():
            zf.write(p, p.relative_to(BASE))
print(f"\nreport -> {GREP}  (report + runs zipped to {BASE / 'mtp3_grmm.zip'})  [{time.time()-t_start:.0f}s]")
if PLATFORM == "colab":
    try:
        from google.colab import files
        files.download(str(BASE / "mtp3_grmm.zip"))
    except Exception as e:  # popup blocked etc.
        print("download manually from the Files panel:", e)

# 