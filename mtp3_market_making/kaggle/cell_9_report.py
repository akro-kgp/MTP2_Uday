# =====================================================================================
# CELL 9 — Compile results: tables, paired bootstrap confidence intervals, figures
# Reads <BASE>/rl/benchmarks/* and every <BASE>/rl/<config>_s<seed>/test_episodes.csv; writes <BASE>/report/
# Optional global COLAB_SIM_DIR: folder with the Colab cell-6 episodes.csv (cross-check of the local pipeline).
# =====================================================================================
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REP = BASE / "report"
REP.mkdir(parents=True, exist_ok=True)
SCEN = list(SIMCFG["scenarios"])
SHORT = {"S0_paper_optimistic_nofee": "S0 optimistic, no fee", "S1_queue_nofee": "S1 queue, no fee",
         "S2_queue_rebate": "S2 queue, rebate", "S3_queue_retail": "S3 queue, retail fee"}

bench = pd.read_csv(RLDIR / "benchmarks" / "episodes.csv")
sel = pd.read_csv(RLDIR / "benchmarks" / "selection.csv")
bt = bench[bench.split == "test"].copy()

# ---- 0. cross-check against the Colab cell-6 run (identical episodes & code -> identical numbers expected) ----
cc = globals().get("COLAB_SIM_DIR")
if cc and (Path(cc) / "episodes.csv").exists():
    col = pd.read_csv(Path(cc) / "episodes.csv")
    col = col[col.split == "test"].groupby(["scenario", "policy"]).pnl.mean()
    loc = bt.groupby(["scenario", "policy"]).pnl.mean()
    common = col.index.intersection(loc.index)
    diff = (col[common] - loc[common]).abs()
    pd.DataFrame(dict(colab=col[common], local=loc[common], abs_diff=diff)).to_csv(REP / "crosscheck_colab_vs_local.csv")
    print(f"cross-check vs Colab: {len(common)} (scenario, policy) pairs, max |diff| of mean PnL = ${diff.max():.6f}")

# ---- 1. assemble one table of per-episode results: benchmarks (val-tuned picks) + RL agents (seed-averaged) ----
rows = []
for scen in SCEN:
    for p in ("DoNothing", "Fixed_1", "Sym_100"):
        rows.append(bt[(bt.scenario == scen) & (bt.policy == p)].assign(label=p, seed=-1))
    for r in sel[sel.scenario == scen].itertuples():
        rows.append(bt[(bt.scenario == scen) & (bt.policy == r.chosen)].assign(label=f"{r.family}* ({r.chosen})", seed=-1))
rl_files = sorted(RLDIR.glob("R*_s*/test_episodes.csv"))
rl = pd.concat([pd.read_csv(f) for f in rl_files], ignore_index=True) if rl_files else pd.DataFrame()
if len(rl):
    rows.append(rl.assign(label=rl.policy))
ALL = pd.concat(rows, ignore_index=True)
ALL.to_csv(REP / "all_test_episodes.csv", index=False)
KEY = ["scenario", "label", "date", "start"]
EP = ALL.groupby(KEY, as_index=False).agg(pnl=("pnl", "mean"), n_fills=("n_fills", "mean"), volume=("volume", "mean"),
                                         fees=("fees", "mean"), map_lots=("map_lots", "mean"),
                                         markout_bps=("markout_bps", "mean"), capture=("capture", "mean"),
                                         max_dd=("max_dd", "mean"))
seed_means = ALL.groupby(["scenario", "label", "seed"]).pnl.mean().groupby(["scenario", "label"])


def boot_ci(x, n=2000, rng=np.random.default_rng(0)):
    x = np.asarray(x)
    m = rng.integers(0, len(x), (n, len(x)))
    b = x[m].mean(1)
    return float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))


tab = []
for (scen, lab), g in EP.groupby(["scenario", "label"]):
    lo, hi = boot_ci(g.pnl.values)
    sm = seed_means.get_group((scen, lab)) if (scen, lab) in seed_means.groups else pd.Series([np.nan])
    tab.append(dict(scenario=scen, policy=lab, n_ep=len(g), n_seeds=int((sm.index.get_level_values("seed") >= 0).sum()),
                    pnl_mean=g.pnl.mean(), ci95_lo=lo, ci95_hi=hi, seed_sd=float(sm.std()) if len(sm) > 1 else np.nan,
                    sharpe_ep=g.pnl.mean() / g.pnl.std() if g.pnl.std() > 0 else np.nan, win_rate=(g.pnl > 0).mean(),
                    fills_per_ep=g.n_fills.mean(), map_lots=g.map_lots.mean(), markout_bps=g.markout_bps.mean(),
                    capture_per_ep=g.capture.mean(), holding_per_ep=(g.pnl - g.capture + g.fees).mean(),
                    fees_per_ep=g.fees.mean(),
                    profit_bps_of_volume=g.pnl.sum() / g.volume.sum() * 1e4 if g.volume.sum() > 0 else np.nan,
                    max_dd=g.max_dd.mean()))
TAB = pd.DataFrame(tab).sort_values(["scenario", "pnl_mean"], ascending=[True, False])
TAB.to_csv(REP / "main_table_test.csv", index=False)


# ---- 2. paired comparisons on identical episodes (bootstrap CI of the mean difference) ----
def paired(scen, a, b):
    x = EP[(EP.scenario == scen) & (EP.label == a)].set_index(["date", "start"]).pnl
    y = EP[(EP.scenario == scen) & (EP.label == b)].set_index(["date", "start"]).pnl
    j = x.index.intersection(y.index)
    d = (x[j] - y[j]).values
    lo, hi = boot_ci(d)
    return dict(scenario=scen, a=a, b=b, n=len(d), mean_diff=float(d.mean()), ci95_lo=lo, ci95_hi=hi,
                a_better_share=float((d > 0).mean()))


cmp = []
rl_labels = sorted(rl.policy.unique()) if len(rl) else []
for scen in SCEN:
    as_star = [l for l in EP[EP.scenario == scen].label.unique() if l.startswith("AS*")]
    for lab in rl_labels:
        cmp.append(paired(scen, lab, "DoNothing"))
        if as_star:
            cmp.append(paired(scen, lab, as_star[0]))
    pairs = [("R6_hand_mm", "R7_residual"), ("R6_hand_mm", "R8_paper_reward"), ("R3_hand", "R5_mm"),
             ("R4_dir", "R5_mm"), ("R2_agent", "R3_hand"), ("R0_paper_S0", "R1_paper_S1")]
    for a, b in pairs:
        if a in rl_labels and b in rl_labels:
            cmp.append(paired(scen, a, b))
CMP = pd.DataFrame(cmp)
CMP.to_csv(REP / "paired_comparisons.csv", index=False)

# ---- 3. figures ----
plt.rcParams.update({"figure.dpi": 140, "font.size": 9})
s1 = TAB[TAB.scenario == "S1_queue_nofee"].sort_values("pnl_mean")
fig, ax = plt.subplots(figsize=(7.5, 0.32 * len(s1) + 1.2))
ax.barh(s1.policy, s1.pnl_mean, xerr=[s1.pnl_mean - s1.ci95_lo, s1.ci95_hi - s1.pnl_mean], color="#4C72B0", capsize=2)
ax.axvline(0, color="k", lw=0.8)
ax.set_xlabel("mean PnL per 10-min episode (USD), 95% bootstrap CI — test, S1 queue fills, no fees")
fig.tight_layout(); fig.savefig(REP / "fig1_pnl_by_policy_S1.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(7.5, 0.32 * len(s1) + 1.2))
ax.barh(s1.policy, s1.capture_per_ep, color="#55A868", label="spread capture")
ax.barh(s1.policy, s1.holding_per_ep, color="#C44E52", label="inventory (holding) P&L")
ax.scatter(s1.pnl_mean, s1.policy, color="k", zorder=3, s=12, label="net PnL")
ax.axvline(0, color="k", lw=0.8); ax.legend(loc="lower left"); ax.set_xlabel("USD per episode (test, S1)")
fig.tight_layout(); fig.savefig(REP / "fig2_pnl_decomposition_S1.png"); plt.close(fig)

curves = []
for f in sorted(RLDIR.glob("R*_s*/val_curve.csv")):
    c = pd.read_csv(f); c["run"] = f.parent.name; curves.append(c)
if curves:
    C = pd.concat(curves); C["config"] = C.run.str.rsplit("_s", n=1).str[0]
    fig, ax = plt.subplots(figsize=(7, 4))
    for cfgname, g in C.groupby("config"):
        m = g.groupby("steps").val_pnl_mean.mean()
        ax.plot(m.index / 1e6, m.values, marker="o", ms=3, label=cfgname)
    ax.axhline(0, color="k", lw=0.8); ax.set_xlabel("PPO timesteps (millions)"); ax.set_ylabel("val PnL / episode (USD)")
    ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(REP / "fig3_val_learning_curves.png"); plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
bsum = bt.groupby(["policy", "scenario"]).agg(pnl_mean=("pnl", "mean"), fills_per_ep=("n_fills", "mean")).reset_index()
show = [("ASskew_g0.0001_b4", bsum.rename(columns={"policy": "lab"})), ("R4_dir", None), ("R5_mm", None),
        ("R7_residual", None), ("R1_paper_S1", None)]
for lab, src in show:
    if src is not None:
        g = src[src.lab == lab].set_index("scenario").reindex(SCEN)
    elif lab in TAB.policy.values:
        g = TAB[TAB.policy == lab].set_index("scenario").reindex(SCEN)
    else:
        continue
    axs[0].plot(range(4), g.pnl_mean, marker="o", label=lab)
    axs[1].plot(range(4), g.fills_per_ep, marker="o", label=lab)
for a_, yl in zip(axs, ("PnL / episode (USD)", "fills / episode (log)")):
    a_.set_xticks(range(4)); a_.set_xticklabels(["S0", "S1", "S2", "S3"]); a_.set_ylabel(yl)
axs[0].axhline(0, color="k", lw=0.6); axs[1].set_yscale("log"); axs[0].legend(fontsize=7)
fig.suptitle("Same policies, four simulators: S0 optimistic/no fee -> S1 queue -> S2 rebate -> S3 retail fee", fontsize=9)
fig.tight_layout(); fig.savefig(REP / "fig4_fill_model_and_fees.png"); plt.close(fig)

# fig 6: every policy (39 benchmark grid points + 9 RL configs) scored under optimistic (S0) vs queue (S1) fills
g6 = bt.groupby(["policy", "scenario"]).pnl.mean().unstack()
r6 = TAB[TAB.policy.str.startswith("R")].pivot(index="policy", columns="scenario", values="pnl_mean")
fig, ax = plt.subplots(figsize=(5.2, 4.4))
ax.scatter(g6[SCEN[0]], g6[SCEN[1]], s=14, color="#8C8C8C", label="benchmark grid (AS/GLFT/ASskew/fixed/sym)")
ax.scatter(r6[SCEN[0]], r6[SCEN[1]], s=22, color="#C44E52", label="PPO agents (3-seed mean)")
for p_, r_ in r6.iterrows():
    ax.annotate(p_.split("_")[0], (r_[SCEN[0]], r_[SCEN[1]]), fontsize=6, xytext=(2, 2), textcoords="offset points")
ax.set_xscale("symlog", linthresh=1); ax.set_yscale("symlog", linthresh=1)
ax.axhline(0, color="k", lw=0.6); ax.axvline(0, color="k", lw=0.6)
ax.set_xlabel("PnL / episode, S0 optimistic fills (USD)"); ax.set_ylabel("PnL / episode, S1 queue fills (USD)")
ax.legend(fontsize=6, loc="lower right"); fig.tight_layout(); fig.savefig(REP / "fig6_optimistic_vs_queue_scatter.png")
plt.close(fig)
n_pos = {s: int((g6[s] > 0).sum() + (r6[s] > 0).sum()) for s in SCEN}
print(f"policies with positive mean test PnL (of {len(g6) + len(r6)}):", n_pos)

# residual agent vs its own Avellaneda–Stoikov base (gamma_base)
gb = f"AS_g{RLC['gamma_base']:g}"
if "R7_residual" in rl_labels and gb in bt.policy.values:
    res = []
    for scen in SCEN:
        x = EP[(EP.scenario == scen) & (EP.label == "R7_residual")].set_index(["date", "start"]).pnl
        y = bt[(bt.scenario == scen) & (bt.policy == gb)].set_index(["date", "start"]).pnl
        j = x.index.intersection(y.index); dd = (x[j] - y[j]).values; lo, hi = boot_ci(dd)
        res.append(dict(scenario=scen, a="R7_residual", b=gb, n=len(dd), mean_diff=dd.mean(), ci95_lo=lo, ci95_hi=hi,
                        a_better_share=(dd > 0).mean()))
    pd.DataFrame(res).to_csv(REP / "residual_vs_base.csv", index=False)
    print(pd.DataFrame(res).round(3).to_string(index=False))

d = np.array(CAL["deltas"]); lam = (np.array(CAL["lam_bid"]) + np.array(CAL["lam_ask"])) / 2
fig, ax = plt.subplots(figsize=(5, 3.3))
ax.semilogy(d, lam, ".", ms=3, label="empirical (train days)")
ax.semilogy(d, CAL["A"] * np.exp(-CAL["kappa"] * d), "-", label=f"A e^(-k d): A={CAL['A']:.3f}, k={CAL['kappa']:.4f}")
ax.set_xlabel("distance from mid (ticks)"); ax.set_ylabel("hit probability per 250 ms"); ax.legend(fontsize=7)
fig.tight_layout(); fig.savefig(REP / "fig5_fill_intensity_calibration.png"); plt.close(fig)

pdy = EP[EP.scenario == "S1_queue_nofee"].groupby(["label", "date"]).pnl.mean().unstack()
pdy.to_csv(REP / "pnl_by_day_S1.csv")

pd.set_option("display.width", 250)
cols = ["scenario", "policy", "n_seeds", "pnl_mean", "ci95_lo", "ci95_hi", "seed_sd", "win_rate", "fills_per_ep",
        "map_lots", "markout_bps", "capture_per_ep", "holding_per_ep", "fees_per_ep"]
print(TAB[cols].round(3).to_string(index=False))
print(CMP.round(3).to_string(index=False))
print("report written to", REP)
