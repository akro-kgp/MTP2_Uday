# =====================================================================================
# CELL 6 — Market-making simulator (contribution A) + calibrated baselines
#   * one bid + one ask of size q, post-only, on the tick grid; decisions every 250 ms; quotes live for the next step
#   * fill modes:  0 = "optimistic" (paper: filled as soon as an opposite trade prints at/through our price)
#                  1 = "queue"      (ours: join the back of the visible queue; same-price trades consume the queue
#                                    ahead first; queue ahead shrinks with cancellations; trade-through fills)
#   * fees: maker fee on every fill, taker fee on the forced liquidation at episode end
#   * baselines: Fixed level 1/2/3, Random level (Guo et al.), symmetric offset, Avellaneda–Stoikov (AS), Guéant–
#     Lehalle–Fernandez-Tapia closed form (GLFT). sigma, A, kappa calibrated on TRAIN days; gamma tuned on VAL days.
# Needs cells 1–2 to have run in this runtime (uses <BASE>/processed/<date>_full.npz). CPU only, ~5–15 min.
# Outputs: <BASE>/sim/{calibration.json, episodes.csv, gamma_selection.csv, summary_test.csv} + mtp3_sim.zip
# =====================================================================================
try:
    from numba import njit
except ImportError:  # pragma: no cover
    os.system("pip install -q numba")
    from numba import njit

SIMCFG = dict(
    q=0.01,              # order size per quote (BTC)
    max_lots=10,         # inventory cap = 10 * q  (paper: omega = 10)
    ep_len=2400,         # episode length in steps = 10 min
    markout_h=40,        # adverse-selection markout horizon (steps) = 10 s
    gammas=[1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1],
    sym_offsets=[1, 5, 20, 50, 100],
    scenarios={
        "S0_paper_optimistic_nofee": dict(mode=0, maker_bp=0.0, taker_bp=0.0),
        "S1_queue_nofee": dict(mode=1, maker_bp=0.0, taker_bp=0.0),
        "S2_queue_rebate": dict(mode=1, maker_bp=-0.5, taker_bp=4.0),
        "S3_queue_retail": dict(mode=1, maker_bp=2.0, taker_bp=5.0),
    },
)
SIMCFG.update(globals().get("SIM_OVERRIDES", {}))  # (used only by the offline unit test)
SIMDIR = BASE / "sim"
SIMDIR.mkdir(parents=True, exist_ok=True)
TICK = CFG["tick"]
ABS = 32767

# state vector indices (float64 array) — shared with the RL environment later
INV, CASH, FEES, BP, BREM, BAH, AP, AREM, AAH, NFILL, VOL, MK_SUM, MK_N, ABSPOS, CAPT = range(15)
N_STATE = 15


@njit
def _vis(off_row, sz_row, dist):
    maxoff = -1
    for k in range(off_row.shape[0]):
        o = off_row[k]
        if o == 32767:
            break
        if o == dist:
            return sz_row[k]
        if o > maxoff:
            maxoff = o
    if dist <= maxoff:
        return 0.0
    return -1.0


@njit
def _join_ahead(side, price, t, bid1, ask1, bid_off, ask_off, bid_sz, ask_sz):
    """Visible volume ahead of a new order (it joins the back of the queue)."""
    if side == 0:
        if price > bid1[t]:
            return 0.0
        v = _vis(bid_off[t], bid_sz[t], bid1[t] - price)
    else:
        if price < ask1[t]:
            return 0.0
        v = _vis(ask_off[t], ask_sz[t], price - ask1[t])
    return v if v > 0.0 else 0.0


@njit
def _update_ahead(side, price, ahead, s, bid1, ask1, bid_off, ask_off, bid_sz, ask_sz):
    """After the trades of step s: queue ahead can only shrink to the visible size (cancellations)."""
    if side == 0:
        if price > bid1[s]:
            return 0.0
        v = _vis(bid_off[s], bid_sz[s], bid1[s] - price)
    else:
        if price < ask1[s]:
            return 0.0
        v = _vis(ask_off[s], ask_sz[s], price - ask1[s])
    if v >= 0.0 and v < ahead:
        return v
    return ahead


@njit
def _fill_side(side, price, rem, ahead, s, tr_ptr, tr_px, tr_qty, tr_side, bid1_s, ask1_s, mode):
    """Quantity of our resting order filled by the trades of step s (trades in (grid[s-1], grid[s]])."""
    filled = 0.0
    for m in range(tr_ptr[s], tr_ptr[s + 1]):
        if side == 0:
            if tr_side[m] != -1:
                continue
            if mode == 0:
                if tr_px[m] <= price:
                    filled = rem
                    break
                continue
            if tr_px[m] < price:
                filled = rem
                break
            if tr_px[m] == price:
                x = tr_qty[m]
                if ahead > 0.0:
                    u = min(ahead, x)
                    ahead -= u
                    x -= u
                if x > 0.0:
                    filled += min(x, rem - filled)
                    if filled >= rem - 1e-12:
                        filled = rem
                        break
        else:
            if tr_side[m] != 1:
                continue
            if mode == 0:
                if tr_px[m] >= price:
                    filled = rem
                    break
                continue
            if tr_px[m] > price:
                filled = rem
                break
            if tr_px[m] == price:
                x = tr_qty[m]
                if ahead > 0.0:
                    u = min(ahead, x)
                    ahead -= u
                    x -= u
                if x > 0.0:
                    filled += min(x, rem - filled)
                    if filled >= rem - 1e-12:
                        filled = rem
                        break
    if filled < rem:  # the opposite best quote moved onto our price -> an incoming order would have hit us
        if side == 0 and ask1_s <= price:
            filled = rem
        if side == 1 and bid1_s >= price:
            filled = rem
    return filled, ahead


@njit
def sim_step(st, t, pb, pa, mode, maker_fee, q, max_lots, mk_h, mid_tk, bid1, ask1, bid_off, ask_off, bid_sz,
             ask_sz, tr_ptr, tr_px, tr_qty, tr_side, tick):
    """Place/keep quotes decided at snapshot t, then process the trades of step t+1. Updates `st` in place.
    pb/pa: integer prices in ticks, or -1 for no quote. Returns (bid_filled_qty, ask_filled_qty)."""
    N = mid_tk.shape[0]
    inv = st[INV]
    cap = max_lots * q
    if pb >= 0:
        if pb > ask1[t] - 1:
            pb = ask1[t] - 1                       # post-only
        if inv >= cap - 1e-12:
            pb = -1
    if pa >= 0:
        if pa < bid1[t] + 1:
            pa = bid1[t] + 1
        if inv <= -cap + 1e-12:
            pa = -1
    # ---- order management (keep queue position only if the price is unchanged) ----
    if pb < 0:
        st[BP] = -1.0
        st[BREM] = 0.0
    elif not (pb == st[BP] and st[BREM] > 1e-12):
        st[BP] = pb
        st[BREM] = min(q, cap - inv)
        st[BAH] = _join_ahead(0, pb, t, bid1, ask1, bid_off, ask_off, bid_sz, ask_sz) if mode == 1 else 0.0
    if pa < 0:
        st[AP] = -1.0
        st[AREM] = 0.0
    elif not (pa == st[AP] and st[AREM] > 1e-12):
        st[AP] = pa
        st[AREM] = min(q, cap + inv)
        st[AAH] = _join_ahead(1, pa, t, bid1, ask1, bid_off, ask_off, bid_sz, ask_sz) if mode == 1 else 0.0
    # ---- fills during step s = t + 1 ----
    s = t + 1
    sm = s + mk_h if s + mk_h < N else N - 1
    fb = 0.0
    fa = 0.0
    if st[BP] >= 0 and st[BREM] > 1e-12:
        p = np.int64(st[BP])
        fb, ah = _fill_side(0, p, st[BREM], st[BAH], s, tr_ptr, tr_px, tr_qty, tr_side, bid1[s], ask1[s], mode)
        st[BAH] = ah
        if fb > 0.0:
            px = p * tick
            notional = fb * px
            fee = notional * maker_fee
            st[INV] += fb
            st[CASH] -= notional + fee
            st[FEES] += fee
            st[VOL] += notional
            st[NFILL] += 1.0
            st[CAPT] += fb * (mid_tk[t] * tick - px)
            st[MK_SUM] += (mid_tk[sm] * tick - px) / px * 1e4
            st[MK_N] += 1.0
            st[BREM] -= fb
            if st[BREM] <= 1e-12:
                st[BP] = -1.0
                st[BREM] = 0.0
        if mode == 1 and st[BREM] > 1e-12:
            st[BAH] = _update_ahead(0, p, st[BAH], s, bid1, ask1, bid_off, ask_off, bid_sz, ask_sz)
    if st[AP] >= 0 and st[AREM] > 1e-12:
        p = np.int64(st[AP])
        fa, ah = _fill_side(1, p, st[AREM], st[AAH], s, tr_ptr, tr_px, tr_qty, tr_side, bid1[s], ask1[s], mode)
        st[AAH] = ah
        if fa > 0.0:
            px = p * tick
            notional = fa * px
            fee = notional * maker_fee
            st[INV] -= fa
            st[CASH] += notional - fee
            st[FEES] += fee
            st[VOL] += notional
            st[NFILL] += 1.0
            st[CAPT] += fa * (px - mid_tk[t] * tick)
            st[MK_SUM] += (px - mid_tk[sm] * tick) / px * 1e4
            st[MK_N] += 1.0
            st[AREM] -= fa
            if st[AREM] <= 1e-12:
                st[AP] = -1.0
                st[AREM] = 0.0
        if mode == 1 and st[AREM] > 1e-12:
            st[AAH] = _update_ahead(1, p, st[AAH], s, bid1, ask1, bid_off, ask_off, bid_sz, ask_sz)
    st[ABSPOS] += abs(st[INV]) / q
    return fb, fa


@njit
def policy_quotes(policy, p0, p1, p2, p3, t, k_rem, inv_lots, mid_tk, bid1, ask1, bid_off, ask_off):
    m = mid_tk[t]
    if policy == 0:      # Fixed level (p0 = level index 0,1,2 -> paper's Fixed_1,2,3)
        lv = int(p0)
        ob, oa = bid_off[t, lv], ask_off[t, lv]
        pb = bid1[t] - (lv if ob == 32767 else ob)
        pa = ask1[t] + (lv if oa == 32767 else oa)
    elif policy == 1:    # Random level among the first five (paper's Random)
        lb, la = np.random.randint(0, 5), np.random.randint(0, 5)
        ob, oa = bid_off[t, lb], ask_off[t, la]
        pb = bid1[t] - (lb if ob == 32767 else ob)
        pa = ask1[t] + (la if oa == 32767 else oa)
    elif policy == 2:    # Avellaneda–Stoikov (2008): p0 gamma, p1 sigma^2 (ticks^2/step), p2 kappa (1/tick)
        g, s2, k = p0, p1, p2
        r = m - inv_lots * g * s2 * k_rem
        h = 0.5 * (g * s2 * k_rem + (2.0 / g) * np.log(1.0 + g / k))
        pb = np.int64(np.floor(r - h))
        pa = np.int64(np.ceil(r + h))
    elif policy == 3:    # GLFT closed-form approximation (Guéant, Lehalle & Fernandez-Tapia 2013): + p3 = A
        g, s2, k, A = p0, p1, p2, p3
        c1 = np.log(1.0 + g / k) / g
        c2 = np.sqrt(s2 * g / (2.0 * k * A) * (1.0 + g / k) ** (1.0 + k / g))
        db = c1 + (2.0 * inv_lots + 1.0) / 2.0 * c2
        da = c1 - (2.0 * inv_lots - 1.0) / 2.0 * c2
        pb = np.int64(np.floor(m - db))
        pa = np.int64(np.ceil(m + da))
    else:                # symmetric offset p0 ticks around the mid (naive benchmark of AS 2008)
        pb = np.int64(np.floor(m - p0))
        pa = np.int64(np.ceil(m + p0))
    return pb, pa


@njit
def run_episode(start, L, policy, p0, p1, p2, p3, mode, maker_fee, taker_fee, q, max_lots, mk_h, seed,
                mid_tk, bid1, ask1, bid_off, ask_off, bid_sz, ask_sz, tr_ptr, tr_px, tr_qty, tr_side, tick):
    np.random.seed(seed)
    st = np.zeros(N_STATE)
    st[BP] = -1.0
    st[AP] = -1.0
    peak, max_dd = 0.0, 0.0
    for i in range(L):
        t = start + i
        pb, pa = policy_quotes(policy, p0, p1, p2, p3, t, L - i, st[INV] / q, mid_tk, bid1, ask1, bid_off, ask_off)
        sim_step(st, t, pb, pa, mode, maker_fee, q, max_lots, mk_h, mid_tk, bid1, ask1, bid_off, ask_off, bid_sz,
                 ask_sz, tr_ptr, tr_px, tr_qty, tr_side, tick)
        mtm = st[CASH] + st[INV] * mid_tk[t + 1] * tick
        if mtm > peak:
            peak = mtm
        if peak - mtm > max_dd:
            max_dd = peak - mtm
    # forced liquidation with a market order at the touch (taker fee)
    e = start + L
    term_inv = st[INV]
    liq_fee = 0.0
    if term_inv > 0:
        px = bid1[e] * tick
        liq_fee = term_inv * px * taker_fee
        st[CASH] += term_inv * px - liq_fee
    elif term_inv < 0:
        px = ask1[e] * tick
        liq_fee = -term_inv * px * taker_fee
        st[CASH] -= -term_inv * px + liq_fee
    st[FEES] += liq_fee
    mk = st[MK_SUM] / st[MK_N] if st[MK_N] > 0 else np.nan
    return (st[CASH], st[NFILL], st[VOL], st[FEES], st[ABSPOS] / L, term_inv / q, mk, st[CAPT], max_dd)


# ----------------------------- data + calibration -----------------------------
def load_full(d):
    z = np.load(FULL / f"{d}_full.npz")
    out = {k: z[k] for k in ("bid1", "ask1", "bid_off", "ask_off", "bid_sz", "ask_sz", "stale", "tr_ptr", "tr_px",
                             "tr_qty", "tr_side")}
    out["bid1"], out["ask1"] = out["bid1"].astype(np.int64), out["ask1"].astype(np.int64)
    out["mid_tk"] = (out["bid1"] + out["ask1"]) / 2.0
    out["tr_ptr"], out["tr_px"] = out["tr_ptr"].astype(np.int64), out["tr_px"].astype(np.int64)
    out["tr_qty"], out["tr_side"] = out["tr_qty"].astype(np.float64), out["tr_side"].astype(np.int8)
    return out


def episode_starts(stale, L, h):
    N = len(stale)
    cst = np.r_[0, np.cumsum(stale.astype(np.int64))]
    st = np.arange(0, N - L - h - 1, L)
    return st[(cst[st + L + h + 1] - cst[st]) == 0]


def calibrate(dates, deltas=np.arange(1, 201)):
    """sigma^2 per step (ticks^2) and the exponential fill intensity lambda(delta) = A exp(-kappa delta) per step,
    with delta measured in ticks from the mid at the start of the step (trade at or through mid -/+ delta)."""
    dms, nb = [], np.zeros(len(deltas)); na = np.zeros(len(deltas)); n_steps = 0
    for d in dates:
        z = load_full(d)
        mid, ok = z["mid_tk"], ~z["stale"]
        N = len(mid)
        okd = ok[1:] & ok[:-1]
        dms.append(np.diff(mid)[okd])
        stp = np.repeat(np.arange(N), np.diff(z["tr_ptr"]))
        minsell, maxbuy = np.full(N, np.inf), np.full(N, -np.inf)
        sel, buy = z["tr_side"] == -1, z["tr_side"] == 1
        np.minimum.at(minsell, stp[sel], z["tr_px"][sel].astype(np.float64))
        np.maximum.at(maxbuy, stp[buy], z["tr_px"][buy].astype(np.float64))
        dist_b = np.sort((mid[:-1] - minsell[1:])[okd])   # how far below the previous mid sells printed
        dist_a = np.sort((maxbuy[1:] - mid[:-1])[okd])
        nb += len(dist_b) - np.searchsorted(dist_b, deltas, side="left")
        na += len(dist_a) - np.searchsorted(dist_a, deltas, side="left")
        n_steps += okd.sum()
        del z
    lam_b, lam_a = nb / n_steps, na / n_steps
    lam = (lam_b + lam_a) / 2
    m = (lam > 1e-4) & (lam < 0.9)
    slope, icpt = np.polyfit(deltas[m], np.log(lam[m]), 1)
    pred = icpt + slope * deltas[m]
    r2 = 1 - np.sum((np.log(lam[m]) - pred) ** 2) / np.sum((np.log(lam[m]) - np.log(lam[m]).mean()) ** 2)
    dm = np.concatenate(dms)
    return dict(sigma2=float(np.var(dm)), sigma_tick_per_step=float(np.std(dm)), A=float(np.exp(icpt)),
                kappa=float(-slope), fit_r2=float(r2), lam_bid=lam_b.tolist(), lam_ask=lam_a.tolist(),
                deltas=deltas.tolist(), n_steps=int(n_steps))


t0 = time.time()
if (SIMDIR / "calibration.json").exists():          # reuse (calibration only depends on the train days)
    CAL = json.load(open(SIMDIR / "calibration.json"))
else:
    CAL = calibrate(CFG["train"])
    json.dump(CAL, open(SIMDIR / "calibration.json", "w"), indent=2)
print(f"calibration ({time.time()-t0:.0f}s): sigma={CAL['sigma_tick_per_step']:.3f} ticks/step, "
      f"A={CAL['A']:.4f}/step, kappa={CAL['kappa']:.4f}/tick, log-linear fit R2={CAL['fit_r2']:.3f}")


# ----------------------------- policy grid -----------------------------
def policy_grid():
    s2, k, A = CAL["sigma2"], CAL["kappa"], CAL["A"]
    P = [("Fixed_1", 0, 0, 0, 0, 0), ("Fixed_2", 0, 1, 0, 0, 0), ("Fixed_3", 0, 2, 0, 0, 0), ("Random", 1, 0, 0, 0, 0)]
    P += [(f"Sym_{o}", 4, float(o), 0, 0, 0) for o in SIMCFG["sym_offsets"]]
    P += [(f"AS_g{g:g}", 2, g, s2, k, 0) for g in SIMCFG["gammas"]]
    P += [(f"GLFT_g{g:g}", 3, g, s2, k, A) for g in SIMCFG["gammas"]]
    return P


def evaluate(dates, split, policies, scenarios):
    rows = []
    for d in dates:
        z = load_full(d)
        starts = episode_starts(z["stale"], SIMCFG["ep_len"], SIMCFG["markout_h"])
        for sc_name, sc in scenarios.items():
            for (name, pol, p0, p1, p2, p3) in policies:
                for j, s0 in enumerate(starts):
                    r = run_episode(int(s0), int(SIMCFG["ep_len"]), int(pol), float(p0), float(p1), float(p2),
                                    float(p3), int(sc["mode"]), sc["maker_bp"] * 1e-4,
                                    sc["taker_bp"] * 1e-4, float(SIMCFG["q"]), int(SIMCFG["max_lots"]),
                                    int(SIMCFG["markout_h"]),
                                    1000 * j + 7, z["mid_tk"], z["bid1"], z["ask1"], z["bid_off"], z["ask_off"],
                                    z["bid_sz"], z["ask_sz"], z["tr_ptr"], z["tr_px"], z["tr_qty"], z["tr_side"], TICK)
                    rows.append((split, d, int(s0), sc_name, name, *r))
        print(f"  {split} {d}: {len(starts)} episodes x {len(scenarios)} scenarios x {len(policies)} policies "
              f"({time.time()-t0:.0f}s)")
        del z
        gc.collect()
    return pd.DataFrame(rows, columns=["split", "date", "start", "scenario", "policy", "pnl", "n_fills", "volume",
                                       "fees", "map_lots", "term_inv_lots", "markout_bps", "capture", "max_dd"])


def summarise(df):
    g = df.groupby(["scenario", "policy"])
    s = g.agg(n_ep=("pnl", "size"), pnl_mean=("pnl", "mean"), pnl_sd=("pnl", "std"), pnl_total=("pnl", "sum"),
              fills_per_ep=("n_fills", "mean"), volume_per_ep=("volume", "mean"), fees_per_ep=("fees", "mean"),
              map_lots=("map_lots", "mean"), abs_term_inv=("term_inv_lots", lambda x: np.abs(x).mean()),
              markout_bps=("markout_bps", "mean"), capture_per_ep=("capture", "mean"), max_dd=("max_dd", "mean"))
    s["sharpe_ep"] = s["pnl_mean"] / s["pnl_sd"].replace(0, np.nan)
    s["pnl_se"] = s["pnl_sd"] / np.sqrt(s["n_ep"])
    s["pnl_per_map"] = s["pnl_mean"] / s["map_lots"].replace(0, np.nan)          # paper's PnLMAP (per episode)
    s["profit_bps_of_volume"] = s["pnl_total"] / g["volume"].sum().replace(0, np.nan) * 1e4  # paper's PR, in bps
    return s.reset_index()


POLICIES = policy_grid()
if globals().get("RUN_BASELINES", True):  # set RUN_BASELINES=False to only load the simulator
    t0 = time.time()
    val_df = evaluate(CFG["val"], "val", POLICIES, SIMCFG["scenarios"])
    val_sum = summarise(val_df)
    # tune gamma (AS, GLFT) and the symmetric offset on VALIDATION episode-Sharpe, separately per scenario
    sel_rows = []
    for sc in SIMCFG["scenarios"]:
        for fam in ("AS_", "GLFT_", "Sym_"):
            cand = val_sum[(val_sum.scenario == sc) & val_sum.policy.str.startswith(fam)]
            best = cand.loc[cand.sharpe_ep.fillna(-np.inf).idxmax()]
            sel_rows.append(dict(scenario=sc, family=fam.rstrip("_"), chosen=best.policy, val_sharpe_ep=best.sharpe_ep,
                                 val_pnl_mean=best.pnl_mean))
    SEL = pd.DataFrame(sel_rows)
    SEL.to_csv(SIMDIR / "gamma_selection.csv", index=False)
    print(SEL.to_string(index=False))

    test_df = evaluate(CFG["test"], "test", POLICIES, SIMCFG["scenarios"])
    pd.concat([val_df, test_df]).to_csv(SIMDIR / "episodes.csv", index=False)
    test_sum = summarise(test_df)
    chosen = {(r.scenario, r.chosen) for r in SEL.itertuples()}
    test_sum["tuned_on_val"] = [((sc, p) in chosen) for sc, p in zip(test_sum.scenario, test_sum.policy)]
    test_sum.to_csv(SIMDIR / "summary_test_all.csv", index=False)
    show = test_sum[test_sum.policy.isin(["Fixed_1", "Fixed_2", "Fixed_3", "Random"]) | test_sum.tuned_on_val]
    cols = ["scenario", "policy", "pnl_mean", "pnl_se", "sharpe_ep", "fills_per_ep", "map_lots", "pnl_per_map",
            "profit_bps_of_volume", "markout_bps", "fees_per_ep", "abs_term_inv"]
    show[cols].to_csv(SIMDIR / "summary_test.csv", index=False)
    pd.set_option("display.width", 250)
    print(show[cols].round(4).to_string(index=False))
    json.dump(SIMCFG, open(SIMDIR / "simcfg.json", "w"), indent=2, default=str)
    zip_path = shutil.make_archive(str(BASE / "mtp3_sim"), "zip", SIMDIR)
    print(f"DONE in {time.time()-t0:.0f}s -> {zip_path}")
    if PLATFORM == "colab":
        try:
            from google.colab import files
            files.download(zip_path)
        except Exception as e:  # noqa: BLE001
            print("automatic download failed:", e, "-> download mtp3_sim.zip from the Files panel")
