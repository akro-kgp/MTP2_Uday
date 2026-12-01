# =====================================================================================
# CELL 2 — Preprocessing: raw snapshots/trades -> 250 ms grid, features, pre-training targets
# Per day it writes
#   <PROC>/<date>.npz                         light arrays for encoder training
#   <BASE>/processed/<date>_full.npz book + trades + features for the RL simulator (later stage)
# Expected runtime: ~2-3 min per day (CSV parsing dominates). Needs numba (preinstalled on Kaggle).
# =====================================================================================
try:
    from numba import njit
except ImportError:  # pragma: no cover
    os.system("pip install -q numba")
    from numba import njit

ABSENT = 32767  # marker for an empty book level in the int16 offset arrays

FEAT_NAMES = [
    "spread_tk", "qimb1", "dimb5", "dimb10", "micro_off_tk",
    "ofi_4", "ofi_20", "ofi_120", "tfi_4", "tfi_20", "tfi_120",
    "ret_4", "ret_20", "ret_120", "rv_20", "rv_120", "rv_480",
    "rsi_1200", "rsi_2400", "rsi_7200", "ntr_20", "depth_b10", "depth_a10",
]
FILL_COLS = [f"fill_bid_{d}" for d in CFG["fill_d"]] + [f"fill_ask_{d}" for d in CFG["fill_d"]]


def read_book(path: Path, L: int, grid: np.ndarray):
    cols = ["timestamp"] + [f"{s}[{i}].{f}" for i in range(L) for s in ("asks", "bids") for f in ("price", "amount")]
    # memory-lean (v4): float32 columns, and only the rows that land on the 250 ms grid are materialised
    # (float32 is exact enough: prices are converted to integer ticks with rint, spacing at 1e5 is < 0.01)
    dt = {c: np.float32 for c in cols[1:]}
    dt["timestamp"] = np.int64
    try:
        df = pd.read_csv(path, usecols=cols, engine="pyarrow", dtype=dt)
    except Exception:  # noqa: BLE001
        df = pd.read_csv(path, usecols=cols, dtype=dt)
    ts = df["timestamp"].to_numpy(np.int64)
    if not np.all(ts[1:] >= ts[:-1]):
        o = np.argsort(ts, kind="stable")
        df, ts = df.iloc[o].reset_index(drop=True), ts[o]
    idx = np.searchsorted(ts, grid, side="right") - 1   # last snapshot <= grid time
    before = idx < 0
    idx = np.clip(idx, 0, len(ts) - 1)
    sub = df.iloc[idx]
    n_snap = len(ts)
    del df
    ap = sub[[f"asks[{i}].price" for i in range(L)]].to_numpy(np.float64)
    av = sub[[f"asks[{i}].amount" for i in range(L)]].to_numpy(np.float64)
    bp = sub[[f"bids[{i}].price" for i in range(L)]].to_numpy(np.float64)
    bv = sub[[f"bids[{i}].amount" for i in range(L)]].to_numpy(np.float64)
    return ts[idx], ap, av, bp, bv, n_snap, before


def read_trades(path: Path):
    cols = ["timestamp", "side", "price", "amount"]
    dt = {"timestamp": np.int64, "side": "category", "price": np.float64, "amount": np.float64}
    try:
        df = pd.read_csv(path, usecols=cols, engine="pyarrow", dtype=dt)
    except Exception:  # noqa: BLE001
        df = pd.read_csv(path, usecols=cols, dtype=dt)
    df = df.sort_values("timestamp", kind="stable")
    side = np.where((df["side"] == "buy").to_numpy(), 1, np.where((df["side"] == "sell").to_numpy(), -1, 0)).astype(np.int8)
    return df["timestamp"].to_numpy(np.int64), side, df["price"].to_numpy(np.float64), df["amount"].to_numpy(np.float64)


@njit  # no cache=True: caching fails for functions defined in notebook cells
def _vis_size(off_row, sz_row, dist):
    """Visible size at `dist` ticks behind the best quote; 0 if inside the visible range but empty; -1 if beyond it."""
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


@njit  # no cache=True: caching fails for functions defined in notebook cells
def fill_targets(bid1, ask1, bid_off, ask_off, bid_sz, ask_sz, tr_ptr, tr_px, tr_qty, tr_side, H, D, q):
    """1 if a post-only order of size q placed at step t at (best bid - d) [or best ask + d] would be fully filled
    within the next H steps. Queue model: join the back of the visible queue; trades at our price consume the queue
    ahead first; queue ahead shrinks to the visible size when orders are cancelled; a trade *through* our price fills us.
    Trades of step s happen in (grid[s-1], grid[s]]; the queue update uses snapshot s afterwards."""
    N = bid1.shape[0]
    nD = D.shape[0]
    out = np.zeros((N, 2 * nD), np.uint8)
    for t in range(N - H):
        for sd in range(2):
            for j in range(nD):
                d = D[j]
                if sd == 0:
                    p = bid1[t] - d
                    ahead = _vis_size(bid_off[t], bid_sz[t], d)
                else:
                    p = ask1[t] + d
                    ahead = _vis_size(ask_off[t], ask_sz[t], d)
                if ahead < 0.0:
                    ahead = 0.0  # beyond visible depth: assume nothing ahead (documented approximation)
                filled = False
                for s in range(t + 1, t + H + 1):
                    for m in range(tr_ptr[s], tr_ptr[s + 1]):
                        if sd == 0:
                            if tr_side[m] != -1:
                                continue
                            if tr_px[m] < p:
                                filled = True
                                break
                            if tr_px[m] == p:
                                ahead -= tr_qty[m]
                                if ahead <= -q:
                                    filled = True
                                    break
                        else:
                            if tr_side[m] != 1:
                                continue
                            if tr_px[m] > p:
                                filled = True
                                break
                            if tr_px[m] == p:
                                ahead -= tr_qty[m]
                                if ahead <= -q:
                                    filled = True
                                    break
                    if filled:
                        break
                    if sd == 0:
                        if p > bid1[s]:
                            if ahead > 0.0:
                                ahead = 0.0
                        else:
                            v = _vis_size(bid_off[s], bid_sz[s], bid1[s] - p)
                            if v >= 0.0 and v < ahead:
                                ahead = v
                    else:
                        if p < ask1[s]:
                            if ahead > 0.0:
                                ahead = 0.0
                        else:
                            v = _vis_size(ask_off[s], ask_sz[s], p - ask1[s])
                            if v >= 0.0 and v < ahead:
                                ahead = v
                out[t, sd * nD + j] = 1 if filled else 0
    return out


def roll_sum(x, w):
    return pd.Series(x).rolling(w, min_periods=1).sum().to_numpy()


def roll_mean(x, w, mp=1):
    return pd.Series(x).rolling(w, min_periods=mp).mean().to_numpy()


def process_day(date: str, save_full: bool = True) -> dict:
    t_start = time.time()
    tick, L, Le = CFG["tick"], CFG["levels_book"], CFG["levels_enc"]
    step_us = CFG["grid_ms"] * 1000
    N = 86_400_000 // CFG["grid_ms"]
    t0 = pd.Timestamp(date).value // 1000
    grid = t0 + step_us * (np.arange(N, dtype=np.int64) + 1)  # end of each 250 ms bin

    # ---------- order book on the grid (last snapshot <= grid time) ----------
    ts_g, ap, av, bp, bv, n_snap, before = read_book(RAW / f"book_snapshot_25_{date}.csv.gz", L, grid)
    stale = before | ((grid - ts_g) > CFG["stale_us"])
    del ts_g

    a_tk = np.rint(ap / tick)
    b_tk = np.rint(bp / tick)
    ask1 = np.nan_to_num(a_tk[:, 0], nan=0).astype(np.int64)
    bid1 = np.nan_to_num(b_tk[:, 0], nan=0).astype(np.int64)
    stale |= np.isnan(a_tk[:, 0]) | np.isnan(b_tk[:, 0]) | (bid1 >= ask1)
    ask_off = np.where(np.isnan(a_tk), ABSENT, np.clip(a_tk - ask1[:, None], 0, ABSENT - 1)).astype(np.int16)
    bid_off = np.where(np.isnan(b_tk), ABSENT, np.clip(bid1[:, None] - b_tk, 0, ABSENT - 1)).astype(np.int16)
    ask_sz = np.nan_to_num(av, nan=0.0).astype(np.float32)
    bid_sz = np.nan_to_num(bv, nan=0.0).astype(np.float32)
    del ap, av, bp, bv, a_tk, b_tk

    mid_tk = (ask1 + bid1) / 2.0
    mid = mid_tk * tick

    # encoder input (paper layout): per level [ask offset from mid, log size, bid offset from mid, log size]
    enc = np.empty((N, 4 * Le), np.float32)
    for i in range(Le):
        ao = np.where(ask_off[:, i] == ABSENT, 100.0, ask_off[:, i] + (ask1 - mid_tk))
        bo = np.where(bid_off[:, i] == ABSENT, 100.0, bid_off[:, i] + (mid_tk - bid1))
        enc[:, 4 * i] = ao
        enc[:, 4 * i + 1] = np.log1p(ask_sz[:, i])
        enc[:, 4 * i + 2] = bo
        enc[:, 4 * i + 3] = np.log1p(bid_sz[:, i])

    # ---------- trades ----------
    tts, tside, tpx, tqty = read_trades(RAW / f"trades_{date}.csv.gz")
    tstep = np.searchsorted(grid, tts, side="left")  # trade in (grid[s-1], grid[s]] -> step s
    keep = tstep < N
    tstep, tside, tqty = tstep[keep], tside[keep], tqty[keep]
    tpx_tk = np.rint(tpx[keep] / tick).astype(np.int64)
    tr_ptr = np.searchsorted(tstep, np.arange(N + 1), side="left").astype(np.int64)
    buy_vol = np.bincount(tstep, weights=tqty * (tside == 1), minlength=N)
    sell_vol = np.bincount(tstep, weights=tqty * (tside == -1), minlength=N)
    n_tr = np.bincount(tstep, minlength=N).astype(np.float64)

    # ---------- hand-crafted microstructure features (all causal) ----------
    qa1, qb1 = ask_sz[:, 0].astype(np.float64), bid_sz[:, 0].astype(np.float64)
    sb5, sa5 = bid_sz[:, :5].sum(1, dtype=np.float64), ask_sz[:, :5].sum(1, dtype=np.float64)
    sb10, sa10 = bid_sz[:, :10].sum(1, dtype=np.float64), ask_sz[:, :10].sum(1, dtype=np.float64)
    pb1, pa1 = np.r_[bid1[0], bid1[:-1]], np.r_[ask1[0], ask1[:-1]]
    qb1p, qa1p = np.r_[qb1[0], qb1[:-1]], np.r_[qa1[0], qa1[:-1]]
    e_ofi = (bid1 >= pb1) * qb1 - (bid1 <= pb1) * qb1p - (ask1 <= pa1) * qa1 + (ask1 >= pa1) * qa1p
    depth_norm = roll_mean((qa1 + qb1) / 2.0, 120) + 1e-9
    logm = np.log(mid)
    r1 = np.r_[0.0, np.diff(logm)] * 1e4  # bps
    dm = np.r_[0.0, np.diff(mid)]
    gain, loss = np.clip(dm, 0, None), np.clip(-dm, 0, None)
    feats = {
        "spread_tk": (ask1 - bid1).astype(np.float64),
        "qimb1": (qb1 - qa1) / (qb1 + qa1 + 1e-12),
        "dimb5": (sb5 - sa5) / (sb5 + sa5 + 1e-12),
        "dimb10": (sb10 - sa10) / (sb10 + sa10 + 1e-12),
        "micro_off_tk": (ask1 * qb1 + bid1 * qa1) / (qa1 + qb1 + 1e-12) - mid_tk,
    }
    for w in (4, 20, 120):
        feats[f"ofi_{w}"] = roll_sum(e_ofi, w) / depth_norm
        b, s = roll_sum(buy_vol, w), roll_sum(sell_vol, w)
        feats[f"tfi_{w}"] = (b - s) / (b + s + 1e-12)
        feats[f"ret_{w}"] = (logm - np.r_[np.full(w, logm[0]), logm[:-w]]) * 1e4
    for w in (20, 120, 480):
        feats[f"rv_{w}"] = np.sqrt(roll_sum(r1 ** 2, w))
    for w in (1200, 2400, 7200):
        g, l_ = roll_mean(gain, w), roll_mean(loss, w)
        feats[f"rsi_{w}"] = 100.0 * g / (g + l_ + 1e-12) - 50.0
    feats["ntr_20"] = np.log1p(roll_sum(n_tr, 20))
    feats["depth_b10"] = np.log1p(sb10)
    feats["depth_a10"] = np.log1p(sa10)
    F = np.stack([feats[k] for k in FEAT_NAMES], 1).astype(np.float32)

    # ---------- pre-training targets ----------
    k, H = CFG["k_dir"], CFG["H"]
    # exact integer arithmetic (fix v2): float cumsums over a whole day leave ~1e-12 noise in "no change" windows
    mh = np.rint(mid / tick * 2).astype(np.int64)                      # mid in half-ticks
    cs = np.r_[0, np.cumsum(mh)]
    y_dir = np.full(N, np.nan, np.float32)
    y_dir[: N - k] = ((cs[k + 1 : N + 1] - cs[1 : N - k + 1]) - k * mh[: N - k]) / (k * mh[: N - k])  # DeepLOB smoothed label
    c2 = np.r_[0.0, np.cumsum(r1 ** 2)]
    bu, su = np.rint(buy_vol * 1000).astype(np.int64), np.rint(sell_vol * 1000).astype(np.int64)  # 0.001-BTC lots
    cb, cs_ = np.r_[0, np.cumsum(bu)], np.r_[0, np.cumsum(su)]
    y_vol = np.full(N, np.nan, np.float32)
    y_flow = np.full(N, np.nan, np.float32)
    t_idx = np.arange(N - H)
    y_vol[: N - H] = np.log(np.sqrt(np.clip(c2[t_idx + H + 1] - c2[t_idx + 1], 0.0, None)) + 0.05)
    fb, fs = cb[t_idx + H + 1] - cb[t_idx + 1], cs_[t_idx + H + 1] - cs_[t_idx + 1]
    y_flow[: N - H] = np.where(fb + fs > 0, (fb - fs) / np.maximum(fb + fs, 1), 0.0)
    y_fill = fill_targets(bid1, ask1, bid_off, ask_off, bid_sz, ask_sz, tr_ptr, tpx_tk, tqty.astype(np.float64),
                          tside, H, np.asarray(CFG["fill_d"], np.int64), float(CFG["q"]))

    # valid anchors: full lookback + horizon available inside the day, no stale step anywhere in the window
    T = CFG["T"]
    cst = np.r_[0, np.cumsum(stale.astype(np.int64))]
    t_all = np.arange(N)
    lo, hi = np.clip(t_all - T + 1, 0, N), np.clip(t_all + max(H, k) + 1, 0, N)
    valid = (t_all >= T - 1) & (t_all + max(H, k) < N) & ((cst[hi] - cst[lo]) == 0)

    np.savez(PROC / f"{date}.npz", enc=enc, feats=F, mid=mid, y_dir=y_dir, y_fill=y_fill, y_vol=y_vol,
             y_flow=y_flow, valid=valid, stale=stale)
    if save_full:
        np.savez_compressed(
            FULL / f"{date}_full.npz", grid=grid, mid=mid, bid1=bid1, ask1=ask1, bid_off=bid_off, ask_off=ask_off,
            bid_sz=bid_sz, ask_sz=ask_sz, stale=stale, feats=F, buy_vol=buy_vol.astype(np.float32),
            sell_vol=sell_vol.astype(np.float32), tr_ptr=tr_ptr, tr_px=tpx_tk, tr_qty=tqty.astype(np.float32),
            tr_side=tside, valid=valid)
    info = dict(date=date, n_snapshots=int(n_snap), n_trades=int(keep.sum()), stale_share=float(stale.mean()),
                valid_share=float(valid.mean()), mid_first=float(mid[0]), mid_last=float(mid[-1]),
                med_spread_tk=float(np.median(ask1 - bid1)),
                fill_rate=dict(zip(FILL_COLS, y_fill[valid].mean(0).round(4).tolist())),
                seconds=round(time.time() - t_start, 1))
    return info


infos = []
for d in CFG["dates"]:
    if (PROC / f"{d}.npz").exists():
        print("skip (done)", d)
        continue
    info = process_day(d, save_full=True)
    infos.append(info)
    print(json.dumps({k: v for k, v in info.items() if k != "fill_rate"}))
    gc.collect()
if infos:
    pd.DataFrame(infos).to_csv(OUT / "preprocess_info.csv", index=False)
    print(pd.DataFrame([i["fill_rate"] for i in infos], index=[i["date"] for i in infos]).round(3))
json.dump(dict(feat_names=FEAT_NAMES, fill_cols=FILL_COLS), open(OUT / "columns.json", "w"), indent=2)
