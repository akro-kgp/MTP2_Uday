# =====================================================================================
# CELL 3 — Attn-LOB encoder + pre-training on GPU
#   task "dir": 3-class mid-price direction (Guo, Lin & Huang 2023 / DeepLOB labels)          [paper baseline]
#   task "mm" : market-making-aware multi-task head (contribution C):
#               14 fill probabilities (bid/ask x 7 distances, queue-aware), future log-volatility, future flow imbalance
# Writes /kaggle/working/out/attnlob_<task>_s<seed>.pt (+ metrics json). ~15-30 min per run on a T4.
# =====================================================================================
import torch.nn as nn
import torch.nn.functional as Fnn
from sklearn.metrics import f1_score, roc_auc_score, accuracy_score, confusion_matrix

TASKS = ["dir", "mm"]
SEEDS = [0]                 # add 1, 2 if GPU time allows
EPOCHS, PATIENCE = 12, 3
BATCH, LR, WD = 1024, 1e-3, 1e-4
TRAIN_FRAC_PER_EPOCH = 0.5  # random half of the training anchors each epoch
EMB_DIM = 64
COLS = json.load(open(OUT / "columns.json"))
N_FILL = len(COLS["fill_cols"])


import warnings
warnings.filterwarnings("ignore", message="Using padding='same'")


# ----------------------------- data -----------------------------
def exact_targets(mid, buy_vol, sell_vol):
    """Direction / volatility / flow labels computed with exact integer arithmetic.
    (Fix v2: float cumsums over a whole day left ~1e-12 noise, so 'no change' windows got random labels.)"""
    N, k, H = len(mid), CFG["k_dir"], CFG["H"]
    mh = np.rint(mid / CFG["tick"] * 2).astype(np.int64)            # mid in half-ticks -> exact integers
    cs = np.r_[0, np.cumsum(mh)]
    y_dir = np.full(N, np.nan, np.float32)
    num = (cs[k + 1 : N + 1] - cs[1 : N - k + 1]) - k * mh[: N - k]  # k * (mean of next k mids - mid), exact
    y_dir[: N - k] = num / (k * mh[: N - k])                         # exactly 0 when the mid does not move
    r1 = np.r_[0.0, np.diff(np.log(mid))] * 1e4
    c2 = np.r_[0.0, np.cumsum(r1 ** 2)]
    t = np.arange(N - H)
    y_vol = np.full(N, np.nan, np.float32)
    y_vol[: N - H] = np.log(np.sqrt(np.clip(c2[t + H + 1] - c2[t + 1], 0.0, None)) + 0.05)
    bu = np.rint(np.asarray(buy_vol, np.float64) * 1000).astype(np.int64)   # 0.001-BTC lots -> exact integers
    su = np.rint(np.asarray(sell_vol, np.float64) * 1000).astype(np.int64)
    cb, cs2 = np.r_[0, np.cumsum(bu)], np.r_[0, np.cumsum(su)]
    fb, fs = cb[t + H + 1] - cb[t + 1], cs2[t + H + 1] - cs2[t + 1]
    y_flow = np.full(N, np.nan, np.float32)
    y_flow[: N - H] = np.where(fb + fs > 0, (fb - fs) / np.maximum(fb + fs, 1), 0.0)
    return y_dir, y_vol, y_flow


def load_day(d):
    z = np.load(PROC / f"{d}.npz")
    fz = np.load(FULL / f"{d}_full.npz")
    y_dir, y_vol, y_flow = exact_targets(z["mid"], fz["buy_vol"], fz["sell_vol"])
    return dict(enc=z["enc"], feats=z["feats"], y_dir=y_dir, y_fill=z["y_fill"], y_vol=y_vol, y_flow=y_flow,
                valid=z["valid"])


def load_split(dates):
    parts = {k: [] for k in ("enc", "y_dir", "y_fill", "y_vol", "y_flow", "valid")}
    for d in dates:
        z = load_day(d)
        for k in parts:
            parts[k].append(z[k])
    out = {k: np.concatenate(v) for k, v in parts.items()}
    out["anchors"] = np.flatnonzero(out["valid"])  # windows never cross days (valid requires t >= T-1 within day)
    return out


tr, va, te = load_split(CFG["train"]), load_split(CFG["val"]), load_split(CFG["test"])
a_tr = tr["anchors"]
NORM = dict(
    enc_mean=tr["enc"][a_tr].mean(0).astype(np.float64).tolist(),
    enc_std=(tr["enc"][a_tr].std(0) + 1e-6).astype(np.float64).tolist(),
    vol_mean=float(np.nanmean(tr["y_vol"][a_tr])), vol_std=float(np.nanstd(tr["y_vol"][a_tr]) + 1e-6),
    alpha=float(np.nanquantile(np.abs(tr["y_dir"][a_tr]), 1 / 3)),  # flat class ~1/3 of training samples
)
_yd = tr["y_dir"][a_tr]
NORM["share_exact_zero"] = float(np.mean(_yd == 0))
NORM["class_share_train"] = [float(np.mean(_yd < -NORM["alpha"])), float(np.mean(np.abs(_yd) <= NORM["alpha"])),
                             float(np.mean(_yd > NORM["alpha"]))]
json.dump(NORM, open(OUT / "norm_stats.json", "w"), indent=2)
print(f"alpha (dir threshold): {NORM['alpha']:.3e} = {NORM['alpha']*77500/CFG['tick']:.2f} ticks at 77.5k"
      f" | windows with no mid change: {NORM['share_exact_zero']:.1%}"
      f" | class shares down/flat/up: {np.round(NORM['class_share_train'], 3).tolist()}")
print("anchors train/val/test:", len(a_tr), len(va["anchors"]), len(te["anchors"]),
      "| NaN in y_vol/y_flow at anchors:", int(np.isnan(tr["y_vol"][a_tr]).sum()), int(np.isnan(tr["y_flow"][a_tr]).sum()))


def to_gpu(split):
    em, es = np.asarray(NORM["enc_mean"], np.float32), np.asarray(NORM["enc_std"], np.float32)
    g = dict(enc=torch.tensor((split["enc"] - em) / es, dtype=torch.float32, device=DEV))
    yd = split["y_dir"]
    cls = np.where(yd > NORM["alpha"], 2, np.where(yd < -NORM["alpha"], 0, 1))
    g["y_cls"] = torch.tensor(cls, dtype=torch.long, device=DEV)
    g["y_fill"] = torch.tensor(split["y_fill"], dtype=torch.float32, device=DEV)
    g["y_vol"] = torch.tensor(np.nan_to_num((split["y_vol"] - NORM["vol_mean"]) / NORM["vol_std"]), dtype=torch.float32, device=DEV)
    g["y_flow"] = torch.tensor(np.nan_to_num(split["y_flow"]), dtype=torch.float32, device=DEV)
    g["anchors"] = torch.tensor(split["anchors"], dtype=torch.long, device=DEV)
    return g


G_tr, G_va, G_te = to_gpu(tr), to_gpu(va), to_gpu(te)
AR = torch.arange(-CFG["T"] + 1, 1, device=DEV)


def windows(G, idx):
    return G["enc"][idx[:, None] + AR].unsqueeze(1)  # [B, 1, T, 40]


# ----------------------------- model -----------------------------
def conv_bn(cin, cout, k, s=(1, 1), pad=0):
    return nn.Sequential(nn.Conv2d(cin, cout, k, stride=s, padding=pad), nn.LeakyReLU(0.01), nn.BatchNorm2d(cout))


class AttnLOB(nn.Module):
    """DeepLOB-style CNN + Inception, with the LSTM replaced by multi-head self-attention (Guo et al. 2023)."""

    def __init__(self, n_out, T=50, d=EMB_DIM, ch=32):
        super().__init__()
        self.cnn = nn.Sequential(
            conv_bn(1, ch, (1, 2), s=(1, 2)), conv_bn(ch, ch, (4, 1), pad="same"), conv_bn(ch, ch, (4, 1), pad="same"),
            conv_bn(ch, ch, (1, 2), s=(1, 2)), conv_bn(ch, ch, (4, 1), pad="same"), conv_bn(ch, ch, (4, 1), pad="same"),
            conv_bn(ch, ch, (1, 10)), conv_bn(ch, ch, (4, 1), pad="same"), conv_bn(ch, ch, (4, 1), pad="same"),
        )
        self.inc1 = nn.Sequential(conv_bn(ch, 64, (1, 1)), conv_bn(64, 64, (3, 1), pad="same"))
        self.inc2 = nn.Sequential(conv_bn(ch, 64, (1, 1)), conv_bn(64, 64, (5, 1), pad="same"))
        self.inc3 = nn.Sequential(nn.MaxPool2d((3, 1), stride=1, padding=(1, 0)), conv_bn(ch, 64, (1, 1)))
        self.proj = nn.Linear(192, d)
        self.pos = nn.Parameter(torch.zeros(1, T, d))
        nn.init.normal_(self.pos, std=0.02)
        self.attn = nn.TransformerEncoderLayer(d, nhead=4, dim_feedforward=2 * d, dropout=0.1, batch_first=True)
        self.norm = nn.LayerNorm(d)
        self.emb = nn.Sequential(nn.Linear(2 * d, d), nn.GELU())
        self.head = nn.Linear(d, n_out)

    def embed(self, x):  # x [B, 1, T, 40]
        h = self.cnn(x)                                                     # [B, ch, T, 1]
        h = torch.cat([self.inc1(h), self.inc2(h), self.inc3(h)], 1)        # [B, 192, T, 1]
        h = self.proj(h.squeeze(-1).transpose(1, 2)) + self.pos             # [B, T, d]
        h = self.norm(self.attn(h))
        return self.emb(torch.cat([h[:, -1], h.mean(1)], 1))               # [B, d]

    def forward(self, x):
        e = self.embed(x)
        return self.head(e), e


def n_out(task):
    return 3 if task == "dir" else N_FILL + 2


def loss_fn(task, out, G, idx, cls_w):
    if task == "dir":
        return Fnn.cross_entropy(out, G["y_cls"][idx], weight=cls_w)
    l_fill = Fnn.binary_cross_entropy_with_logits(out[:, :N_FILL], G["y_fill"][idx])
    l_vol = Fnn.mse_loss(out[:, N_FILL], G["y_vol"][idx])
    l_flow = Fnn.mse_loss(out[:, N_FILL + 1], G["y_flow"][idx])
    return l_fill + 0.5 * l_vol + 0.5 * l_flow


@torch.no_grad()
def predict(model, G, idx_all, bs=8192):
    model.eval()
    outs = []
    for b in range(0, len(idx_all), bs):
        idx = idx_all[b : b + bs]
        with torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
            o, _ = model(windows(G, idx))
        outs.append(o.float())
    return torch.cat(outs)


def evaluate(task, model, G, stride=1):
    idx = G["anchors"][::stride]
    out = predict(model, G, idx)
    m = {"n": int(len(idx))}
    if task == "dir":
        y = G["y_cls"][idx].cpu().numpy()
        p = out.argmax(1).cpu().numpy()
        m.update(acc=float(accuracy_score(y, p)), f1_macro=float(f1_score(y, p, average="macro")),
                 confusion=confusion_matrix(y, p, labels=[0, 1, 2]).tolist(),
                 loss=float(Fnn.cross_entropy(out, G["y_cls"][idx]).item()))
    else:
        yf = G["y_fill"][idx].cpu().numpy()
        pf = torch.sigmoid(out[:, :N_FILL]).cpu().numpy()
        aucs = {}
        for j, c in enumerate(COLS["fill_cols"]):
            aucs[c] = float(roc_auc_score(yf[:, j], pf[:, j])) if 0 < yf[:, j].mean() < 1 else float("nan")
        yv, yfl = G["y_vol"][idx].cpu().numpy(), G["y_flow"][idx].cpu().numpy()
        pv, pfl = out[:, N_FILL].cpu().numpy(), out[:, N_FILL + 1].cpu().numpy()
        m.update(auc=aucs, auc_mean=float(np.nanmean(list(aucs.values()))),
                 brier=float(np.mean((pf - yf) ** 2)), base_rate=yf.mean(0).round(4).tolist(),
                 r2_vol=float(1 - np.mean((yv - pv) ** 2) / np.var(yv)),
                 r2_flow=float(1 - np.mean((yfl - pfl) ** 2) / np.var(yfl)),
                 loss=float(loss_fn("mm", out, G, idx, None).item()))
    return m


def train(task, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    model = AttnLOB(n_out(task), T=CFG["T"]).to(DEV)
    n_par = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    scaler = torch.amp.GradScaler("cuda", enabled=DEV == "cuda")
    cls_w = None
    if task == "dir":
        cnt = torch.bincount(G_tr["y_cls"][G_tr["anchors"]], minlength=3).float()
        cls_w = (cnt.sum() / (3 * cnt)).to(DEV)
    best, best_state, bad, log = float("inf"), None, 0, []
    n_ep = int(len(G_tr["anchors"]) * TRAIN_FRAC_PER_EPOCH)
    for ep in range(EPOCHS):
        model.train()
        t0 = time.time()
        perm = G_tr["anchors"][torch.randperm(len(G_tr["anchors"]), device=DEV)[:n_ep]]
        tot, nb = 0.0, 0
        for b in range(0, n_ep, BATCH):
            idx = perm[b : b + BATCH]
            with torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
                out, _ = model(windows(G_tr, idx))
                loss = loss_fn(task, out.float(), G_tr, idx, cls_w)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            tot += loss.item(); nb += 1
        sched.step()
        vm = evaluate(task, model, G_va, stride=4)
        log.append(dict(epoch=ep, train_loss=tot / nb, val_loss=vm["loss"],
                        val_metric=vm.get("f1_macro", vm.get("auc_mean")), sec=round(time.time() - t0, 1)))
        print(f"[{task} s{seed}] ep {ep:2d} train {tot/nb:.4f} val {vm['loss']:.4f} "
              f"{'f1' if task=='dir' else 'auc'} {log[-1]['val_metric']:.4f} ({log[-1]['sec']}s)")
        if vm["loss"] < best - 1e-4:
            best, bad = vm["loss"], 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(best_state)
    metrics = dict(task=task, seed=seed, n_params=n_par, log=log,
                   val=evaluate(task, model, G_va, stride=1), test=evaluate(task, model, G_te, stride=1))
    torch.save(dict(state_dict=best_state, task=task, seed=seed, n_out=n_out(task), emb_dim=EMB_DIM, cfg=CFG,
                    norm=NORM, columns=COLS, metrics=metrics), OUT / f"attnlob_{task}_s{seed}.pt")
    json.dump(metrics, open(OUT / f"metrics_{task}_s{seed}.json", "w"), indent=2)
    print(f"== {task} s{seed}: params {n_par:,}; test",
          {k: v for k, v in metrics["test"].items() if k in ("acc", "f1_macro", "auc_mean", "r2_vol", "r2_flow")})
    return model, metrics


MODELS = {}
for task in TASKS:
    for seed in SEEDS:
        MODELS[(task, seed)] = train(task, seed)[0]
        torch.cuda.empty_cache()
        # keep an up-to-date zip of weights + metrics on the runtime disk after every model (no Drive involved)
        shutil.make_archive(str(BASE / "mtp3_out"), "zip", OUT)
        print("saved", BASE / "mtp3_out.zip")
