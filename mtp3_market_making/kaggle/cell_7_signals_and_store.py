# =====================================================================================
# CELL 7 — Per-day memory-mapped store for the RL stage
#   * book / trades / features in .npy files (memory-mapped -> several processes share one copy in RAM)
#   * standardised hand-crafted features (contribution B state)
#   * frozen Attn-LOB embeddings + head outputs for the `dir` and `mm` encoders (B/C states), computed on CPU or GPU
#     from the checkpoints of cell 3 (CKPT_DIR, default <BASE>/out)
#   * alpha_hat: linear (ridge) forecast of the 10 s mid change in ticks from the hand-crafted features (fitted on
#     TRAIN days) -> used by the "signal-skewed Avellaneda–Stoikov" benchmark
# Needs cells 1–2 (processed arrays). Writes <BASE>/store/<date>/*.npy and <BASE>/store/meta.json
# =====================================================================================
import torch.nn as nn

STORE = BASE / "store"
STORE.mkdir(parents=True, exist_ok=True)
CKPT_DIR = Path(globals().get("CKPT_DIR", OUT))
FEATS_NORM = json.load(open(CKPT_DIR / "norm_stats_feats.json"))
torch.set_num_threads(max(1, (os.cpu_count() or 4) - 2))
EMB_DIM = 64


# ---- Attn-LOB (identical architecture to cell 3; load_state_dict(strict=True) guards against any mismatch) ----
def conv_bn(cin, cout, k, s=(1, 1), pad=0):
    return nn.Sequential(nn.Conv2d(cin, cout, k, stride=s, padding=pad), nn.LeakyReLU(0.01), nn.BatchNorm2d(cout))


class AttnLOB(nn.Module):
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
        self.attn = nn.TransformerEncoderLayer(d, nhead=4, dim_feedforward=2 * d, dropout=0.1, batch_first=True)
        self.norm = nn.LayerNorm(d)
        self.emb = nn.Sequential(nn.Linear(2 * d, d), nn.GELU())
        self.head = nn.Linear(d, n_out)

    def embed(self, x):
        h = self.cnn(x)
        h = torch.cat([self.inc1(h), self.inc2(h), self.inc3(h)], 1)
        h = self.proj(h.squeeze(-1).transpose(1, 2)) + self.pos
        h = self.norm(self.attn(h))
        return self.emb(torch.cat([h[:, -1], h.mean(1)], 1))

    def forward(self, x):
        e = self.embed(x)
        return self.head(e), e


def load_encoder(task):
    ck = torch.load(CKPT_DIR / f"attnlob_{task}_s0.pt", map_location="cpu", weights_only=False)
    m = AttnLOB(ck["n_out"], T=ck["cfg"]["T"])
    m.load_state_dict(ck["state_dict"], strict=True)
    m.eval()
    return m, ck


@torch.inference_mode()
def encode_day(model, norm, enc, bs=1024):
    T = CFG["T"]
    em, es = np.asarray(norm["enc_mean"], np.float32), np.asarray(norm["enc_std"], np.float32)
    X = torch.from_numpy(((enc - em) / es).astype(np.float32))
    N = len(X)
    ar = torch.arange(-T + 1, 1)
    embs = np.zeros((N, EMB_DIM), np.float16)
    heads = None
    for b in range(T - 1, N, bs):
        idx = torch.arange(b, min(b + bs, N))
        o, e = model(X[idx[:, None] + ar].unsqueeze(1))
        if heads is None:
            heads = np.zeros((N, o.shape[1]), np.float16)
        embs[b : b + len(idx)] = e.numpy()
        heads[b : b + len(idx)] = o.numpy()
    return embs, heads


ENC = {t: load_encoder(t) for t in ("dir", "mm")}
fmu = np.asarray(FEATS_NORM["feat_mean"], np.float32)
fsd = np.asarray(FEATS_NORM["feat_std"], np.float32)

# ---- alpha_hat: ridge forecast of mid_tk[t+H] - mid_tk[t] (ticks) from standardised features, fitted on TRAIN ----
H_A = CFG["H"]
Xs, ys = [], []
rng = np.random.default_rng(0)
for d in CFG["train"]:
    z = np.load(FULL / f"{d}_full.npz")
    mid_tk = (z["bid1"].astype(np.float64) + z["ask1"]) / 2
    fz = np.clip(np.nan_to_num((z["feats"] - fmu) / fsd), -5, 5)
    ok = np.flatnonzero(z["valid"][: len(mid_tk) - H_A])
    pick = rng.choice(ok, size=min(60_000, len(ok)), replace=False)
    Xs.append(fz[pick]); ys.append(mid_tk[pick + H_A] - mid_tk[pick])
Xa, ya = np.concatenate(Xs), np.concatenate(ys)
lam = 10.0
Xa1 = np.c_[Xa, np.ones(len(Xa))]
w_alpha = np.linalg.solve(Xa1.T @ Xa1 + lam * np.eye(Xa1.shape[1]), Xa1.T @ ya)
r2_alpha_train = 1 - np.mean((ya - Xa1 @ w_alpha) ** 2) / np.var(ya)
print(f"alpha_hat ridge: train R2 = {r2_alpha_train:.4f} on {len(ya)} samples")

meta = dict(dates=CFG["dates"], train=CFG["train"], val=CFG["val"], test=CFG["test"], feat_names=FEATS_NORM["feat_names"],
            alpha_w=w_alpha.tolist(), alpha_r2_train=float(r2_alpha_train), emb_dim=EMB_DIM, days={})
t0 = time.time()
for d in CFG["dates"]:
    out = STORE / d
    out.mkdir(exist_ok=True)
    if (out / "done.flag").exists():
        meta["days"][d] = json.load(open(out / "info.json"))
        print("store: skip (done)", d)
        continue
    z = np.load(FULL / f"{d}_full.npz")
    arrs = dict(
        bid1=z["bid1"].astype(np.int64), ask1=z["ask1"].astype(np.int64), bid_off=z["bid_off"], ask_off=z["ask_off"],
        bid_sz=z["bid_sz"].astype(np.float32), ask_sz=z["ask_sz"].astype(np.float32), stale=z["stale"],
        tr_ptr=z["tr_ptr"].astype(np.int64), tr_px=z["tr_px"].astype(np.int64), tr_qty=z["tr_qty"].astype(np.float64),
        tr_side=z["tr_side"].astype(np.int8),
    )
    arrs["mid_tk"] = (arrs["bid1"] + arrs["ask1"]) / 2.0
    fz = np.clip(np.nan_to_num((z["feats"] - fmu) / fsd), -5, 5).astype(np.float32)
    arrs["featz"] = fz
    arrs["alpha"] = (np.c_[fz, np.ones(len(fz))] @ w_alpha).astype(np.float32)
    del z
    enc = np.load(PROC / f"{d}.npz")["enc"]
    for task, (model, ck) in ENC.items():
        e, h = encode_day(model, ck["norm"], enc)
        hf = h.astype(np.float32)
        if task == "dir":
            hf = np.exp(hf - hf.max(1, keepdims=True)); hf /= hf.sum(1, keepdims=True)       # class probabilities
        else:
            nf = len(ck["columns"]["fill_cols"])
            hf[:, :nf] = 1 / (1 + np.exp(-hf[:, :nf]))                                      # fill probabilities
        arrs[f"emb_{task}"], arrs[f"head_{task}"] = e, hf.astype(np.float16)
    for k, v in arrs.items():
        np.save(out / f"{k}.npy", v)
    info = dict(n=int(len(arrs["mid_tk"])), n_trades=int(len(arrs["tr_px"])))
    json.dump(info, open(out / "info.json", "w"))
    (out / "done.flag").write_text("ok")
    meta["days"][d] = info
    print(f"store: {d} done ({time.time()-t0:.0f}s)", flush=True)
    del arrs, enc
    gc.collect()
json.dump(meta, open(STORE / "meta.json", "w"), indent=2)
print("store ready:", STORE)
