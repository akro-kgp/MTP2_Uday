# =====================================================================================
# CELL 4 — Export frozen-encoder embeddings for every day, run the hand-crafted-feature probe (contribution B),
#           and zip the small results folder for download.
#   <BASE>/emb/<task>_s<seed>_<date>.npz : emb [N,64] float16, head [N,n_out] float16, has [N] bool
#   <BASE>/out/probe_metrics.json        : same targets predicted from 23 hand-crafted features (linear)
#   <BASE>/mtp3_out.zip                  : checkpoints + metrics + norm stats  <-- download this
#   (<BASE> = /content/mtp3 on Colab, /kaggle/working on Kaggle. Nothing is written to Google Drive.)
# =====================================================================================
from sklearn.linear_model import LogisticRegression, Ridge


@torch.no_grad()
def export_embeddings(model, task, seed, bs=8192):
    model.eval()
    em, es = np.asarray(NORM["enc_mean"], np.float32), np.asarray(NORM["enc_std"], np.float32)
    for d in CFG["dates"]:
        z = np.load(PROC / f"{d}.npz")
        N = len(z["enc"])
        G = dict(enc=torch.tensor((z["enc"] - em) / es, dtype=torch.float32, device=DEV))
        idx_all = torch.arange(CFG["T"] - 1, N, device=DEV)
        embs, heads = [], []
        for b in range(0, len(idx_all), bs):
            idx = idx_all[b : b + bs]
            with torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
                o, e = model(windows(G, idx))
            embs.append(e.float().cpu()); heads.append(o.float().cpu())
        emb = np.zeros((N, EMB_DIM), np.float16); head = np.zeros((N, n_out(task)), np.float16)
        emb[CFG["T"] - 1 :] = torch.cat(embs).numpy(); head[CFG["T"] - 1 :] = torch.cat(heads).numpy()
        has = np.zeros(N, bool); has[CFG["T"] - 1 :] = True
        np.savez(EMB / f"{task}_s{seed}_{d}.npz", emb=emb, head=head, has=has)
        del G
    print("embeddings exported:", task, seed)


for (task, seed), model in MODELS.items():
    export_embeddings(model, task, seed)
torch.cuda.empty_cache()


# ---------------- probe: hand-crafted features -> same targets (offline answer to "does the deep encoder help?") ----
def load_feats(dates):
    F, yd, yf, yv, yfl, v = [], [], [], [], [], []
    for d in dates:
        z = load_day(d)  # exact labels (fix v2), defined in cell 3
        F.append(z["feats"]); yd.append(z["y_dir"]); yf.append(z["y_fill"]); yv.append(z["y_vol"])
        yfl.append(z["y_flow"]); v.append(z["valid"])
    return (np.concatenate(F), np.concatenate(yd), np.concatenate(yf), np.concatenate(yv), np.concatenate(yfl),
            np.flatnonzero(np.concatenate(v)))


Ftr, ydtr, yftr, yvtr, yfltr, atr = load_feats(CFG["train"])
Fte, ydte, yfte, yvte, yflte, ate = load_feats(CFG["test"])
fmu, fsd = Ftr[atr].mean(0), Ftr[atr].std(0) + 1e-9
json.dump(dict(feat_mean=fmu.astype(float).tolist(), feat_std=fsd.astype(float).tolist(), feat_names=COLS["feat_names"]),
          open(OUT / "norm_stats_feats.json", "w"), indent=2)
rng = np.random.default_rng(0)
sub = rng.choice(atr, size=min(400_000, len(atr)), replace=False)
Xs, Xt = (Ftr[sub] - fmu) / fsd, (Fte[ate[::2]] - fmu) / fsd
Xs, Xt = np.nan_to_num(Xs), np.nan_to_num(Xt)
al = NORM["alpha"]
cls = lambda y: np.where(y > al, 2, np.where(y < -al, 0, 1))  # noqa: E731
probe = {}
lr = LogisticRegression(max_iter=300, class_weight="balanced").fit(Xs, cls(ydtr[sub]))
p = lr.predict(Xt)
probe["dir"] = dict(acc=float(accuracy_score(cls(ydte[ate[::2]]), p)), f1_macro=float(f1_score(cls(ydte[ate[::2]]), p, average="macro")))
aucs = {}
for j, c in enumerate(COLS["fill_cols"]):
    ys, yt = yftr[sub, j], yfte[ate[::2], j]
    if 0 < ys.mean() < 1 and 0 < yt.mean() < 1:
        m = LogisticRegression(max_iter=300).fit(Xs, ys)
        aucs[c] = float(roc_auc_score(yt, m.predict_proba(Xt)[:, 1]))
probe["fill_auc"] = aucs
probe["fill_auc_mean"] = float(np.mean(list(aucs.values())))
for name, ys, yt in (("vol", yvtr[sub], yvte[ate[::2]]), ("flow", yfltr[sub], yflte[ate[::2]])):
    r = Ridge(alpha=1.0).fit(Xs, np.nan_to_num(ys))
    pr = r.predict(Xt)
    probe[f"r2_{name}"] = float(1 - np.mean((np.nan_to_num(yt) - pr) ** 2) / np.var(np.nan_to_num(yt)))
json.dump(probe, open(OUT / "probe_metrics.json", "w"), indent=2)
print("probe (hand-crafted, linear):", {k: v for k, v in probe.items() if k != "fill_auc"})

# ---------------- summary table + zip ----------------
rows = []
for f in sorted(OUT.glob("metrics_*.json")):
    m = json.load(open(f))
    t = m["test"]
    rows.append(dict(model=f"attnlob_{m['task']}_s{m['seed']}", params=m["n_params"], epochs=len(m["log"]),
                     test_acc=t.get("acc"), test_f1=t.get("f1_macro"), test_auc_mean=t.get("auc_mean"),
                     test_r2_vol=t.get("r2_vol"), test_r2_flow=t.get("r2_flow")))
rows.append(dict(model="probe_handcrafted_linear", test_acc=probe["dir"]["acc"], test_f1=probe["dir"]["f1_macro"],
                 test_auc_mean=probe["fill_auc_mean"], test_r2_vol=probe["r2_vol"], test_r2_flow=probe["r2_flow"]))
summary = pd.DataFrame(rows)
summary.to_csv(OUT / "pretrain_summary.csv", index=False)
print(summary.to_string(index=False))
zip_path = shutil.make_archive(str(BASE / "mtp3_out"), "zip", OUT)
print(f"DONE -> {zip_path} ({Path(zip_path).stat().st_size/1e6:.1f} MB): trained weights + metrics.",
      f"Large outputs stay on this runtime in {FULL} and {EMB}.")
if PLATFORM == "colab":
    # direct browser download to your computer (no Google Drive). If the popup is blocked, run cell 5.
    try:
        from google.colab import files
        files.download(zip_path)
    except Exception as e:  # noqa: BLE001
        print("automatic download failed:", e, "-> run cell 5 or use the Files panel (left sidebar) to download it")
