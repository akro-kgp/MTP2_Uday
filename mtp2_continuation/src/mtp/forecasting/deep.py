"""Deep quantile forecasters (LSTM, TCN, Transformer) trained with pinball loss and early stopping."""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
from torch import nn

QUANTILES = (0.1, 0.5, 0.9)


class QuantileHead(nn.Module):
    """Monotone quantiles: q50 free, q10 = q50 - softplus(a), q90 = q50 + softplus(b)."""

    def __init__(self, d: int):
        super().__init__()
        self.lin = nn.Linear(d, 3)

    def forward(self, h):
        o = self.lin(h)
        mid = o[:, 0]
        lo = mid - nn.functional.softplus(o[:, 1])
        hi = mid + nn.functional.softplus(o[:, 2])
        return torch.stack([lo, mid, hi], dim=1)


class LSTMModel(nn.Module):
    def __init__(self, c_in: int, hidden: int = 32, dropout: float = 0.1):
        super().__init__()
        self.rnn = nn.LSTM(c_in, hidden, num_layers=1, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = QuantileHead(hidden)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.head(self.drop(out[:, -1]))


class CausalBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, k: int, dil: int, dropout: float):
        super().__init__()
        self.pad = (k - 1) * dil
        self.c1 = nn.Conv1d(c_in, c_out, k, dilation=dil)
        self.c2 = nn.Conv1d(c_out, c_out, k, dilation=dil)
        self.drop = nn.Dropout(dropout)
        self.res = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x):
        y = self.drop(torch.relu(self.c1(nn.functional.pad(x, (self.pad, 0)))))
        y = self.drop(torch.relu(self.c2(nn.functional.pad(y, (self.pad, 0)))))
        return torch.relu(y + self.res(x))


class TCNModel(nn.Module):
    def __init__(self, c_in: int, hidden: int = 32, dropout: float = 0.1, levels: int = 4, k: int = 3):
        super().__init__()
        blocks, c = [], c_in
        for i in range(levels):
            blocks.append(CausalBlock(c, hidden, k, 2**i, dropout))
            c = hidden
        self.net = nn.Sequential(*blocks)
        self.head = QuantileHead(hidden)

    def forward(self, x):  # x: [B, L, C]
        y = self.net(x.transpose(1, 2))
        return self.head(y[:, :, -1])


class TransformerModel(nn.Module):
    def __init__(self, c_in: int, hidden: int = 32, dropout: float = 0.1, lookback: int = 40, heads: int = 4, layers: int = 2):
        super().__init__()
        self.inp = nn.Linear(c_in, hidden)
        self.pos = nn.Parameter(torch.zeros(1, lookback, hidden))
        nn.init.normal_(self.pos, std=0.02)
        enc = nn.TransformerEncoderLayer(hidden, heads, dim_feedforward=2 * hidden, dropout=dropout, batch_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.norm = nn.LayerNorm(hidden)
        self.head = QuantileHead(hidden)

    def forward(self, x):
        h = self.inp(x) + self.pos[:, -x.shape[1]:]
        h = self.enc(h)
        return self.head(self.norm(h[:, -1]))


ARCHS = {"lstm": LSTMModel, "tcn": TCNModel, "transformer": TransformerModel}


def pinball_loss(pred, y, quantiles=QUANTILES):
    q = torch.tensor(quantiles, device=pred.device).view(1, -1)
    d = y.view(-1, 1) - pred
    return torch.maximum(q * d, (q - 1) * d).mean()


def train_model(arch: str, Xtr, ytr, Xva, yva, cfg, seed: int, log=print):
    torch.manual_seed(seed)
    np.random.seed(seed)
    c_in, L = Xtr.shape[2], Xtr.shape[1]
    kw = {"lookback": L} if arch == "transformer" else {}
    model = ARCHS[arch](c_in, hidden=cfg.hidden, **kw)
    ys = float(ytr.std()) or 1.0  # scale target for stable optimisation
    Xtr_t, ytr_t = torch.from_numpy(Xtr), torch.from_numpy(ytr / ys)
    Xva_t, yva_t = torch.from_numpy(Xva), torch.from_numpy(yva / ys)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=1e-5)
    best, best_state, wait = np.inf, None, 0
    n = len(Xtr_t)
    t0 = time.time()
    for ep in range(cfg.epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, cfg.batch_size):
            b = perm[i : i + cfg.batch_size]
            opt.zero_grad()
            loss = pinball_loss(model(Xtr_t[b]), ytr_t[b])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(pinball_loss(model(Xva_t), yva_t))
        if vl < best - 1e-5:
            best, best_state, wait = vl, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= cfg.patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    log(f"    {arch} seed={seed} epochs={ep + 1} best_val_pinball={best:.4f} ({time.time() - t0:.0f}s)")
    return model, ys, {"epochs": ep + 1, "val_pinball_scaled": best}


def predict(model, ys: float, X) -> np.ndarray:
    with torch.no_grad():
        out = []
        for i in range(0, len(X), 4096):
            out.append(model(torch.from_numpy(X[i : i + 4096])).numpy())
    return np.concatenate(out) * ys
