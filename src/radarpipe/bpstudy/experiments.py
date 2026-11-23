"""The non-CNN members of the Parralejo experiment list (best40 / best41 and the ones that hurt at 10 Hz), on the
study windows, trained on the measured anchors of the training partition (the weak labels only in '_B' arms):

    ridge   standardised window features (training statistics, NaN := training median), closed-form ridge, alpha
            fixed 10 (PLAN.md); '_qn' quantile-normal transform first (best40 DBP ridge); '_cmix' 300 C-Mixup
            samples between anchors of similar SBP (hurt for SBP at 10 Hz); '_cv' alpha by leave-one-anchor-out over
            1e0..1e5 (inner CV hurt at 10 Hz); '_B' + interpolated weak labels (weight 1, an assumption)
    knn     3 nearest anchors (standardised features), mean of their labels
    krr     RBF kernel ridge, gamma = 1 / features, alpha 1
    tnn     twin network (best41): f(a, b) = 1/2 [MLP(a, b) - MLP(b, a)] trained on every ordered anchor pair to the
            label difference; prediction = mean over anchors of (y_j + f(x, a_j)); inputs = first k principal
            components of the standardised features (k = min(5, anchors - 1)); 3 inner seeds averaged
    dbranch best40 'D' adapted to 200 Hz: 1-D CNN on the chest displacement x, x', x'' (the middle 20 s of the window,
            4000 samples, no down-sampling) + 2-D CNN on log|STFT| (0-20 Hz) + MLP on the radar features; anchors only;
            AdamW 1e-3, 300 steps, Huber on SBP and DBP
Feature blocks (bpstudy.features, bpstudy.variants): phys, rdm4, rdm4mov, circ, ampm, pca (5 PCs of the abs maps).
Every run writes the same files as bpstudy.train (config, metrics, predictions), so `report` reads them alike.
"""
from __future__ import annotations

import torch  # first: on this PC torch fails to load (WinError 1114) once numpy / pandas are loaded

from datetime import datetime
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import savgol_filter, stft

from radarpipe.bpstudy import data, maps
from radarpipe.bpstudy.train import TARGETS, balanced_stats, code_hash, evaluate, plot_sessions
from radarpipe.dsp import slowtime

ALPHA, ALPHAS = 10.0, (1.0, 10.0, 1e2, 1e3, 1e4, 1e5)
SETS = {"phys": ("phys",), "rdm4": ("rdm4",), "rdm4mov": ("rdm4mov",), "circampm": ("circ", "ampm"), "pca": ("pca",),
        "sbpset": ("rdm4", "phys", "circ"), "dbpset": ("rdm4mov", "circ", "ampm", "phys"),
        "all": ("phys", "rdm4", "rdm4mov", "circ", "ampm", "pca"),
        # multi-channel physiology (SP_FINDINGS.md) alone and with the rdm4 blocks
        "physmc": ("physmc",), "mcset": ("rdm4mov", "physmc"), "mcall": ("rdm4", "rdm4mov", "physmc", "circ", "ampm")}


def blocks(study: Path, train: np.ndarray) -> dict:
    z = np.load(study / "windows.npz")
    v = np.load(study / "variants.npz")
    X = z["maps"].reshape(len(z["maps"]), -1)
    mu, sd = X[train].mean(0), X[train].std(0) + 1e-6
    Z = (X - mu) / sd
    V = np.linalg.svd(Z[train] - Z[train].mean(0), full_matrices=False)[2][:5]
    ampm = v["ampm"].astype(float).copy()
    ampm[~np.isfinite(ampm) | (np.abs(ampm) > 1e12)] = np.nan             # variants.npz built before the ampm fix
    out = {"phys": z["phys"], "rdm4": v["rdm4"], "rdm4mov": v["rdm4mov"], "circ": v["circ"], "ampm": ampm,
           "pca": (Z - Z[train].mean(0)) @ V.T}
    if "physmc" in v.files:
        out["physmc"] = v["physmc"]
    return out


def _prep(F: np.ndarray, fit: np.ndarray, qn: bool, sessions: np.ndarray | None = None) -> np.ndarray:
    """NaN := median of the fit rows; with `sessions`, every session first standardised by its own windows (radar
    only, no label: the level of a person's features is removed, what changes inside a session stays)."""
    F = F.astype(float).copy()
    if sessions is not None:
        for s in np.unique(sessions):
            m = sessions == s
            F[m] = (F[m] - np.nanmean(F[m], 0)) / (np.nanstd(F[m], 0) + 1e-9)
    med = np.nanmedian(F[fit], 0)
    med = np.where(np.isfinite(med), med, 0.0)
    F = np.where(np.isfinite(F), F, med)
    if qn:                                                                 # rank -> normal scores of the fit rows
        from scipy.stats import norm
        ref = np.sort(F[fit], 0)
        n = len(ref)
        F = np.stack([norm.ppf(np.clip((np.searchsorted(ref[:, j], F[:, j], side="left") + 0.5) / (n + 1), 1e-3, 1 - 1e-3))
                      for j in range(F.shape[1])], 1)
    mu, sd = F[fit].mean(0), F[fit].std(0) + 1e-9
    return (F - mu) / sd


def ridge_fit(Z: np.ndarray, Y: np.ndarray, alpha: float):
    ym = Y.mean(0)
    w = np.linalg.solve(Z.T @ Z + alpha * np.eye(Z.shape[1]), Z.T @ (Y - ym))
    return lambda Q: Q @ w + ym


def run(study: Path, arm: str, out_root: Path, seed: int = 0) -> Path:
    """arm = '<model>_<set>[_qn][_cmix][_cv][_B]', e.g. ridge_sbpset_qn, tnn_rdm4, knn_phys, dbranch."""
    M = pd.read_csv(study / "manifest.csv")
    protocol = json.loads((study / "protocol.json").read_text(encoding="utf-8"))
    train = (M.split == "train").to_numpy()
    A = M[train & M.label_type.str.startswith("measured")]
    W = M[train & (M.label_type == "interpolated_weak")]
    ym, ys = balanced_stats(A)
    parts = arm.split("_")
    model, opts = parts[0], set(parts[1:])
    fit_rows = A.row.to_numpy()
    Y = A[list(TARGETS)].to_numpy(float)
    if "B" in opts:
        fit_rows = np.r_[fit_rows, W.row.to_numpy()]
        Y = np.r_[Y, W[list(TARGETS)].to_numpy(float)]
    rng = np.random.default_rng(seed)
    if model == "dbranch":
        P = _dbranch(study, M, A, train, ym, ys, seed)
    elif model == "iqnet":
        P = _iqnet(study, M, A, train, ym, ys, seed)
    else:
        name = next(p for p in parts[1:] if p in SETS)
        B = blocks(study, train)
        F = np.concatenate([B[b].reshape(len(M), -1) for b in SETS[name]], 1)
        Z = _prep(F, train, "qn" in opts, M.session_id.to_numpy() if "sn" in opts else None)
        Zf = Z[fit_rows]
        if model == "ridge":
            alpha = ALPHA
            if "cv" in opts:                                               # leave-one-anchor-out over the grid
                err = [sum(np.abs(ridge_fit(np.delete(Zf, i, 0), np.delete(Y, i, 0), a)(Zf[i:i + 1]) - Y[i]).sum()
                           for i in range(len(Zf))) for a in ALPHAS]
                alpha = ALPHAS[int(np.argmin(err))]
            Zt, Yt = Zf, Y
            if "cmix" in opts:                                             # 300 C-Mixup samples (best40 round 97)
                d2 = (Y[:, 0][:, None] - Y[:, 0][None]) ** 2
                Pm = np.exp(-d2 / (2 * 8.0 ** 2))
                np.fill_diagonal(Pm, 0)
                Pm /= Pm.sum(1, keepdims=True)
                a = rng.integers(0, len(Zf), 300)
                b = np.array([rng.choice(len(Zf), p=Pm[i]) for i in a])
                lam = rng.beta(2, 2, 300)[:, None]
                Zt, Yt = np.r_[Zf, lam * Zf[a] + (1 - lam) * Zf[b]], np.r_[Y, lam * Y[a] + (1 - lam) * Y[b]]
            P = ridge_fit(Zt, Yt, alpha)(Z)
        elif model == "knn":
            d = ((Z[:, None, :] - Zf[None]) ** 2).sum(-1)
            P = Y[np.argsort(d, 1)[:, :3]].mean(1)
        elif model == "krr":
            g = 1.0 / Z.shape[1]
            K = np.exp(-g * ((Zf[:, None] - Zf[None]) ** 2).sum(-1))
            coef = np.linalg.solve(K + np.eye(len(K)), Y - Y.mean(0))
            P = np.exp(-g * ((Z[:, None] - Zf[None]) ** 2).sum(-1)) @ coef + Y.mean(0)
        elif model == "tnn":
            P = _tnn(Z, Zf, Y, seed)
        else:
            raise ValueError(arm)
    return _write(study, M, A, protocol, arm, seed, P, ym, out_root)


def _tnn(Z, Zf, Y, seed):
    k = min(5, len(Zf) - 1)
    Vt = np.linalg.svd(Zf - Zf.mean(0), full_matrices=False)[2][:k]
    Pa, Pz = (Zf - Zf.mean(0)) @ Vt.T, (Z - Zf.mean(0)) @ Vt.T
    s = Pa.std(0) + 1e-9
    Pa, Pz = Pa / s, Pz / s
    ym, ysd = Y.mean(0), Y.std(0) + 1.0
    Yz = (Y - ym) / ysd
    preds = []
    for sub in range(3):
        torch.manual_seed(seed * 10 + sub)
        net = torch.nn.Sequential(torch.nn.Linear(2 * k, 64), torch.nn.GELU(), torch.nn.Dropout(0.2), torch.nn.Linear(64, 64),
                                  torch.nn.GELU(), torch.nn.Linear(64, 2))
        f = lambda a, b: 0.5 * (net(torch.cat([a, b], 1)) - net(torch.cat([b, a], 1)))
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
        i, j = np.meshgrid(np.arange(len(Pa)), np.arange(len(Pa)), indexing="ij")
        i, j = i.ravel(), j.ravel()
        A_ = torch.tensor(Pa, dtype=torch.float32)
        T_ = torch.tensor(Yz[i] - Yz[j], dtype=torch.float32)
        net.train()
        for _ in range(150):
            a = A_[i] + 0.05 * torch.randn(len(i), k)
            loss = torch.nn.functional.huber_loss(f(a, A_[j]), T_)
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            Q = torch.tensor(Pz, dtype=torch.float32)
            out = np.stack([(torch.tensor(Yz[jj], dtype=torch.float32) + f(Q, A_[jj].expand(len(Q), -1))).numpy()
                            for jj in range(len(Pa))]).mean(0)
        preds.append(out * ysd + ym)
    return np.mean(preds, 0)


def displacement_windows(study: Path, M: pd.DataFrame) -> np.ndarray:
    """[windows, 3, 4000]: x, x', x'' (Savitzky-Golay) of the chest displacement, the middle 20 s of every window,
    at 200 Hz; cached in the study folder."""
    path = study / "disp200.npz"
    if path.exists():
        return np.load(path)["d"]
    protocol = json.loads((study / "protocol.json").read_text(encoding="utf-8"))
    out = []
    for folder in protocol["sessions"]:
        c = data.cube(Path(folder))
        rF, valid, fs, lam, r = c["rF"], ~c["invalid"], float(c["fs"]), float(c["lam"]), c["rBins"]
        static = rF[valid].mean(0)
        gate = np.flatnonzero((r >= 0.30) & (r <= 0.70))
        W, step = int(round(maps.WIN_S * fs)), int(round(maps.STEP_S * fs))
        mid = slice(int(5 * fs), int(25 * fs))
        for s in range(0, len(rF) - W + 1, step):
            x = rF[s:s + W].astype(np.complex128)
            x[~valid[s:s + W]] = static
            b = int(gate[np.argmax(slowtime.moving_power(x)[gate])])
            try:
                d = slowtime.site_signal(x[:, :, b], lam)[3]
            except (ValueError, np.linalg.LinAlgError):
                d = np.zeros(W)
            d = d[mid] - d[mid].mean()
            out.append(np.stack([d, savgol_filter(d, 21, 3, deriv=1, delta=1 / fs), savgol_filter(d, 21, 3, deriv=2, delta=1 / fs)]))
    D = np.stack(out).astype(np.float32)
    assert len(D) == len(M), (len(D), len(M))
    np.savez_compressed(path, d=D)
    return D


def _dbranch(study, M, A, train, ym, ys, seed):
    D = displacement_windows(study, M)
    fs = 200.0
    S = np.stack([np.log10(np.abs(stft(d[0], fs, nperseg=256, noverlap=192)[2][:26]) + 1e-9) for d in D]).astype(np.float32)   # 0-20 Hz
    F = np.load(study / "windows.npz")["phys"]
    F = _prep(F, train, False).astype(np.float32)
    Dz = (D - D[train].mean((0, 2), keepdims=True)) / (D[train].std((0, 2), keepdims=True) + 1e-9)
    Sz = (S - S[train].mean(0)) / (S[train].std(0) + 1e-9)
    torch.manual_seed(seed)

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            layers, c = [], 3
            for co, k, st in ((32, 7, 2), (64, 5, 2), (64, 5, 2), (128, 3, 2)):
                layers += [torch.nn.Conv1d(c, co, k, st, k // 2), torch.nn.BatchNorm1d(co), torch.nn.GELU()]
                c = co
            self.ts = torch.nn.Sequential(*layers)
            self.st = torch.nn.Sequential(torch.nn.Conv2d(1, 16, 3, padding=1), torch.nn.BatchNorm2d(16), torch.nn.GELU(),
                                          torch.nn.MaxPool2d(2), torch.nn.Conv2d(16, 32, 3, padding=1), torch.nn.BatchNorm2d(32),
                                          torch.nn.GELU(), torch.nn.AdaptiveAvgPool2d(1))
            self.ft = torch.nn.Sequential(torch.nn.Linear(F.shape[1], 64), torch.nn.GELU(), torch.nn.Dropout(0.3))
            self.head = torch.nn.Sequential(torch.nn.Dropout(0.3), torch.nn.Linear(256 + 32 + 64, 2))

        def forward(self, d, s, f):
            h = self.ts(d)
            return self.head(torch.cat([h.mean(-1), h.amax(-1), self.st(s[:, None]).flatten(1), self.ft(f)], 1))

    net = Net()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    Dt, St, Ft = (torch.tensor(a, dtype=torch.float32) for a in (Dz, Sz, F))
    rows = torch.tensor(A.row.to_numpy())
    Y = torch.tensor(((A[list(TARGETS)].to_numpy() - ym) / ys).astype(np.float32))
    net.train()
    for _ in range(300):
        loss = torch.nn.functional.huber_loss(net(Dt[rows], St[rows], Ft[rows]), Y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        return net(Dt, St, Ft).numpy() * ys + ym


def iq_windows(study: Path, M: pd.DataFrame) -> np.ndarray:
    """[windows, 72, 4000] float16: real and imaginary part of the chest bin and its two neighbours x 12 virtual
    channels, the middle 20 s of every window at 200 Hz (no down-sampling), static part removed, divided by one RMS
    per window (relative amplitudes and phases kept; best40 dl.py 'iq'). Cached in the study folder."""
    path = study / "iq200.npz"
    if path.exists():
        return np.load(path)["iq"]
    protocol = json.loads((study / "protocol.json").read_text(encoding="utf-8"))
    out = []
    for folder in protocol["sessions"]:
        c = data.cube(Path(folder))
        rF, valid, fs, r = c["rF"], ~c["invalid"], float(c["fs"]), c["rBins"]
        static = rF[valid].mean(0)
        gate = np.flatnonzero((r >= 0.30) & (r <= 0.70))
        W, step = int(round(maps.WIN_S * fs)), int(round(maps.STEP_S * fs))
        mid = slice(int(5 * fs), int(25 * fs))
        for s0 in range(0, len(rF) - W + 1, step):
            x = rF[s0:s0 + W].astype(np.complex128)
            x[~valid[s0:s0 + W]] = static
            b = int(gate[np.argmax(slowtime.moving_power(x)[gate])])
            z = x[mid, :, b - 1:b + 2]
            z = z - z.mean(0)
            z = z / (np.sqrt(np.mean(np.abs(z) ** 2)) + 1e-30)
            z = z.reshape(len(z), -1).T                                   # [36, T]
            out.append(np.concatenate([z.real, z.imag]).astype(np.float16))
    D = np.stack(out)
    assert len(D) == len(M), (len(D), len(M))
    np.savez_compressed(path, iq=D)
    return D


def _iqnet(study, M, A, train, ym, ys, seed):
    """1-D CNN (best40 D time-series branch, 4 strided conv layers, mean + max pool) on the 72 I/Q channels."""
    D = iq_windows(study, M).astype(np.float32)
    torch.manual_seed(seed)
    layers, c = [], D.shape[1]
    for co, k, st in ((64, 7, 4), (64, 5, 4), (128, 5, 2), (128, 3, 2)):
        layers += [torch.nn.Conv1d(c, co, k, st, k // 2), torch.nn.BatchNorm1d(co), torch.nn.GELU()]
        c = co
    enc = torch.nn.Sequential(*layers)
    head = torch.nn.Sequential(torch.nn.Dropout(0.3), torch.nn.Linear(2 * c, 2))
    net = lambda x: head(torch.cat([enc(x).mean(-1), enc(x).amax(-1)], 1))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(head.parameters()), lr=1e-3, weight_decay=1e-2)
    Dt = torch.tensor(D)
    rows = torch.tensor(A.row.to_numpy())
    Y = torch.tensor(((A[list(TARGETS)].to_numpy() - ym) / ys).astype(np.float32))
    enc.train()
    head.train()
    for _ in range(300):
        loss = torch.nn.functional.huber_loss(net(Dt[rows]), Y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    enc.eval()
    head.eval()
    with torch.no_grad():
        return np.concatenate([net(Dt[i:i + 32]).numpy() for i in range(0, len(Dt), 32)]) * ys + ym


def _write(study, M, A, protocol, arm, seed, P, ym, out_root) -> Path:
    run_id = f"{datetime.now():%Y%m%d_%H%M%S}_{arm}_seed{seed}"
    out = out_root / run_id
    out.mkdir(parents=True)
    pred = M.copy()
    measured = pred.label_type.str.startswith("measured")
    weak = pred.label_type == "interpolated_weak"
    for t in TARGETS:
        pred[f"y_{t}"] = pred[t].where(measured)
        pred[f"weak_{t}"] = pred[t].where(weak)
    pred = pred.drop(columns=list(TARGETS))
    pred["p_sbp"], pred["p_dbp"] = P[:, 0], P[:, 1]
    pred.to_csv(out / "predictions.csv", index=False)
    metrics = evaluate(pred, ym, A)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out / "config.json").write_text(json.dumps({"run_id": run_id, "arm": arm, "seed": seed, "code_hash": code_hash(),
                                                 "split_hash": protocol["split_hash"], "split": protocol["split"],
                                                 "locked": {"alpha": ALPHA, "alphas_cv": ALPHAS}, "status": "complete"},
                                                indent=2), encoding="utf-8")
    plot_sessions(pred, study, out)
    return out
