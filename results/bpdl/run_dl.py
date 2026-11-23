"""DNN families D0-D6 of PLAN.md (fixed before scoring) on the window ensembles of the beat dataset: a small 1-D CNN on
the mean beat of each 30-s window (18-35 Hz and 7-35 Hz envelopes, [-0.3, 1.2] s around the refined marks) + the
window RR. LOSO over the labelled persons; a person's prediction = median over its windows and over 5 seeds.
    D0  supervised (window label = its session's mean BP)
    D1  D0 + within-session prediction variance on the unlabelled windows (weight 1)
    D2  D0 + mean teacher (EMA 0.99, augmentation, MSE consistency on the unlabelled windows, weight 1)
    D3  Noisy Student: W-map-hr teacher (fitted on the training persons, beat-dataset Td / HR) labels the unlabelled
        sessions of other persons; student = D0 with augmentation on true + pseudo labels (weight 0.5)
    D4  W-map-hr + CNN residual (residuals of the training persons from an inner-LOSO teacher), residual x 0.5
    D5  encoder pretrained on every window (mask 30 % and reconstruct + radar RR), frozen; ridge a=10 on person means
    D6  encoder trained to predict the DSP Td and LVET of every ok window (no BP); W-map-hr on the network's Td
Round 2 (PLAN.md, written after round 1 was scored, before round 2):
    D7  C-Mixup (Beta(0.5, 0.5), partner ~ exp(-d^2 / 2) on the standardised labels)
    D8  + auxiliary heads for the DSP Td, LVET, RR of every gated window (labelled, unlabelled, test person)
    D9  + Windkessel ratio penalty ((DBP / SBP - exp(-Td / tau)) / 0.05)^2 on every gated window (PINN-like)
    D10 D0 (same seeds) with the BatchNorm statistics recomputed on the test person's windows (AdaBN)
    E1  mean of W-map-hr (L34; SBP + median PP, L37) and D0
    D11 CNN for the pulse pressure only; SBP = W-map-hr DBP (L34) + its PP, DBP = W-map-hr
Round 3: D12 = D0 with a third input, the mean beat of the first 0.7-12 Hz displacement channel (chest pulse)
Unlabelled windows = the 7 unlabelled sessions + the test person's own windows (radar only, never its BP).
python results/bpdl/run_dl.py [arm ...] -> results/bpdl/dl/<arm>.csv (per-person predictions), dl/summary.csv"""
import torch
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from torch import nn

sys.path.insert(0, str(Path(__file__).parent))
import common as C  # noqa: E402

OUT = Path("results/bpdl/dl")
SEEDS, EPOCHS, BATCH, LR, WD = 5, 80, 64, 1e-3, 1e-2
torch.set_num_threads(6)


class Enc(nn.Module):
    def __init__(self, in_ch=2):
        super().__init__()
        blk = lambda i, o, s: [nn.Conv1d(i, o, 7, s, 3), nn.BatchNorm1d(o), nn.GELU()]
        self.conv = nn.Sequential(*blk(in_ch, 16, 1), *blk(16, 32, 2), *blk(32, 32, 2))

    def forward(self, x):
        h = self.conv(x)
        return h.mean(-1), h


class Net(nn.Module):
    def __init__(self, n_out=2, recon=False, in_ch=2):
        super().__init__()
        self.enc = Enc(in_ch)
        self.head = nn.Sequential(nn.Linear(33, 32), nn.GELU(), nn.Linear(32, n_out))
        self.dec = nn.Linear(32 * 38, 2 * 150) if recon else None

    def forward(self, x, rr):
        z, h = self.enc(x)
        y = self.head(torch.cat([z, rr[:, None]], 1))
        return (y, self.dec(h.flatten(1)).view(-1, 2, 150)) if self.dec is not None else y


def augment(x, g):
    k = int(g.integers(-2, 3))
    x = torch.roll(x, k, -1) * float(np.exp(g.uniform(np.log(0.8), np.log(1.25))))
    return x + 0.05 * torch.randn_like(x)


def fit(arm, X, rr, y, w, U, Urr, Usess, seed, ex=None):
    """X [n, 2, 150] labelled (or pseudo) windows, y [n, 2] standardised, w [n] weights; U unlabelled windows;
    ex: the round-2 extras (D8 aux windows / targets, D9 physics windows / ratio targets / label scale)."""
    torch.manual_seed(seed)
    g = np.random.default_rng(seed)
    net = Net(n_out=5 if arm == "D8" else y.shape[1], in_ch=X.shape[1])
    if arm == "D7":                                                        # C-Mixup partner probabilities
        d2 = ((y[:, None, :] - y[None, :, :]) ** 2).sum(-1).numpy()
        Pm = np.exp(-d2 / 2)
        np.fill_diagonal(Pm, 0)
        Pm /= Pm.sum(1, keepdims=True)
    ema = Net() if arm == "D2" else None
    if ema is not None:
        ema.load_state_dict(net.state_dict())
        for p in ema.parameters():
            p.requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
    n = len(X)
    groups = [np.flatnonzero(Usess == s) for s in np.unique(Usess)] if U is not None else []
    for ep in range(EPOCHS):
        net.train()
        for b in np.array_split(g.permutation(n), max(1, n // BATCH)):
            xb, rb, yb = X[b], rr[b], y[b]
            if arm in ("D2", "D3"):
                xb = augment(xb, g)
            if arm == "D7":
                j = np.array([g.choice(n, p=Pm[i]) for i in b])
                lam = torch.tensor(g.beta(0.5, 0.5, len(b)), dtype=torch.float32)
                xb = lam[:, None, None] * xb + (1 - lam[:, None, None]) * X[j]
                rb = lam * rb + (1 - lam) * rr[j]
                yb = lam[:, None] * yb + (1 - lam[:, None]) * y[j]
            out = net(xb, rb)
            loss = (w[b][:, None] * (out[:, :yb.shape[1]] - yb) ** 2).mean()
            if arm == "D8":
                i = g.choice(len(ex["Ax"]), min(BATCH, len(ex["Ax"])), replace=False)
                loss = loss + ((net(ex["Ax"][i], ex["Arr"][i])[:, 2:] - ex["At"][i]) ** 2).mean()
            if arm == "D9":
                i = g.choice(len(ex["Px"]), min(BATCH, len(ex["Px"])), replace=False)
                v = net(ex["Px"][i], ex["Prr"][i]) * ex["sd"] + ex["mu"]       # mmHg
                loss = loss + (((v[:, 1] / v[:, 0] - ex["Pr"][i]) / 0.05) ** 2).mean()
            if arm == "D1" and groups:
                gs = [groups[i] for i in g.choice(len(groups), min(4, len(groups)), replace=False)]
                idx = [g.choice(q, min(8, len(q)), replace=False) for q in gs]
                p = [net(U[i], Urr[i]) for i in idx]
                loss = loss + sum(((q - q.mean(0)) ** 2).mean() for q in p) / len(p)
            if arm == "D2" and U is not None:
                i = g.choice(len(U), min(BATCH, len(U)), replace=False)
                with torch.no_grad():
                    ema.eval()
                    t = ema(augment(U[i], g), Urr[i])
                loss = loss + ((net(augment(U[i], g), Urr[i]) - t) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            if ema is not None:
                with torch.no_grad():
                    for pe, pn in zip(ema.parameters(), net.parameters()):
                        pe.mul_(0.99).add_(pn, alpha=0.01)
                    for be, bn in zip(ema.buffers(), net.buffers()):
                        be.copy_(bn)
    out = ema if ema is not None else net
    out.eval()
    return out


def adabn(net, x, rr):
    """D10: BatchNorm statistics recomputed on the test person's windows only (cumulative average, one pass)."""
    for m in net.modules():
        if isinstance(m, nn.BatchNorm1d):
            m.reset_running_stats()
            m.momentum = None
    net.train()
    with torch.no_grad():
        net(x, rr)
    net.eval()
    return net


def tensors(W, X):
    x = torch.tensor((X - X.mean((0, 2), keepdims=True)) / X.std((0, 2), keepdims=True), dtype=torch.float32)
    r = W.rr_ms.to_numpy(float)
    rr = torch.tensor((r - np.nanmean(r)) / np.nanstd(r), dtype=torch.float32)
    return x, rr


def loso_supervised(arm, W, x, rr, R, Y, Ys, q):
    """D0-D4. Y per person (mean of readings), Ys per session (mean BP of that session), q person Td / HR (beat set)."""
    preds = {}
    persons = list(Y.index)
    if arm == "D11":                                                       # L34 features (25_cardiac_timing, hr_sp5)
        import run_radar_search14 as rs
        import run_windkessel_hr as wh
        R14, X14 = rs.data()
        Y14 = R14.groupby("subject")[["sbp", "dbp"]].mean()
        td14, hr14 = X14.loc[Y14.index, "td_ms"], X14.loc[Y14.index, "hr_sp5"]
    for s in persons:
        t = time.time()
        tr = [p for p in persons if p != s]
        mu, sd = Y.loc[tr].mean(), Y.loc[tr].std()
        L = W.labelled.to_numpy() & W.person.isin(tr).to_numpy()
        yl = Ys.loc[W.session[L]].to_numpy(float)
        Xl, rl, wl = x[L], rr[L], np.ones(L.sum())
        Um = (~W.labelled.to_numpy()) | (W.person == s).to_numpy()
        U, Urr, Us = x[Um], rr[Um], W.session[Um].to_numpy()
        base = None
        if arm in ("D3", "D4"):
            S, D = C.wmap_hr_values(Y.loc[tr], q.td_ms, q.hr, q.td_ms, q.hr)
            teach = pd.DataFrame({"sbp": S, "dbp": D}, index=q.index)
        if arm == "D3":                                                    # pseudo labels: unlabelled sessions of
            P = (~W.labelled.to_numpy()) & (W.person != s).to_numpy()      # other persons, their person's teacher value
            yp = teach.loc[W.person[P]].to_numpy(float)
            Xl, rl = torch.cat([Xl, x[P]]), torch.cat([rl, rr[P]])
            yl, wl = np.vstack([yl, yp]), np.r_[wl, np.full(P.sum(), 0.5)]
        if arm == "D4":                                                    # residual of an inner-LOSO teacher
            inner = {p: np.array(C.wmap_hr_values(Y.loc[[o for o in tr if o != p]], q.td_ms, q.hr, q.td_ms[p], q.hr[p]))
                     for p in tr}
            res = pd.DataFrame({ss: Ys.loc[ss].to_numpy(float) - inner[W.person[W.session == ss].iloc[0]]
                                for ss in W.session[L].unique()}, index=["sbp", "dbp"]).T
            yl = res.loc[W.session[L]].to_numpy(float)
            mu, sd = res.mean(), res.std()
            base = teach.loc[s].to_numpy(float)
        if arm == "D11":                                                   # pulse pressure only; SBP = L34 DBP + it
            yl = (Ys.sbp - Ys.dbp).loc[W.session[L]].to_numpy(float)[:, None]
            pp = Y.loc[tr].sbp - Y.loc[tr].dbp
            mu, sd = pd.Series([pp.mean()]), pd.Series([pp.std()])
            Dw = wh.predict(Y14.drop(s), td14, hr14, s)[1]
        yt = torch.tensor((yl - mu.to_numpy()) / sd.to_numpy(), dtype=torch.float32)
        wt = torch.tensor(wl, dtype=torch.float32)
        T = (W.person == s).to_numpy()
        ex = None
        ok = W.ok.fillna(False).to_numpy(bool) & W.td_ms.notna().to_numpy() & W.lvet_ms.notna().to_numpy()
        if arm == "D8":                                                    # DSP timing of every gated window
            v = W[["td_ms", "lvet_ms", "rr_ms"]].to_numpy(float)
            v = (v - v[ok].mean(0)) / v[ok].std(0)
            ex = {"Ax": x[ok], "Arr": rr[ok], "At": torch.tensor(v[ok], dtype=torch.float32)}
        if arm == "D9":                                                    # Windkessel ratio of every gated window
            tau = float(np.median(-q.td_ms[tr] / np.log(Y.loc[tr].dbp / Y.loc[tr].sbp)))
            ex = {"Px": x[ok], "Prr": rr[ok], "Pr": torch.tensor(np.exp(-W.td_ms.to_numpy(float)[ok] / tau), dtype=torch.float32),
                  "mu": torch.tensor(mu.to_numpy(), dtype=torch.float32), "sd": torch.tensor(sd.to_numpy(), dtype=torch.float32)}
        ps = []
        for seed in range(SEEDS):
            net = fit(arm, Xl, rl, yt, wt, U, Urr, Us, seed, ex)
            if arm == "D10":
                net = adabn(net, x[T], rr[T])
            with torch.no_grad():
                ps.append(np.median(net(x[T], rr[T])[:, :yt.shape[1]].numpy(), 0) * sd.to_numpy() + mu.to_numpy())
        p = np.median(ps, 0)
        preds[s] = base + 0.5 * p if arm == "D4" else np.array([Dw + p[0], Dw]) if arm == "D11" else p
        print(f"  {arm} {s:12s} pred {preds[s][0]:6.1f}/{preds[s][1]:5.1f}  true {Y.loc[s, 'sbp']:5.1f}/{Y.loc[s, 'dbp']:5.1f}"
              f"  {time.time() - t:.0f}s", flush=True)
    return pd.DataFrame(preds, index=["sbp", "dbp"]).T


def pretrain(arm, W, x, rr, seed):
    """D5: masked reconstruction + RR (every window, no BP). D6: DSP Td / LVET of the ok windows (no BP)."""
    torch.manual_seed(seed)
    g = np.random.default_rng(seed)
    if arm == "D5":
        net = Net(n_out=1, recon=True)
        idx, tgt = np.arange(len(x)), rr[:, None]
    else:
        net = Net(n_out=2)
        ok = W.ok.fillna(False).to_numpy(bool) & W.td_ms.notna().to_numpy()
        idx = np.flatnonzero(ok)
        v = W[["td_ms", "lvet_ms"]].to_numpy(float)
        mu, sd = v[ok].mean(0), v[ok].std(0)
        tgt = torch.tensor((v - mu) / sd, dtype=torch.float32)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD)
    for ep in range(EPOCHS):
        net.train()
        for b in np.array_split(g.permutation(idx), max(1, len(idx) // BATCH)):
            if arm == "D5":
                xb = x[b].clone()
                m = torch.zeros(len(b), 150, dtype=torch.bool)
                for i in range(len(b)):
                    for c0 in g.choice(15, 4, replace=False):              # 4 chunks of 10 samples ~ 27 %
                        m[i, c0 * 10:(c0 + 1) * 10] = True
                xb[m[:, None, :].expand_as(xb)] = 0
                y, rec = net(xb, torch.zeros(len(b)))
                loss = ((rec - x[b]) ** 2)[m[:, None, :].expand_as(xb)].mean() + ((y - tgt[b]) ** 2).mean()
            else:
                loss = ((net(augment(x[b], g), torch.zeros(len(b))) - tgt[b]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        if arm == "D5":
            return net.enc(x)[0].numpy()
        return net(x, torch.zeros(len(x))).numpy() * sd + mu


def run_d5(W, x, rr, Y):
    Z = np.median([pretrain("D5", W, x, rr, s) for s in range(SEEDS)], 0)  # embedding per window (median of seeds)
    E = pd.DataFrame(Z).assign(person=W.person.to_numpy()).groupby("person").mean()
    preds = {}
    for s in Y.index:
        tr = [p for p in Y.index if p != s]
        mu, sd = E.loc[tr].mean(), E.loc[tr].std() + 1e-9
        A = ((E.loc[tr] - mu) / sd).to_numpy()
        b = ((E.loc[s] - mu) / sd).to_numpy()
        p = []
        for t in ("sbp", "dbp"):
            yy = Y.loc[tr, t].to_numpy()
            coef = np.linalg.solve(A.T @ A + 10 * np.eye(A.shape[1]), A.T @ (yy - yy.mean()))
            p.append(yy.mean() + b @ coef)
        preds[s] = p
    return pd.DataFrame(preds, index=["sbp", "dbp"]).T


def run_d6(W, x, rr, Y):
    V = np.median([pretrain("D6", W, x, rr, s) for s in range(SEEDS)], 0)
    W = W.assign(td_net=V[:, 0], lvet_net=V[:, 1])
    td = W.groupby("person").td_net.median()
    hr = 60e3 / W.groupby("person").rr_ms.median()
    preds = {}
    for s in Y.index:
        tr = [p for p in Y.index if p != s]
        preds[s] = C.wmap_hr_values(Y.loc[tr], td, hr, td[s], hr[s])
    W[["session", "person", "t0", "td_ms", "td_net", "lvet_ms", "lvet_net", "ok"]].to_csv(OUT / "d6_windows.csv", index=False)
    return pd.DataFrame(preds, index=["sbp", "dbp"]).T


def perm(arm: str, k0: int, k1: int):
    """permutations k0..k1-1 of the subject labels (each person gets another person's readings, sessions follow), the
    whole arm rerun as is -> dl/perm_<arm>_<k>.csv (mean MAE); p = share of the null <= the real MAE."""
    torch.set_num_threads(3)
    R0 = C.label_table()
    W, X = C.windows()
    keep = W.rr_ms.notna().to_numpy()
    W, X = W[keep].reset_index(drop=True), X[keep]
    x3, rr = tensors(W, X)                                                 # [env_hf, env_lf, disp]
    x = x3[:, :2]
    q = C.session_quantities(W)
    persons = sorted(R0.subject.unique())
    if arm in ("REF", "D6"):                                               # no label enters their Td: fixed, only the
        if arm == "D6":                                                    # labels move
            V = pd.read_csv(OUT / "d6_windows.csv")
            td = V.groupby("person").td_net.median()
        else:
            td = q.td_ms
        hr = q.hr if arm == "REF" else 60e3 / W.groupby("person").rr_ms.median()
    for k in range(k0, k1):
        f = OUT / f"perm_{arm}_{k}.csv"
        if f.exists():
            continue
        g = np.random.default_rng(1000 + k)
        to = dict(zip(persons, g.permutation(persons)))                    # person p is scored on readings of to[p]
        R = pd.concat([R0[R0.subject == to[p]].assign(subject=p, session=lambda d, p=p: d.session + "->" + p)
                       for p in persons], ignore_index=True)
        src = {p: R0[R0.subject == to[p]] for p in persons}
        Ys = pd.DataFrame({s: src[W.person[W.session == s].iloc[0]][["sbp", "dbp"]].mean()
                           for s in W.session[W.labelled].unique()}).T     # a session's label = its new person's mean
        Y = R.groupby("subject")[["sbp", "dbp"]].mean()
        if arm in ("REF", "D6"):
            P = pd.DataFrame({s: C.wmap_hr_values(Y.drop(s), td, hr, td[s], hr[s]) for s in persons}, index=["sbp", "dbp"]).T
        else:
            P = run_d5(W, x, rr, Y) if arm == "D5" else loso_supervised(arm, W, x, rr, R, Y, Ys, q)
        E = C.score(R, P)
        pd.DataFrame([{"k": k, "sbp": E.sbp.mean(), "dbp": E.dbp.mean()}]).to_csv(f, index=False)


def permsum():
    """dl/perm_summary.csv: per arm with permutations, the real MAE (unrounded) and p = share of the null <= it."""
    R = C.label_table()
    rows = []
    for arm in pd.read_csv(OUT / "summary.csv").arm:
        N = [pd.read_csv(f) for f in [*OUT.glob(f"perm_{arm}.csv"), *OUT.glob(f"perm_{arm}_*.csv")]]
        if not N:
            continue
        N = pd.concat(N).drop_duplicates("k")
        N.sort_values("k").to_csv(OUT / f"perm_{arm}.csv", index=False)          # one file per arm (the per-k files
        for f in OUT.glob(f"perm_{arm}_*.csv"):                                  # only serve resuming)
            f.unlink()
        E = C.score(R, pd.read_csv(OUT / f"{arm}.csv", index_col=0))
        rows.append({"arm": arm, "n_perm": len(N), "sbp": E.sbp.mean(), "dbp": E.dbp.mean(),
                     "p_sbp": float((N.sbp <= E.sbp.mean()).mean()), "p_dbp": float((N.dbp <= E.dbp.mean()).mean())})
    D = pd.DataFrame(rows)
    D.to_csv(OUT / "perm_summary.csv", index=False)
    print(D.round(3).to_string(index=False))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["perm"]:
        return perm(argv[1], int(argv[2]), int(argv[3]))
    if argv[:1] == ["permsum"]:
        return permsum()
    arms = argv or ["REF", "D0", "D1", "D2", "D3", "D4", "D5", "D6"]
    OUT.mkdir(parents=True, exist_ok=True)
    R = C.label_table()
    R["person"] = R.subject
    W, X = C.windows()
    keep = W.rr_ms.notna().to_numpy()
    W, X = W[keep].reset_index(drop=True), X[keep]
    x3, rr = tensors(W, X)                                                 # [env_hf, env_lf, disp]
    x = x3[:, :2]
    Y = R.groupby("subject")[["sbp", "dbp"]].mean()
    Ys = R.groupby("session")[["sbp", "dbp"]].mean()
    q = C.session_quantities(W)
    B = C.score(R, C.median_baseline(R))
    rows = []
    for arm in arms:
        t = time.time()
        if arm == "REF":                                                   # W-map-hr on the beat-set Td / HR
            P = pd.DataFrame({s: C.wmap_hr_values(Y.drop(s), q.td_ms, q.hr, q.td_ms[s], q.hr[s]) for s in Y.index},
                             index=["sbp", "dbp"]).T
        elif arm == "D5":
            P = run_d5(W, x, rr, Y)
        elif arm == "D6":
            P = run_d6(W, x, rr, Y)
        elif arm == "E1":                                                  # mean of L34 / L37 and D0
            import run_radar_search14 as rs
            import run_windkessel_hr as wh
            R14, X14 = rs.data()
            Y14 = R14.groupby("subject")[["sbp", "dbp"]].mean()
            td, hr = X14.loc[Y14.index, "td_ms"], X14.loc[Y14.index, "hr_sp5"]
            D0 = pd.read_csv(OUT / "D0.csv", index_col=0)
            P = {}
            for s in Y14.index:
                _, Dw = wh.predict(Y14.drop(s), td, hr, s)
                Sw = Dw + float((Y14.drop(s).sbp - Y14.drop(s).dbp).median())
                P[s] = ((Sw + D0.loc[s, "sbp"]) / 2, (Dw + D0.loc[s, "dbp"]) / 2)
            P = pd.DataFrame(P, index=["sbp", "dbp"]).T
        else:
            P = loso_supervised(arm, W, x3 if arm == "D12" else x, rr, R, Y, Ys, q)
        P.to_csv(OUT / f"{arm}.csv")
        rows.append(C.summary(arm, C.score(R, P), B) | {"minutes": round((time.time() - t) / 60, 1)})
        print(rows[-1], flush=True)
    S = pd.DataFrame(rows)
    f = OUT / "summary.csv"
    if f.exists():
        S = pd.concat([pd.read_csv(f)[lambda d: ~d.arm.isin(S.arm)], S], ignore_index=True)
    S.to_csv(f, index=False)
    print(S.to_string(index=False))


if __name__ == "__main__":
    main()
