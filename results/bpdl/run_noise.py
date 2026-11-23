"""Noise handling for the radar diastolic time Td (PLAN.md N0-N3, fixed before scoring). Chosen WITHOUT blood pressure:
split-half reliability of the session Td over all 27 beat-set sessions (labelled and unlabelled), windows of the first
vs the second half of each session -> median |Td half 1 - Td half 2| (primary, lower is better) and the ICC(3,1) of
the halves between sessions. Only the variant with the lowest median |half difference| goes into W-map-hr (DBP) and
W-map-hr + median PP (SBP), with hr_sp5 as L34 / L37, once.
    N0  the window ensemble (18-35 Hz envelope, refined marks) as run_cardiac_timing, median over the gated windows
    N1  only the beats whose correlation with the window template is >= 0.5 enter the ensemble (beat SQI)
    N2  no hard gate: weighted median of every window's Td, weight periodicity x max(AC contrast, 0)
    N3  each beat through a noise2noise denoiser (1-D conv net trained to map beat k to beat k+1 of the same window,
        every session), then as N0
python results/bpdl/run_noise.py -> results/bpdl/noise/reliability.csv, sessions.csv, bp.csv"""
import torch
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from torch import nn

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parents[1] / "bpfeat"))
import common as C  # noqa: E402
import run_cardiac_timing as ct  # noqa: E402
import run_radar_search14 as rs  # noqa: E402

OUT = Path("results/bpdl/noise")
FS = C.FS_E
torch.set_num_threads(4)


def timing(E: np.ndarray, T: float, rr: float) -> dict:
    """DSP timing of a beat stack E [beat, sample] (ct.PRE_S before the mark) with the run_cardiac_timing gate."""
    if len(E) < 5:
        return {"td": np.nan, "ok": False, "w": 0.0}
    ao, ac, prom, h = ct.ao_ac(E.mean(0), FS, T)
    lv = lambda S: (lambda o, c: (c - o) * 1e3)(*ct.ao_ac(S.mean(0), FS, T)[:2])
    lvet = (ac - ao) * 1e3
    con = prom / (h - np.median(E.mean(0)) + 1e-30)
    split = abs(lv(E[0::2]) - lv(E[1::2]))
    ok = bool(len(E) >= ct.MIN_BEATS and con >= ct.MIN_CONTRAST and split <= ct.MAX_SPLIT_MS)
    return {"td": rr - lvet, "ok": ok, "con": con}


class Den(nn.Module):
    def __init__(self):
        super().__init__()
        c = lambda i, o, d: [nn.Conv1d(i, o, 9, 1, 4 * d, dilation=d), nn.GELU()]
        self.f = nn.Sequential(*c(1, 16, 1), *c(16, 16, 2), *c(16, 16, 4), *c(16, 16, 1), nn.Conv1d(16, 1, 9, 1, 4))

    def forward(self, x):
        return x + self.f(x)


def train_n2n(pairs: np.ndarray, seed: int = 0) -> Den:
    torch.manual_seed(seed)
    g = np.random.default_rng(seed)
    net = Den()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    A = torch.tensor(pairs, dtype=torch.float32)
    for ep in range(30):
        for b in np.array_split(g.permutation(len(A)), max(1, len(A) // 128)):
            i, j = (0, 1) if g.random() < 0.5 else (1, 0)                  # both directions
            loss = ((net(A[b, i:i + 1]) - A[b, j:j + 1]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()
    return net


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    W, _ = C.windows(keep_beats=True)
    W = W[W.rr_ms.notna() & W.E.notna()].reset_index(drop=True)
    pairs = np.concatenate([np.stack([E[:-1], E[1:]], 1) for E in W.E if len(E) >= 2])   # adjacent good beats
    sd = pairs.std()
    net = train_n2n(pairs / sd)
    rows = []
    for w in W.itertuples():
        E, T, rr = w.E, w.T, w.rr_ms
        n0 = timing(E, T, rr)
        n1 = timing(E[w.sqi >= 0.5], T, rr)
        with torch.no_grad():
            Ed = net(torch.tensor(E[:, None] / sd, dtype=torch.float32))[:, 0].numpy() * sd
        n3 = timing(Ed, T, rr)
        per_ok = w.periodicity >= ct.MIN_PER
        rows.append({"session": w.session, "person": w.person, "labelled": w.labelled, "t0": w.t0,
                     "N0": n0["td"], "N0_ok": n0["ok"] and per_ok, "N1": n1["td"], "N1_ok": n1["ok"] and per_ok,
                     "N3": n3["td"], "N3_ok": n3["ok"] and per_ok, "N2": n0["td"],
                     "N2_w": w.periodicity * max(n0.get("con", 0.0), 0.0) if np.isfinite(n0["td"]) else 0.0})
    D = pd.DataFrame(rows)
    D.to_csv(OUT / "windows.csv", index=False)

    def wmed(v, w):
        o = np.argsort(v)
        c = np.cumsum(w[o])
        return float(v[o][np.searchsorted(c, c[-1] / 2)]) if c[-1] > 0 else np.nan

    def session_td(g, k):
        if k == "N2":
            ok = np.isfinite(g.N2) & (g.N2_w > 0)
            return wmed(g.N2[ok].to_numpy(), g.N2_w[ok].to_numpy()) if ok.any() else np.nan
        sel = g[g[f"{k}_ok"]] if g[f"{k}_ok"].any() else g
        return float(sel[k].median())

    S, rel = [], []
    for s, g in D.groupby("session"):
        half = g.t0 <= g.t0.median()
        row = {"session": s, "person": g.person.iloc[0], "labelled": g.labelled.iloc[0]}
        for k in ("N0", "N1", "N2", "N3"):
            row |= {k: session_td(g, k), f"{k}_h1": session_td(g[half], k), f"{k}_h2": session_td(g[~half], k)}
        S.append(row)
    S = pd.DataFrame(S)
    S.to_csv(OUT / "sessions.csv", index=False)
    for k in ("N0", "N1", "N2", "N3"):
        a, b = S[f"{k}_h1"].to_numpy(), S[f"{k}_h2"].to_numpy()
        ok = np.isfinite(a) & np.isfinite(b)
        Mx = np.stack([a[ok], b[ok]], 1)
        n, kk = Mx.shape
        msr = kk * ((Mx.mean(1) - Mx.mean()) ** 2).sum() / (n - 1)
        mse = ((Mx - Mx.mean(1, keepdims=True) - Mx.mean(0) + Mx.mean()) ** 2).sum() / ((n - 1) * (kk - 1))
        rel.append({"variant": k, "sessions": int(ok.sum()), "half_diff_med_ms": float(np.median(np.abs(a - b)[ok])),
                    "icc31": float((msr - mse) / (msr + (kk - 1) * mse)), "between_sd_ms": float(np.nanstd(S[k]))})
    Rl = pd.DataFrame(rel)
    Rl.to_csv(OUT / "reliability.csv", index=False)
    print(Rl.round(3).to_string(index=False))
    best = Rl.sort_values("half_diff_med_ms").variant.iloc[0]
    print("chosen without BP:", best, flush=True)

    R, X = rs.data()                                                       # BP only now, for N0 (reference) and best
    subj = sorted(R.subject.unique())
    Y = R.groupby("subject")[["sbp", "dbp"]].mean().loc[subj]
    hr = X.loc[subj, "hr_sp5"]
    L = S[S.labelled]
    base = C.score(R, C.median_baseline(R))
    out = []
    for k in dict.fromkeys(["N0", best]):
        td = L.groupby("person")[k].mean().loc[subj]
        P = {}
        for s in subj:
            Sb, Db = C.wmap_hr_values(Y.drop(s), td, hr, td[s], hr[s])
            P[s] = (Sb, Db, Db + float((Y.drop(s).sbp - Y.drop(s).dbp).median()))
        P = pd.DataFrame(P, index=["sbp_w", "dbp", "sbp"]).T
        E = C.score(R, P[["sbp", "dbp"]])
        out.append(C.summary(f"W-map-hr Td {k}" + (" (chosen)" if k == best else " (reference)"), E, base))
    Bp = pd.DataFrame(out)
    Bp.to_csv(OUT / "bp.csv", index=False)
    print(Bp.to_string(index=False))


def perm(n: int = 1000):
    """permutation p of the variants in bp.csv: (Td, HR) shuffled together between subjects -> noise/bp_perm.csv."""
    S = pd.read_csv(OUT / "sessions.csv")
    R, X = rs.data()
    subj = sorted(R.subject.unique())
    Y = R.groupby("subject")[["sbp", "dbp"]].mean().loc[subj]
    hr0 = X.loc[subj, "hr_sp5"]
    rng = np.random.default_rng(0)
    rows = []
    for arm in pd.read_csv(OUT / "bp.csv").arm:
        k = arm.split()[2]
        td0 = S[S.labelled].groupby("person")[k].mean().loc[subj]

        def mae(td, hr):
            e = []
            for s in subj:
                Sb, Db = C.wmap_hr_values(Y.drop(s), td, hr, td[s], hr[s])
                t = R[R.subject == s]
                e.append((np.mean(np.abs(Db + float((Y.drop(s).sbp - Y.drop(s).dbp).median()) - t.sbp)),
                          np.mean(np.abs(Db - t.dbp))))
            return np.mean(e, 0)
        real = mae(td0, hr0)
        null = np.array([mae(pd.Series(td0.to_numpy()[q], index=subj), pd.Series(hr0.to_numpy()[q], index=subj))
                         for q in (rng.permutation(len(subj)) for _ in range(n))])
        rows.append({"arm": arm, "sbp": real[0], "dbp": real[1], "p_sbp": float((null[:, 0] <= real[0]).mean()),
                     "p_dbp": float((null[:, 1] <= real[1]).mean())})
    D = pd.DataFrame(rows)
    D.to_csv(OUT / "bp_perm.csv", index=False)
    print(D.round(3).to_string(index=False))


if __name__ == "__main__":
    perm() if sys.argv[1:] == ["perm"] else main()
