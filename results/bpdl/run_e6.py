"""E6 (ERLANGEN_PLAN.md 2d, written before running): the run_dl CNN taught the ICG LVET of the Erlangen windows (its
own targets, no BP), then used as an LVET meter on our radar windows.
    E6a 5 folds by person on Erlangen: held-out r / MAE of the network LVET against the ICG LVET (DSP: r 0.45)
    E6b network trained on all 30 people -> LVET of every window of our beat set; Td_net = RR - LVET_net, person median
        over all its windows, HR = 60000 / median RR; W-map-hr LOSO -> DBP, SBP = DBP + training median PP; 1000
        permutations of the labels (Td_net, HR fixed)
python results/bpdl/run_e6.py -> results/bpdl/erlangen/e6a.csv, e6b.csv, e6_windows.csv"""
import torch
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import common as C  # noqa: E402
import run_dl as D  # noqa: E402
import run_erlangen_dl as ED  # noqa: E402

OUT = Path("results/bpdl/erlangen")
N_PERM = 1000
torch.set_num_threads(3)                                                   # shares the PC with E4a and the T1 permutations


def lvet_targets(We: pd.DataFrame) -> np.ndarray:
    R = pd.read_csv(OUT / "ref_windows.csv")[["record", "t0_s", "tfm_LVET"]]
    return We[["record", "t0_s"]].merge(R, on=["record", "t0_s"], how="left").tfm_LVET.to_numpy(float)


def train(x, rr, y, seed):
    yt = torch.tensor(((y - y.mean()) / y.std())[:, None], dtype=torch.float32)
    return D.fit("D0", x, rr, yt, torch.ones(len(y)), None, None, None, seed), y.mean(), y.std()


def predict(models, x, rr) -> np.ndarray:
    with torch.no_grad():
        return np.median([net(x, rr)[:, 0].numpy() * sd + mu for net, mu, sd in models], 0)


def main():
    We, Xe = ED.erl_windows()
    xe, re_ = D.tensors(We, Xe)
    lv = lvet_targets(We)
    ok = np.isfinite(lv)
    persons = sorted(We.subject[ok].unique())
    fold = {p: i % 5 for i, p in enumerate(persons)}
    f = We.subject.map(fold).to_numpy()
    pred = np.full(len(We), np.nan)
    for k in range(5):
        tr, te = ok & (f != k), ok & (f == k)
        models = [train(xe[tr], re_[tr], lv[tr], seed) for seed in range(D.SEEDS)]
        pred[te] = predict(models, xe[te], re_[te])
        print(f"fold {k}: r {np.corrcoef(pred[te], lv[te])[0, 1]:.2f}", flush=True)
    dsp = pd.read_csv(OUT / "radar_windows.csv")[["record", "t0_s", "lvet_ms"]]
    d = We[["record", "t0_s"]].merge(dsp, on=["record", "t0_s"], how="left").lvet_ms.to_numpy(float)
    m = ok & np.isfinite(d)
    A = pd.DataFrame([{"what": "network (held-out people)", "windows": int(ok.sum()), "r": np.corrcoef(pred[ok], lv[ok])[0, 1],
                       "mae_ms": np.nanmean(np.abs(pred[ok] - lv[ok])),
                       "r_between": pd.DataFrame({"p": pred[ok], "t": lv[ok], "s": We.subject[ok]}).groupby("s").median().corr().iloc[0, 1]},
                      {"what": "DSP (same windows)", "windows": int(m.sum()), "r": np.corrcoef(d[m], lv[m])[0, 1],
                       "mae_ms": np.mean(np.abs(d[m] - lv[m])),
                       "r_between": pd.DataFrame({"p": d[m], "t": lv[m], "s": We.subject[m]}).groupby("s").median().corr().iloc[0, 1]}])
    A.to_csv(OUT / "e6a.csv", index=False)
    print(A.round(3).to_string(index=False), flush=True)

    models = [train(xe[ok], re_[ok], lv[ok], seed) for seed in range(D.SEEDS)]
    R = C.label_table()
    W, X = C.windows()
    keep = W.rr_ms.notna().to_numpy()
    W, X = W[keep].reset_index(drop=True), X[keep]
    x3, rr = D.tensors(W, X)
    W["lvet_net"] = predict(models, x3[:, :2], rr)
    W["td_net"] = W.rr_ms - W.lvet_net
    W[["session", "person", "labelled", "t0", "rr_ms", "lvet_ms", "lvet_net", "td_net"]].to_csv(OUT / "e6_windows.csv", index=False)
    L = W[W.labelled]
    td = L.groupby("person").td_net.median()
    hr = 60e3 / L.groupby("person").rr_ms.median()
    Y = R.groupby("subject")[["sbp", "dbp"]].mean()

    def run(R):
        Y = R.groupby("subject")[["sbp", "dbp"]].mean()
        P = {}
        for s in Y.index:
            Yt = Y.drop(s)
            _, Dw = C.wmap_hr_values(Yt, td, hr, td[s], hr[s])
            P[s] = (Dw + float((Yt.sbp - Yt.dbp).median()), Dw)
        return C.score(R, pd.DataFrame(P, index=["sbp", "dbp"]).T)
    E = run(R)
    B = C.score(R, C.median_baseline(R))
    g = np.random.default_rng(0)
    ps = list(Y.index)
    null = []
    for _ in range(N_PERM):
        to = dict(zip(ps, g.permutation(ps)))
        Rp = pd.concat([R[R.subject == to[p]].assign(subject=p) for p in ps], ignore_index=True)
        En = run(Rp)
        null.append((En.sbp.mean(), En.dbp.mean()))
    null = np.array(null)
    S = pd.DataFrame([C.summary("E6b", E, B) | {"p_sbp": (1 + (null[:, 0] <= E.sbp.mean()).sum()) / (1 + N_PERM),
                                                "p_dbp": (1 + (null[:, 1] <= E.dbp.mean()).sum()) / (1 + N_PERM),
                                                "lvet_net_vs_dsp_r": L.lvet_net.corr(L.lvet_ms),
                                                "td_net_median_ms": td.median()}])
    S.to_csv(OUT / "e6b.csv", index=False)
    print(S.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
