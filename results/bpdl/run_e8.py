"""ERLANGEN_PLAN.md 2f (written before running).
    E6c  the frozen ICG-LVET CNNs (blind/lvet_*.pt = E6b's) with BatchNorm statistics recomputed on every window of our
         beat set (AdaBN, no BP) -> Td_net -> W-map-hr DBP, SBP = DBP + training median PP; 1000 label permutations
    E8a  the run_dl CNN taught the ICG stroke volume (tfm_param SV) of the Erlangen windows; 5 folds by person:
         held-out r (windows, between people) against the ICG SV
    E8b  trained on all Erlangen windows -> SV_net of our windows (person median over its labelled windows);
         PP = k SV_net, k = median PP / SV_net of the training persons; SBP = L34 DBP + PP; 1000 label permutations
python results/bpdl/run_e8.py -> results/bpdl/erlangen/e6c.csv, e8a.csv, e8b.csv"""
import torch
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import blind_dl as BL  # noqa: E402
import common as C  # noqa: E402
import run_dl as D  # noqa: E402
import run_e6 as E6  # noqa: E402
import run_e7 as E7  # noqa: E402
import run_erlangen_dl as ED  # noqa: E402
import run_radar_search14 as rs  # noqa: E402

OUT = Path("results/bpdl/erlangen")
N_PERM = 1000
torch.set_num_threads(6)


def perm_p(run, R, real: float, col: str) -> float:
    g = np.random.default_rng(0)
    ps = sorted(R.subject.unique())
    null = []
    for _ in range(N_PERM):
        to = dict(zip(ps, g.permutation(ps)))
        null.append(run(pd.concat([R[R.subject == to[p]].assign(subject=p) for p in ps], ignore_index=True))[col].mean())
    return float((1 + (np.array(null) <= real).sum()) / (1 + N_PERM))


def e6c(R, W, x, rr):
    F = json.loads((BL.OUT / "fit.json").read_text(encoding="utf-8"))
    nets = [D.adabn(BL.load(f"lvet_{s}"), x, rr) for s in BL.SEEDS]
    with torch.no_grad():
        lv = np.median([n(x, rr)[:, 0].numpy() * F["lvet_sd"] + F["lvet_mu"] for n in nets], 0)
    L = W.labelled.to_numpy()
    Wl = W[L].assign(td=W.rr_ms[L] - lv[L])
    td, hr = Wl.groupby("person").td.median(), 60e3 / Wl.groupby("person").rr_ms.median()

    def run(R):
        Y = R.groupby("subject")[["sbp", "dbp"]].mean()
        P = {}
        for s in Y.index:
            _, Dw = C.wmap_hr_values(Y.drop(s), td, hr, td[s], hr[s])
            P[s] = (Dw + float((Y.drop(s).sbp - Y.drop(s).dbp).median()), Dw)
        return C.score(R, pd.DataFrame(P, index=["sbp", "dbp"]).T)
    E = run(R)
    B = C.score(R, C.median_baseline(R))
    old = pd.read_csv(OUT / "e6_windows.csv").lvet_net.to_numpy()
    S = pd.DataFrame([C.summary("E6c", E, B) | {"p_sbp": perm_p(run, R, E.sbp.mean(), "sbp"),
                                                "p_dbp": perm_p(run, R, E.dbp.mean(), "dbp"),
                                                "r_lvet_vs_e6b": float(np.corrcoef(lv, old)[0, 1]),
                                                "shift_ms": float(np.median(lv - old))}])
    S.to_csv(OUT / "e6c.csv", index=False)
    print(S.round(3).to_string(index=False), flush=True)


def sv_targets(We: pd.DataFrame) -> np.ndarray:
    R = pd.read_csv(OUT / "ref_windows.csv")[["record", "t0_s", "tfm_SV"]]
    return We[["record", "t0_s"]].merge(R, on=["record", "t0_s"], how="left").tfm_SV.to_numpy(float)


def e8(R, W, x, rr):
    We, Xe = ED.erl_windows()
    xe, re_ = D.tensors(We, Xe)
    sv = sv_targets(We)
    ok = np.isfinite(sv)
    persons = sorted(We.subject[ok].unique())
    f = We.subject.map({p: i % 5 for i, p in enumerate(persons)}).to_numpy()
    pred = np.full(len(We), np.nan)
    for k in range(5):
        tr, te = ok & (f != k), ok & (f == k)
        pred[te] = E6.predict([E6.train(xe[tr], re_[tr], sv[tr], s) for s in BL.SEEDS], xe[te], re_[te])
        print(f"E8a fold {k}: r {np.corrcoef(pred[te], sv[te])[0, 1]:.2f}", flush=True)
    P = pd.DataFrame({"p": pred[ok], "t": sv[ok], "s": We.subject[ok].to_numpy()}).groupby("s").median()
    A = pd.DataFrame([{"windows": int(ok.sum()), "r": np.corrcoef(pred[ok], sv[ok])[0, 1],
                       "mae_ml": float(np.mean(np.abs(pred[ok] - sv[ok]))), "r_between": P.p.corr(P.t), "people": len(P),
                       "sd_between_true": P.t.std(), "sd_between_pred": P.p.std()}])
    A.to_csv(OUT / "e8a.csv", index=False)
    print(A.round(3).to_string(index=False), flush=True)

    models = [E6.train(xe[ok], re_[ok], sv[ok], s) for s in BL.SEEDS]
    L = W.labelled.to_numpy()
    svn = pd.Series(E6.predict(models, x[L], rr[L]), index=W.person[L].to_numpy()).groupby(level=0).median()
    R14, X14 = rs.data()
    persons = sorted(R14.subject.unique())
    t34, h34 = X14.loc[persons, "td_ms"], X14.loc[persons, "hr_sp5"]

    def run(R):
        Y = R.groupby("subject")[["sbp", "dbp"]].mean()
        Dl = E7.dbp(R, t34, h34)
        P = {}
        for s in Y.index:
            Yt = Y.drop(s)
            k = float(((Yt.sbp - Yt.dbp) / svn[Yt.index]).median())
            P[s] = (Dl[s] + k * svn[s], Dl[s])
        return C.score(R, pd.DataFrame(P, index=["sbp", "dbp"]).T)
    R0 = R14[["subject", "sbp", "dbp"]]
    E = run(R0)
    B = C.score(R0, C.median_baseline(R0))
    S = pd.DataFrame([C.summary("E8b", E, B) | {"p_sbp": perm_p(run, R0, E.sbp.mean(), "sbp"),
                                                "sv_net_median_ml": float(svn.median()), "sv_net_sd_ml": float(svn.std()),
                                                "r_svnet_pp": float(svn.corr(R0.groupby("subject").apply(
                                                    lambda g: (g.sbp - g.dbp).mean())))}])
    S.to_csv(OUT / "e8b.csv", index=False)
    print(S.round(3).to_string(index=False), flush=True)


def main():
    R = C.label_table()
    W, X = C.windows()
    keep = W.rr_ms.notna().to_numpy()
    W, X = W[keep].reset_index(drop=True), X[keep]
    x3, rr = D.tensors(W, X)
    x = x3[:, :2]
    e6c(R, W, x, rr)
    e8(R, W, x, rr)


if __name__ == "__main__":
    main()
