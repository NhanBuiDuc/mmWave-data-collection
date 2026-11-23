"""BP round 13 on the 7 labelled subjects (leave one subject out, development set):
    SBP  mean of the gated heart-rate line (hr TS gated) and ridge on the beamshape bf features: two different
         information sources (rate vs beat shape)
    DBP  P1 (median + 1 x ridge on the residuals) on rdm4best + beamshape bf together, alpha 100 / 1000
Fixed rules, no per-fold selection; exact subject permutation (5039) of the best new SBP and DBP members, the bf rows
as subject means so every block can be swapped as a unit."""
import torch  # noqa: F401  (before numpy on this PC)
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from radarpipe.bpfeat import bench, experiments as E
from radarpipe.bpfeat.session_hr import session_hr

sys.path.insert(0, str(Path(__file__).parent))
from run_round5_hr import hr_ts  # noqa: E402
from run_round12_ens import table  # noqa: E402

OUT = Path("results/bpfeat/18_round13")
NAME = {"manh": "Manh", "jeff": "Jeff", "thien": "phuoc_thien", "farchan": "Farchan", "leon": "Leon", "tin": "Tin", "yingli": "YingLi"}


def loso(R, f, t):
    per = {}
    for s in sorted(R.subject.unique()):
        tr, te = R[R.subject != s], R[R.subject == s]
        per[s] = float(np.mean(np.abs(f(tr, te, t) - te[t].to_numpy(float))))
    return float(np.mean(list(per.values()))), per


def permutation(R, f, t, feats):
    subjects = sorted(R.subject.unique())
    real = loso(R, f, t)[0]
    S = R.groupby("subject")[feats].first()
    null = []
    for p in itertools.permutations(subjects):
        if p != tuple(subjects):
            Rp = R.copy()
            Rp[feats] = S.loc[[dict(zip(subjects, p))[s] for s in R.subject]].to_numpy()
            null.append(loso(Rp, f, t)[0])
    null = np.array(null)
    return real, float((np.sum(null <= real) + 1) / (len(null) + 1)), float(np.median(null))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    R, cols = table()
    R[cols["bf"]] = R.groupby("subject")[cols["bf"]].transform("mean")
    H = {NAME[p]: session_hr(f) for f, p in E.LABELLED}
    for k, src in (("hrq_bpm", "bpm"), ("hrq_conf", "confidence"), ("hrq_iqr", "bpm_iqr")):
        R[k] = R.subject.map(lambda s: H[s][src])
    cols["rdm4best+bf"] = cols["rdm4best"] + cols["bf"]
    F = bench.free_candidates(cols)
    hr, rbf = hr_ts(gated=True), F["ridge[bf] a=1000"]
    C = {"sbp": {"median (subjects)": F["median (subjects)"], "hr TS gated": hr, "ridge[bf beamshape] a=1000": rbf,
                 "ENS mean(hr TS gated, ridge bf)": lambda tr, te, t: 0.5 * (hr(tr, te, t) + rbf(tr, te, t))},
         "dbp": {"median (subjects)": F["median (subjects)"], "P1[rdm4best] a=1000": F["median + 1 ridge resid[rdm4best] a=1000"],
                 "P1[rdm4best+bf] a=1000": F["median + 1 ridge resid[rdm4best+bf] a=1000"],
                 "P1[rdm4best+bf] a=100": F["median + 1 ridge resid[rdm4best+bf] a=100"],
                 "P1[bf] a=1000": F["median + 1 ridge resid[bf] a=1000"]}}
    rows = []
    for t, cands in C.items():
        for n, f in cands.items():
            m, per = loso(R, f, t)
            rows.append({"target": t, "method": n, "loso_mae": m, **{f"s_{s}": v for s, v in per.items()}})
    T = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    print(T.round(2).to_string(index=False), flush=True)
    for t, n, feats in (("sbp", "ENS mean(hr TS gated, ridge bf)", ["hrq_bpm", "hrq_conf", "hrq_iqr"] + cols["bf"]),
                        ("dbp", "P1[rdm4best+bf] a=1000", cols["rdm4best+bf"])):
        real, p, nm = permutation(R, C[t][n], t, feats)
        T.loc[(T.target == t) & (T.method == n), ["perm_p", "perm_null_median"]] = [p, nm]
        print(t, n, "perm p", round(p, 4), "null median", round(nm, 2), flush=True)
    T.to_csv(OUT / "loso7.csv", index=False)


if __name__ == "__main__":
    main()
