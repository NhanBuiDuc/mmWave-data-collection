"""Evaluation of PREREG_tin_yingli.md: fit on the 5 earlier subjects only, apply once to Tin and to YingLi; then leave
one subject out over all 7 with the exact subject-permutation test of P2 (7! - 1 = 5039 permutations)."""
import torch  # noqa: F401  (before numpy on this PC)
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from radarpipe.bpfeat import bench

STUDY = Path("results/bpstudy/study7")
OUT = Path("results/bpfeat/11_prereg_tin_yingli")
TESTS = ("Tin", "YingLi")
FREE = {"P2 pp route[rdm4] a=100 k=1": "pp route[rdm4] a=100 k=1", "P1 median + 1 ridge resid[rdm4] a=1000":
        "median + 1 ridge resid[rdm4] a=1000", "median (subjects)": "median (subjects)", "mean (readings)": "mean (readings)"}
CAL = {"carry forward (no radar)": "carry forward (no radar)", "first + 0.5 ridgeΔ[physmc] a=1000": "first + 0.5 ridgeΔ[physmc] a=1000"}


def blind(R, cols, Rn, coln):
    rows = []
    R5 = R[~R.subject.isin(TESTS)]
    F = bench.free_candidates(cols)
    K = bench.cal_candidates(coln)
    R5n = Rn[~Rn.subject.isin(TESTS)]
    for s in TESTS:
        L, Ln = R[R.subject == s].sort_values("reading_id"), Rn[Rn.subject == s].sort_values("reading_id")
        for label, n in FREE.items():
            out = {"test": s, "protocol": "free", "method": label}
            for t in ("sbp", "dbp"):
                p, y = F[n](R5, L, t), L[t].to_numpy(float)
                out |= {f"{t}_pred": np.round(p, 1).tolist(), f"{t}_true": y.tolist(), f"{t}_mae": float(np.mean(np.abs(p - y)))}
            rows.append(out)
        for label, n in CAL.items():
            out = {"test": s, "protocol": "cal", "method": label}
            for t in ("sbp", "dbp"):
                p, y = K[n](R5n, Ln, t), Ln[t].to_numpy(float)[1:]
                out |= {f"{t}_pred": np.round(p, 1).tolist(), f"{t}_true": y.tolist(), f"{t}_mae": float(np.mean(np.abs(p - y)))}
            rows.append(out)
    return pd.DataFrame(rows)


def loso(R, f, t):
    per, errs = {}, []
    for s in sorted(R.subject.unique()):
        tr, te = R[R.subject != s], R[R.subject == s]
        e = np.abs(f(tr, te, t) - te[t].to_numpy(float))
        per[s], errs = float(e.mean()), errs + list(e)
    return per, np.array(errs)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    bf = pd.read_csv("results/bpfeat/06_association/reading_features.csv")
    R, cols = bench.reading_table(STUDY, None, None)                       # whole-session features
    Rn, coln = bench.reading_table(STUDY, bf, 45.0)                        # near-reading features (calibrated)
    B = blind(R, cols, Rn, coln)
    B["pass"] = (B.sbp_mae <= 5) & (B.dbp_mae <= 5)
    B.to_csv(OUT / "blind.csv", index=False)
    pd.set_option("display.width", 250)
    print("=== blind test (train: 5 earlier subjects)")
    print(B[["test", "protocol", "method", "sbp_mae", "dbp_mae", "pass", "sbp_pred", "sbp_true", "dbp_pred", "dbp_true"]].round(2).to_string(index=False))
    free = B[B.protocol == "free"]
    pooled = free.assign(se=free.dbp_mae).groupby("method")[["sbp_mae", "dbp_mae"]].mean()
    print("pooled over the 2 blind subjects (2 readings each):"); print(pooled.round(2).to_string())
    # leave one subject out over 7 + exact permutation of the radar rows between subjects
    F = bench.free_candidates(cols)
    subjects = sorted(R.subject.unique())
    feats = sum(cols.values(), [])
    S = R.groupby("subject")[feats].first()
    rows = []
    for label in ("P2 pp route[rdm4] a=100 k=1", "P1 median + 1 ridge resid[rdm4] a=1000", "median (subjects)", "mean (readings)"):
        f = F[FREE[label]]
        for t in ("sbp", "dbp"):
            per, e = loso(R, f, t)
            real = float(np.mean(list(per.values())))
            row = {"method": label, "target": t, "loso_mae": real, **{f"subj_{s}": v for s, v in per.items()}}
            if label.startswith("P2") and t == "dbp":
                null = []
                for p in itertools.permutations(subjects):
                    if p != tuple(subjects):
                        Rp = R.copy()
                        Rp[feats] = S.loc[[dict(zip(subjects, p))[s] for s in R.subject]].to_numpy()
                        null.append(np.mean(list(loso(Rp, f, t)[0].values())))
                null = np.array(null)
                row |= {"perm_p": float((np.sum(null <= real) + 1) / (len(null) + 1)), "perm_null_median": float(np.median(null)),
                        "perm_n": len(null)}
                pd.DataFrame({"null_mae": null}).to_csv(OUT / "perm_null_p2_dbp.csv", index=False)
            rows.append(row)
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "loso7.csv", index=False)
    print("\n=== leave one subject out over 7")
    print(T.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
