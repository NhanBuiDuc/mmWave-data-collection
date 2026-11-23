"""Feature round 12: a fixed DBP ensemble (no selection): the mean of two radar DBP predictors built on different
signal blocks, nearest subject on the beamshape bf features and P1 on rdm4best (best beam), against each alone and
the no-radar median; leave one subject out over the 7 labelled subjects and the exact subject permutation (5039) of
the ensemble (both blocks swapped together, subject-mean rows)."""
import torch  # noqa: F401  (before numpy on this PC)
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from radarpipe.bpfeat import bench, experiments as E

sys.path.insert(0, str(Path(__file__).parent))
from run_round11_beamrdm import blocks  # noqa: E402

STUDY = Path("results/bpstudy/study7")
OUT = Path("results/bpfeat/17_dbp_ensemble")


def table():
    Rs, cols = bench.reading_table(STUDY, None, None, extra=blocks())
    D = pd.read_csv("results/bpfeat/13_round7_mf/features_beamshape.csv")
    Rn, coln = bench.reading_table(STUDY, E.reading_features(D, E.readings_table()), 45.0)
    R = Rs.merge(Rn[["session", "reading_id"] + coln["bf"]], on=["session", "reading_id"], how="left")
    cols["bf"] = coln["bf"]
    return R, cols


def loso(R, f, t="dbp"):
    per = {}
    for s in sorted(R.subject.unique()):
        tr, te = R[R.subject != s], R[R.subject == s]
        per[s] = float(np.mean(np.abs(f(tr, te, t) - te[t].to_numpy(float))))
    return float(np.mean(list(per.values()))), per


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    R, cols = table()
    R[cols["bf"]] = R.groupby("subject")[cols["bf"]].transform("mean")        # subject-mean bf rows (permutable)
    F = bench.free_candidates(cols)
    nn, p1 = F["nearest subject[bf] k=1"], F["median + 1 ridge resid[rdm4best] a=1000"]
    C = {"median (subjects)": F["median (subjects)"], "nearest subject[bf beamshape] k=1": nn,
         "P1[rdm4best]": p1, "P1[rdm4]": F["median + 1 ridge resid[rdm4] a=1000"],
         "ENS mean(nearest bf, P1 rdm4best)": lambda tr, te, t: 0.5 * (nn(tr, te, t) + p1(tr, te, t))}
    rows = []
    for n, f in C.items():
        m, per = loso(R, f)
        rows.append({"method": n, "dbp_loso_mae": m, **{f"s_{s}": v for s, v in per.items()}})
    T = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(T.round(2).to_string(index=False), flush=True)
    subjects = sorted(R.subject.unique())
    feats = cols["bf"] + cols["rdm4best"]
    S = R.groupby("subject")[feats].first()
    f = C["ENS mean(nearest bf, P1 rdm4best)"]
    real = T.loc[T.method.str.startswith("ENS"), "dbp_loso_mae"].iloc[0]
    null = []
    for p in itertools.permutations(subjects):
        if p != tuple(subjects):
            Rp = R.copy()
            Rp[feats] = S.loc[[dict(zip(subjects, p))[s] for s in R.subject]].to_numpy()
            null.append(loso(Rp, f)[0])
    null = np.array(null)
    T.loc[T.method.str.startswith("ENS"), "perm_p"] = float((np.sum(null <= real) + 1) / (len(null) + 1))
    T.loc[T.method.str.startswith("ENS"), "perm_null_median"] = float(np.median(null))
    T.to_csv(OUT / "loso7_dbp.csv", index=False)
    print(T[["method", "dbp_loso_mae", "perm_p", "perm_null_median"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
