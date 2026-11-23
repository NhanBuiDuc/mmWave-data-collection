"""Does the radar carry subject information in the fixed methods P1 / P2 (PREREG_leon.md)? Leave-one-subject-out over
the 5 labelled subjects, whole-session features.
    1. exact subject permutation: the radar feature rows of the subjects are reassigned by every permutation of the
       5 subjects (120; BP labels stay), the LOSO MAE recomputed; p = share of permutations at least as good as the real one
    2. neighbourhood: every alpha / k / block of the same two families, the share that beats the no-radar median
    3. paired per reading: radar method vs median, sign of the absolute-error difference
"""
import torch  # noqa: F401  (before numpy on this PC)
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from radarpipe.bpfeat import bench

STUDY = Path("results/bpstudy/loso/study_leon")
OUT = Path("results/bpfeat/10_validate_pp")
METHODS = {"P2 pp route[rdm4] a=100 k=1": ("pp", "rdm4", 100.0, 1.0),
           "P1 median + 1 ridge resid[rdm4] a=1000": ("resid", "rdm4", 1000.0, 1.0)}


def make(kind, c, a, k):
    return bench._pp_route(c, a, k) if kind == "pp" else bench._resid_ridge(c, a, k)


def loso(R, f, t):
    """per-subject MAE and per-reading absolute errors."""
    per, errs = {}, []
    for s in sorted(R.subject.unique()):
        tr, te = R[R.subject != s], R[R.subject == s]
        e = np.abs(f(tr, te, t) - te[t].to_numpy(float))
        per[s] = float(e.mean())
        errs += list(e)
    return per, np.array(errs)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    R, cols = bench.reading_table(STUDY, None, None)
    subjects = sorted(R.subject.unique())
    median = lambda tr, te, t: np.full(len(te), bench._subject_median(tr, t))
    base = {t: loso(R, median, t) for t in ("sbp", "dbp")}
    rows, perm_rows = [], []
    feats = sum(cols.values(), [])
    for name, (kind, block, a, k) in METHODS.items():
        f = make(kind, cols[block], a, k)
        for t in ("sbp", "dbp"):
            per, e = loso(R, f, t)
            real = np.mean(list(per.values()))
            # 1. exact subject permutation of the radar rows (session-level features: one row per subject)
            S = R.groupby("subject")[feats].first()
            null = []
            for p in itertools.permutations(subjects):
                if p == tuple(subjects):
                    continue
                Rp = R.copy()
                Rp[feats] = S.loc[[dict(zip(subjects, p))[s] for s in R.subject]].to_numpy()
                null.append(np.mean(list(loso(Rp, f, t)[0].values())))
            null = np.array(null)
            pval = float((np.sum(null <= real) + 1) / (len(null) + 1))
            # 3. paired per reading against the median
            d = base[t][1] - e                                                # > 0: radar better on that reading
            rows.append({"method": name, "target": t, "loso_mae": real, "median_mae": np.mean(list(base[t][0].values())),
                         "perm_p": pval, "perm_null_median": float(np.median(null)), "perm_null_min": float(null.min()),
                         "readings_better": int((d > 1e-9).sum()), "readings_worse": int((d < -1e-9).sum()),
                         "readings_tied": int((np.abs(d) <= 1e-9).sum()), **{f"subj_{s}": v for s, v in per.items()}})
            perm_rows += [{"method": name, "target": t, "null_mae": v} for v in null]
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "permutation_paired.csv", index=False)
    pd.DataFrame(perm_rows).to_csv(OUT / "permutation_null.csv", index=False)
    # 2. neighbourhood of the two families
    nb = []
    for kind in ("pp", "resid"):
        for block in ("rdm4", "rdm4mov", "all", "circ", "phys", "physmc", "ampm"):
            for a in (10.0, 100.0, 1000.0, 10000.0):
                for k in (0.5, 1.0):
                    f = make(kind, feats if block == "all" else cols[block], a, k)
                    v = {t: np.mean(list(loso(R, f, t)[0].values())) for t in ("sbp", "dbp")}
                    nb.append({"family": kind, "block": block, "alpha": a, "k": k, **v})
    N = pd.DataFrame(nb)
    for t in ("sbp", "dbp"):
        N[f"beats_median_{t}"] = N[t] < np.mean(list(base[t][0].values()))
    N.to_csv(OUT / "neighbourhood.csv", index=False)
    pd.set_option("display.width", 250)
    print(T.round(3).to_string(index=False))
    print("\nshare of neighbour configs beating the median, by family x block (DBP | SBP):")
    print(N.groupby(["family", "block"])[["beats_median_dbp", "beats_median_sbp"]].mean().round(2).to_string())
    print("\nrdm4 rows:")
    print(N[N.block == "rdm4"].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
