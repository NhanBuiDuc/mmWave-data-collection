"""SBP through the radar pulse pressure, same settings as P2 (rdm4, ridge alpha 100, k 1, whole-session features, fixed
before this run): SBP = median DBP of the training subjects + (median PP + ridge of the PP residuals on rdm4).
Leave-one-subject-out over the 5 labelled subjects + exact subject permutation (119), as run_validate_pp.py."""
import torch  # noqa: F401  (before numpy on this PC)
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from radarpipe.bpfeat import bench, ml

STUDY = Path("results/bpstudy/loso/study_leon")
OUT = Path("results/bpfeat/10_validate_pp")


def sbp_pp(c, a=100.0, k=1.0):
    def f(tr, te, t):
        dbp = bench._subject_median(tr, "dbp")
        tr = tr.assign(pp=tr.sbp - tr.dbp)
        m = bench._subject_median(tr, "pp")
        r = tr.pp.to_numpy(float) - m
        p = ml.ridge(tr[c].to_numpy(float), r, te[c].to_numpy(float), a) - r.mean()
        return dbp + m + np.median(r) + k * p
    return f


def loso(R, f):
    per, errs = {}, []
    for s in sorted(R.subject.unique()):
        tr, te = R[R.subject != s], R[R.subject == s]
        e = np.abs(f(tr, te, "sbp") - te.sbp.to_numpy(float))
        per[s], errs = float(e.mean()), errs + list(e)
    return per, np.array(errs)


def main():
    R, cols = bench.reading_table(STUDY, None, None)
    subjects = sorted(R.subject.unique())
    feats = sum(cols.values(), [])
    med = lambda tr, te, t: np.full(len(te), bench._subject_median(tr, t))
    base_per, base_e = loso(R, med)
    rows = []
    for block in ("rdm4", "rdm4mov"):
        f = sbp_pp(cols[block])
        per, e = loso(R, f)
        real = np.mean(list(per.values()))
        S = R.groupby("subject")[feats].first()
        null = []
        for p in itertools.permutations(subjects):
            if p != tuple(subjects):
                Rp = R.copy()
                Rp[feats] = S.loc[[dict(zip(subjects, p))[s] for s in R.subject]].to_numpy()
                null.append(np.mean(list(loso(Rp, f)[0].values())))
        null = np.array(null)
        d = base_e - e
        rows.append({"method": f"SBP pp route[{block}] a=100 k=1", "loso_mae_sbp": real,
                     "median_mae_sbp": np.mean(list(base_per.values())),
                     "perm_p": float((np.sum(null <= real) + 1) / (len(null) + 1)), "perm_null_median": float(np.median(null)),
                     "readings_better": int((d > 1e-9).sum()), "readings_worse": int((d < -1e-9).sum()),
                     **{f"subj_{s}": v for s, v in per.items()}})
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "sbp_pp_route.csv", index=False)
    pd.set_option("display.width", 250)
    print(T.round(3).to_string(index=False))
    print("median per subject", {s: round(v, 2) for s, v in base_per.items()})


if __name__ == "__main__":
    main()
