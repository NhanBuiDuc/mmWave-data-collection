"""Validation of the beamshape BP features (feature round 10) on the 7 labelled subjects:
    1. train / valid / test (5 / 1 / 1, 42 splits, as run_tvt.py) with a small family: the no-radar median, P1, hr TS
       gated, and the two beamshape bf members (nearest subject k=1, ridge a=1000)
    2. fixed methods, leave one subject out over 7, and the exact subject permutation (5039) of the nearest-subject DBP
       on subject-mean bf features (each subject's readings carry its mean bf row, so rows can be swapped cleanly)"""
import torch  # noqa: F401  (before numpy on this PC)
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from radarpipe.bpfeat import bench, experiments as E
from radarpipe.bpfeat.session_hr import session_hr

sys.path.insert(0, str(Path(__file__).parent))
from run_round5_hr import hr_ts, loso  # noqa: E402

STUDY = Path("results/bpstudy/study7")
OUT = Path("results/bpfeat/15_beamshape_validation")
NAME = {"manh": "Manh", "jeff": "Jeff", "thien": "phuoc_thien", "farchan": "Farchan", "leon": "Leon", "tin": "Tin", "yingli": "YingLi"}


def table():
    Rs, cols = bench.reading_table(STUDY, None, None)                      # whole-session blocks (P1 uses rdm4)
    D = pd.read_csv("results/bpfeat/13_round7_mf/features_beamshape.csv")
    RF = E.reading_features(D, E.readings_table())
    Rn, coln = bench.reading_table(STUDY, RF, 45.0)                        # bf near each reading
    R = Rs.merge(Rn[["session", "reading_id"] + coln["bf"]], on=["session", "reading_id"], how="left")
    cols["bf"] = coln["bf"]
    H = {NAME[p]: session_hr(f) for f, p in E.LABELLED}
    for k, src in (("hrq_bpm", "bpm"), ("hrq_conf", "confidence"), ("hrq_iqr", "bpm_iqr")):
        R[k] = R.subject.map(lambda s: H[s][src])
    return R, cols


def mae(f, tr, te, t):
    return float(np.mean(np.abs(f(tr, te, t) - te[t].to_numpy(float))))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    R, cols = table()
    F = bench.free_candidates(cols)
    C = {"median (subjects)": F["median (subjects)"], "P1 median + 1 ridge resid[rdm4] a=1000": F["median + 1 ridge resid[rdm4] a=1000"],
         "hr TS gated": hr_ts(gated=True), "nearest subject[bf] k=1": F["nearest subject[bf] k=1"], "ridge[bf] a=1000": F["ridge[bf] a=1000"]}
    pd.set_option("display.width", 200)
    # fixed methods, leave one subject out
    rows = []
    for n, f in C.items():
        for t in ("sbp", "dbp"):
            per, _ = loso(R, f, t)
            rows.append({"method": n, "target": t, "loso_mae": float(np.mean(list(per.values()))), **{f"s_{s}": v for s, v in per.items()}})
    L = pd.DataFrame(rows)
    L.to_csv(OUT / "loso7_fixed.csv", index=False)
    print(L.pivot_table(index="method", columns="target", values="loso_mae").round(2).to_string(), flush=True)
    # train / valid / test
    subjects = sorted(R.subject.unique())
    rows = []
    for test in subjects:
        for valid in subjects:
            if valid == test:
                continue
            tr, va = R[~R.subject.isin([test, valid])], R[R.subject == valid]
            six, te = R[R.subject != test], R[R.subject == test]
            for t in ("sbp", "dbp"):
                sc = {n: mae(f, tr, va, t) for n, f in C.items()}
                best = min(sc, key=sc.get)
                rows.append({"test": test, "valid": valid, "target": t, "chosen": best, "valid_mae": sc[best],
                             "test_mae": mae(C[best], six, te, t), "median_test_mae": mae(C["median (subjects)"], six, te, t)})
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "tvt_small.csv", index=False)
    per = T.groupby(["test", "target"])[["valid_mae", "test_mae", "median_test_mae"]].mean().reset_index()
    print("\ntrain/valid/test, mean over the 7 test subjects:")
    print(per.groupby("target")[["valid_mae", "test_mae", "median_test_mae"]].mean().round(2).to_string())
    print(T.groupby(["target", "chosen"]).size().to_string(), flush=True)
    # permutation of the nearest-subject DBP on subject-mean bf rows
    Rm = R.copy()
    Rm[cols["bf"]] = Rm.groupby("subject")[cols["bf"]].transform("mean")
    f = C["nearest subject[bf] k=1"]
    real = float(np.mean(list(loso(Rm, f, "dbp")[0].values())))
    S = Rm.groupby("subject")[cols["bf"]].first()
    null = []
    for p in itertools.permutations(subjects):
        if p != tuple(subjects):
            Rp = Rm.copy()
            Rp[cols["bf"]] = S.loc[[dict(zip(subjects, p))[s] for s in Rm.subject]].to_numpy()
            null.append(np.mean(list(loso(Rp, f, "dbp")[0].values())))
    null = np.array(null)
    res = {"method": "nearest subject[bf] k=1 on subject-mean bf", "target": "dbp", "loso_mae": real,
           "perm_p": float((np.sum(null <= real) + 1) / (len(null) + 1)), "perm_null_median": float(np.median(null))}
    pd.DataFrame([res]).to_csv(OUT / "permutation.csv", index=False)
    print("\n", res)


if __name__ == "__main__":
    main()
