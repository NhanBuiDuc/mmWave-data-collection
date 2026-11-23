"""Round 6 on the development set (7 labelled subjects, leave one subject out, whole-session features):
    1. exact subject permutation (5039) of P1 for DBP and of the gated heart-rate line for SBP
    2. nested selection (min and one-SE rules) over the whole calibration-free family incl. the round-4 members"""
import torch  # noqa: F401  (before numpy on this PC)
import itertools
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from radarpipe.bpfeat import bench, experiments as E
from radarpipe.bpfeat.session_hr import session_hr

sys.path.insert(0, str(Path(__file__).parent))
from run_round5_hr import hr_ts, loso  # noqa: E402

STUDY = Path("results/bpstudy/study7")
OUT = Path("results/bpfeat/12_round5_hr")
NAME = {"manh": "Manh", "jeff": "Jeff", "thien": "phuoc_thien", "farchan": "Farchan", "leon": "Leon", "tin": "Tin", "yingli": "YingLi"}


def table():
    R, cols = bench.reading_table(STUDY, None, None)
    H = {NAME[p]: session_hr(f) for f, p in E.LABELLED}
    for k, src in (("hrq_bpm", "bpm"), ("hrq_conf", "confidence"), ("hrq_iqr", "bpm_iqr")):
        R[k] = R.subject.map(lambda s: H[s][src])
    cols["hrq"] = ["hrq_bpm", "hrq_conf", "hrq_iqr"]
    return R, cols


def permutation(R, f, t, feats):
    subjects = sorted(R.subject.unique())
    real = float(np.mean(list(loso(R, f, t)[0].values())))
    S = R.groupby("subject")[feats].first()
    null = []
    for p in itertools.permutations(subjects):
        if p != tuple(subjects):
            Rp = R.copy()
            Rp[feats] = S.loc[[dict(zip(subjects, p))[s] for s in R.subject]].to_numpy()
            null.append(np.mean(list(loso(Rp, f, t)[0].values())))
    null = np.array(null)
    return real, float((np.sum(null <= real) + 1) / (len(null) + 1)), float(np.median(null))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    R, cols = table()
    F = bench.free_candidates(cols)
    rows = []
    for label, f, t, feats in (("P1 median + ridge resid[rdm4] a=1000", F["median + 1 ridge resid[rdm4] a=1000"], "dbp", cols["rdm4"]),
                               ("hr TS gated", hr_ts(gated=True), "sbp", cols["hrq"])):
        real, p, nm = permutation(R, f, t, feats)
        rows.append({"method": label, "target": t, "loso_mae": real, "perm_p": p, "perm_null_median": nm})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUT / "permutation7.csv", index=False)
    keep = r"^mean|^median|^nearest|^pp route|a=(100|1000)$|^forest|^avg"
    V, N = bench.run(R, cols, "free", keep)
    V.to_csv(OUT / "free_valid7.csv", index=False)
    N.to_csv(OUT / "free_nested7.csv", index=False)
    P = V.pivot_table(index="candidate", columns="target", values="valid")
    P["max"] = P.max(1)
    pd.set_option("display.width", 250)
    print(P.sort_values("dbp").head(10).round(2).to_string())
    print(P.sort_values("sbp").head(6).round(2).to_string())
    print(N.round(2).to_string(index=False))
    print("nested", N.groupby(["rule", "target"]).mae.mean().round(2).to_dict(), flush=True)


if __name__ == "__main__":
    main()
