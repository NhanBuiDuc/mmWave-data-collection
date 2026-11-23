"""Train / valid / test split over the 7 labelled subjects: 5 train, 1 valid, 1 test, every (test, valid) pair
(7 x 6 = 42 splits). On each split every candidate is fitted on the 5 train subjects and scored on the valid one; the
best (per target) is refitted on train + valid (6 subjects) and scored once on the test subject, next to the no-radar
median fitted on the same 6. Test subjects never take part in the choice.
Argument 'small': only the pre-registered methods (median, P1, hr TS gated) are candidates; default 'wide'.
Result per test subject = mean over its 6 valid choices; overall = mean over the 7 test subjects."""
import torch  # noqa: F401  (before numpy on this PC)
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from radarpipe.bpfeat import bench, experiments as E
from radarpipe.bpfeat.session_hr import session_hr

sys.path.insert(0, str(Path(__file__).parent))
from run_round5_hr import hr_ts  # noqa: E402

STUDY = Path("results/bpstudy/study7")
OUT = Path("results/bpfeat/14_train_valid_test")
FAMILY = r"^mean \(|^median \(|^nearest|^pp route\[|a=(100|1000)$|^forest|^avg"
NAME = {"manh": "Manh", "jeff": "Jeff", "thien": "phuoc_thien", "farchan": "Farchan", "leon": "Leon", "tin": "Tin", "yingli": "YingLi"}


def mae(f, tr, te, t):
    return float(np.mean(np.abs(f(tr, te, t) - te[t].to_numpy(float))))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    R, cols = bench.reading_table(STUDY, None, None)
    H = {NAME[p]: session_hr(f) for f, p in E.LABELLED}
    for k, src in (("hrq_bpm", "bpm"), ("hrq_conf", "confidence"), ("hrq_iqr", "bpm_iqr")):
        R[k] = R.subject.map(lambda s: H[s][src])
    C = {n: f for n, f in bench.free_candidates(cols).items() if re.search(FAMILY, n)}
    C |= {"hr TS": hr_ts(), "hr TS gated": hr_ts(gated=True), "hr TS gated shrink 0.5": hr_ts(gated=True, shrink=0.5)}
    tag = sys.argv[1] if len(sys.argv) > 1 else "wide"
    if tag == "small":                    # the pre-registered methods only (PREREG_next.md) + the no-radar median
        C = {n: C[n] for n in ("median (subjects)", "median + 1 ridge resid[rdm4] a=1000", "hr TS gated")}
    median = C["median (subjects)"]
    subjects = sorted(R.subject.unique())
    rows = []
    for test in subjects:
        for valid in subjects:
            if valid == test:
                continue
            tr, va = R[~R.subject.isin([test, valid])], R[R.subject == valid]
            six, te = R[R.subject != test], R[R.subject == test]
            for t in ("sbp", "dbp"):
                scores = {n: mae(f, tr, va, t) for n, f in C.items()}
                best = min(scores, key=scores.get)
                rows.append({"test": test, "valid": valid, "target": t, "chosen": best, "valid_mae": scores[best],
                             "test_mae": mae(C[best], six, te, t), "median_test_mae": mae(median, six, te, t)})
        print(test, "done", flush=True)
    T = pd.DataFrame(rows)
    T.to_csv(OUT / f"splits_{tag}.csv", index=False)
    per = T.groupby(["test", "target"])[["valid_mae", "test_mae", "median_test_mae"]].mean().reset_index()
    per.to_csv(OUT / f"per_test_subject_{tag}.csv", index=False)
    pd.set_option("display.width", 200)
    print(per.pivot_table(index="test", columns="target", values=["test_mae", "median_test_mae"]).round(2).to_string())
    print("\nmean over the 7 test subjects:")
    print(per.groupby("target")[["valid_mae", "test_mae", "median_test_mae"]].mean().round(2).to_string())
    T["better"] = T.test_mae < T.median_test_mae - 1e-9
    T["worse"] = T.test_mae > T.median_test_mae + 1e-9
    print("\nsplits where the chosen method beats / loses to the median on test:")
    print(T.groupby("target")[["better", "worse"]].sum().to_string())
    print("\nmost chosen:")
    print(T.groupby(["target", "chosen"]).size().sort_values(ascending=False).groupby("target").head(5).to_string())


if __name__ == "__main__":
    main()
