"""Round 5 (development set = the 7 labelled subjects, leave one subject out): BP level from the session radar heart
rate (bpfeat.session_hr, radar only) with a Theil-Sen line over the training subjects (median of the pairwise slopes,
robust to one subject whose radar rate is wrong), against the round-4 methods and the no-radar median.
    hr TS             y = median_i(y_i - b x_i) + b x,  b = median of the pairwise slopes of the training subjects
    hr TS gated       the same, but training subjects and the test subject whose session confidence < GATE (or whose
                      window rates spread more than IQR_MAX) are left out / get the median (designed on this data)
    hr TS shrink      0.5 x the slope
Designed after seeing these 7 subjects: a development result, to be confirmed on the next new subjects."""
import torch  # noqa: F401  (before numpy on this PC)
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from radarpipe.bpfeat import bench, experiments as E
from radarpipe.bpfeat.session_hr import session_hr

STUDY = Path("results/bpstudy/study7")
OUT = Path("results/bpfeat/12_round5_hr")
GATE, IQR_MAX = 1.25, 15.0


def theil_sen(x, y):
    s = [(y[j] - y[i]) / (x[j] - x[i]) for i, j in itertools.combinations(range(len(x)), 2) if abs(x[j] - x[i]) > 1e-6]
    b = float(np.median(s)) if s else 0.0
    return float(np.median(y - b * x)), b


def hr_ts(gated=False, shrink=1.0):
    def f(tr, te, t):
        S = tr.groupby("subject").agg(x=("hrq_bpm", "first"), y=(t, "mean"), c=("hrq_conf", "first"), q=("hrq_iqr", "first"))
        med = float(S.y.median())
        if gated:
            S = S[(S.c >= GATE) & (S.q <= IQR_MAX)]
            ok = (te.hrq_conf.iloc[0] >= GATE) and (te.hrq_iqr.iloc[0] <= IQR_MAX)
            if not ok or len(S) < 3:
                return np.full(len(te), med)
        a, b = theil_sen(S.x.to_numpy(float), S.y.to_numpy(float))
        b *= shrink
        a = float(np.median(S.y - b * S.x))
        return a + b * te.hrq_bpm.to_numpy(float)
    return f


def loso(R, f, t):
    per, errs = {}, []
    for s in sorted(R.subject.unique()):
        tr, te = R[R.subject != s], R[R.subject == s]
        e = np.abs(f(tr, te, t) - te[t].to_numpy(float))
        per[s], errs = float(e.mean()), errs + list(e)
    return per, np.array(errs)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    R, cols = bench.reading_table(STUDY, None, None)
    name = {"manh": "Manh", "jeff": "Jeff", "thien": "phuoc_thien", "farchan": "Farchan", "leon": "Leon", "tin": "Tin", "yingli": "YingLi"}
    H = {name[p]: session_hr(f) for f, p in E.LABELLED}
    R["hrq_bpm"] = R.subject.map(lambda s: H[s]["bpm"])
    R["hrq_conf"] = R.subject.map(lambda s: H[s]["confidence"])
    R["hrq_iqr"] = R.subject.map(lambda s: H[s]["bpm_iqr"])
    F = bench.free_candidates(cols)
    C = {"median (subjects)": F["median (subjects)"], "mean (readings)": F["mean (readings)"],
         "P2 pp route[rdm4] a=100": F["pp route[rdm4] a=100 k=1"], "P1 median + ridge resid[rdm4]": F["median + 1 ridge resid[rdm4] a=1000"],
         "hr TS": hr_ts(), "hr TS shrink 0.5": hr_ts(shrink=0.5), "hr TS gated": hr_ts(gated=True),
         "hr TS gated shrink 0.5": hr_ts(gated=True, shrink=0.5)}
    rows = []
    base = {t: loso(R, C["median (subjects)"], t)[1] for t in ("sbp", "dbp")}
    for n, f in C.items():
        for t in ("sbp", "dbp"):
            per, e = loso(R, f, t)
            d = base[t] - e
            rows.append({"method": n, "target": t, "loso_mae": float(np.mean(list(per.values()))),
                         "better": int((d > 1e-9).sum()), "worse": int((d < -1e-9).sum()), **{f"s_{s}": v for s, v in per.items()}})
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "loso7.csv", index=False)
    pd.set_option("display.width", 250)
    print(R.groupby("subject")[["hrq_bpm", "hrq_conf", "hrq_iqr"]].first().round(2).to_string())
    print(T.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
