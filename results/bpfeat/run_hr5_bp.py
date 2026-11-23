"""Heart rate -> BP with the SP5 session heart rate (spbench round 21). Motivation (run_hr_ceiling.py, analysis only):
across the 8 labelled subjects with a Polar H10, the TRUE resting heart rate ranks DBP with Spearman +0.90 (LOSO line
3.85 vs median 6.50 mmHg) and SBP with +0.48; the registered E0 radar rate misses the two high-HR, high-DBP subjects
(Farchan, Phuc) and loses it. Found after reading the labels, so only these methods, fixed BEFORE the SP5 rates were
seen (04/11 note in REPORT.md), are scored:
  hr5 TS          Theil-Sen of BP on the SP5 session rate (subject means), no gate
  hr5 TS +gate    the same, weak subjects (run_l2o gate) out of the fit and given the median
  blend           mean of hr5 TS and P1[rdm4best] +gate (median + 1 ridge resid[rdm4best] a=1000 +gate)
against the median, P1[rdm4best] +gate and hr TS (E0), by LOSO over 10 and by two valid / eight train (45 pairs).
-> results/bpfeat/23_hr_ceiling/hr5_*.csv"""
import torch  # noqa: F401  (before numpy on this PC)
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import run_l2o as L  # noqa: E402
import run_prereg_new3 as N  # noqa: E402
from run_round5_hr import theil_sen  # noqa: E402
from run_round14_gate import gated  # noqa: E402

from radarpipe.recorder import process as P  # noqa: E402

OUT = Path("results/bpfeat/23_hr_ceiling")


def hr_line(col, shrink=1.0):
    def f(tr, te, t):
        S = tr.groupby("subject").agg(x=(col, "first"), y=(t, "mean"))
        _, b = theil_sen(S.x.to_numpy(float), S.y.to_numpy(float))
        b *= shrink
        a = float(np.median(S.y - b * S.x))
        return a + b * te[col].to_numpy(float)
    return f


def methods(cols, weak):
    C = L.family(cols, weak)
    med, p1 = C["median (subjects)"], C["median + 1 ridge resid[rdm4best] a=1000 +gate"]
    h5 = hr_line("hr5_bpm")
    M = {"median (subjects)": med, "P1[rdm4best] +gate": p1, "hr TS (E0)": C["hr TS"], "hr TS gated (E0)": C["hr TS gated"],
         "hr5 TS": h5, "hr5 TS +gate": gated(h5, weak, med),
         "blend hr5 TS + P1": lambda tr, te, t: 0.5 * (h5(tr, te, t) + p1(tr, te, t))}
    return M


def main():
    R, cols = N.table()
    H = pd.read_csv(OUT / "session_hr.csv").set_index("session")
    R["hr5_bpm"] = R.session.map(H.SP5_bpm)
    W = N.weak_shares()
    weak = {s for s, v in W.items() if v > P.WEAK_SHARE}
    subjects = sorted(R.subject.unique())
    print("weak", weak, flush=True)
    M = methods(cols, weak)
    rows = []
    for k in (1, 2):
        for out in itertools.combinations(subjects, k):
            tr, va = R[~R.subject.isin(out)], R[R.subject.isin(out)]
            for n, f in M.items():
                for t in ("sbp", "dbp"):
                    e = L.per_subject(f, tr, va, t)
                    rows.append({"scheme": "LOSO" if k == 1 else "2-valid", "valid": "+".join(out), "method": n,
                                 "target": t, "mae": float(np.mean(list(e.values()))), **{f"e_{s}": v for s, v in e.items()}})
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "hr5_splits.csv", index=False)
    S = T.groupby(["scheme", "target", "method"]).mae.mean().unstack(["scheme", "target"]).round(2)
    med = T[T.method == "median (subjects)"].set_index(["scheme", "target", "valid"]).mae
    T["better"] = T.mae.to_numpy() < med.reindex(pd.MultiIndex.from_frame(T[["scheme", "target", "valid"]])).to_numpy()
    B = T.groupby(["scheme", "target", "method"]).better.sum().unstack(["scheme", "target"])
    S.to_csv(OUT / "hr5_summary.csv")
    pd.set_option("display.width", 220)
    print(S.to_string())
    print("splits better than the median:\n", B.to_string())
    per = T[T.scheme == "LOSO"].pivot_table(index="valid", columns=["target", "method"], values="mae").round(1)
    print(per.to_string())


if __name__ == "__main__":
    main()
