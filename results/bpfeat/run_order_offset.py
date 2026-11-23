"""Reading-order offset (protocol information, not radar): in the 5-min protocol Omron 1 is taken just before and Omron 2
just after the radar step; SBP falls from the 1st to the 2nd reading in 6 of 9 subjects (mean -4.3; first inflation /
settling, Sala et al. AJH 2006). Any per-subject prediction p is split into p + d/2 (reading 1) and p - d/2 (reading 2),
d = median over the TRAINING subjects with two readings of (reading 1 - reading 2); sessions with another number of
readings (Manh, 7) get no offset. Scored on top of the fixed methods of run_hr5_bp.py, LOSO over 10 and 2-valid (45).
-> results/bpfeat/23_hr_ceiling/order_*.csv"""
import torch  # noqa: F401  (before numpy on this PC)
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import run_hr5_bp as H  # noqa: E402
import run_l2o as L  # noqa: E402
import run_prereg_new3 as N  # noqa: E402

from radarpipe.recorder import process as P  # noqa: E402

OUT = H.OUT


def with_order(f):
    def g(tr, te, t):
        two = tr.groupby("subject").filter(lambda q: len(q) == 2).sort_values(["subject", "reading_id"])
        d = float(np.median(two.groupby("subject")[t].agg(lambda v: v.iloc[0] - v.iloc[1]))) if len(two) else 0.0
        p = np.asarray(f(tr, te, t), float)
        if len(te) != 2:
            return p
        first = (te.reading_id == te.reading_id.min()).to_numpy()
        return p + np.where(first, d / 2, -d / 2)
    return g


def main():
    R, cols = N.table()
    Hs = pd.read_csv(OUT / "session_hr.csv").set_index("session")
    R["hr5_bpm"] = R.session.map(Hs.SP5_bpm)
    W = N.weak_shares()
    weak = {s for s, v in W.items() if v > P.WEAK_SHARE}
    base = H.methods(cols, weak)
    M = {n: base[n] for n in ("median (subjects)", "P1[rdm4best] +gate", "hr5 TS +gate", "blend hr5 TS + P1")}
    M |= {f"{n} + order": with_order(f) for n, f in list(M.items())}
    subjects = sorted(R.subject.unique())
    rows = []
    for k in (1, 2):
        for out in itertools.combinations(subjects, k):
            tr, va = R[~R.subject.isin(out)], R[R.subject.isin(out)]
            for n, f in M.items():
                for t in ("sbp", "dbp"):
                    e = L.per_subject(f, tr, va, t)
                    rows.append({"scheme": "LOSO" if k == 1 else "2-valid", "valid": "+".join(out), "method": n,
                                 "target": t, "mae": float(np.mean(list(e.values())))})
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "order_splits.csv", index=False)
    S = T.groupby(["scheme", "target", "method"]).mae.mean().unstack(["scheme", "target"]).round(2)
    S.to_csv(OUT / "order_summary.csv")
    pd.set_option("display.width", 200)
    print(S.to_string())


if __name__ == "__main__":
    main()
