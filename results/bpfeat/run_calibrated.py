"""One cuff reading per person (user's choice 05/11): reading 2 (after the radar step) predicted from reading 1 (before
it) of the same person. Fixed methods, leave one subject out over the subjects with exactly two readings:
    carry-forward            r1
    minus drop               r1 - d, d = median (r1 - r2) of the training subjects
    + lam * radar change     r1 - d + lam * (f(near r2) - f(near r1)), f = P1[rdm4best] (median + 1 ridge resid,
                             a=1000) or ridge[bf] fit on the training subjects' readings, features of the windows within
                             +-45 s of each reading (bench.reading_table half_s 45), lam 0.5 / 1
-> results/bpfeat/27_calibrated/calibrated.csv"""
import torch  # noqa: F401  (before numpy on this PC)
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import run_l2o as L  # noqa: E402
import run_prereg_phat as PH  # noqa: E402

from radarpipe.bpfeat import bench  # noqa: E402
from radarpipe.recorder import process as P  # noqa: E402

OUT = Path("results/bpfeat/27_calibrated")


def near_table():
    R, cols = bench.reading_table(PH.N.STUDY, None, 45.0, extra=PH.N.beam_blocks())
    Rw, _ = PH.table()
    bf = [c for c in Rw.columns if c.startswith("bf_")]
    R = R.merge(Rw[["session", "reading_id"] + bf], on=["session", "reading_id"], how="left")
    cols["bf"] = bf
    return R, cols


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    R, cols = near_table()
    C = bench.free_candidates(cols)
    F = {"P1[rdm4best]": C["median + 1 ridge resid[rdm4best] a=1000"], "ridge[bf]": C.get("ridge[bf] a=100")}
    F = {k: v for k, v in F.items() if v is not None}
    two = R.groupby("subject").filter(lambda g: len(g) == 2).sort_values(["subject", "reading_id"])
    rows = []
    for s in two.subject.unique():
        tr, te = R[R.subject != s], two[two.subject == s]
        trt = two[two.subject != s]
        for t in ("sbp", "dbp"):
            r1, r2 = float(te[t].iloc[0]), float(te[t].iloc[1])
            d = float(np.median(trt.groupby("subject")[t].agg(lambda v: v.iloc[0] - v.iloc[1])))
            row = {"subject": s, "target": t, "carry_forward": abs(r1 - r2), "minus_drop": abs(r1 - d - r2)}
            for n, f in F.items():
                try:
                    p = f(tr, te, t)
                except (ValueError, np.linalg.LinAlgError):
                    continue
                for lam in (0.5, 1.0):
                    row[f"minus_drop + {lam:g} d{n}"] = abs(r1 - d + lam * (p[1] - p[0]) - r2)
            rows.append(row)
    D = pd.DataFrame(rows)
    D.to_csv(OUT / "calibrated.csv", index=False)
    pd.set_option("display.width", 200)
    print(D.drop(columns="subject").groupby("target").mean().round(2).T.to_string())
    print(sorted(C)[:5], "...", [k for k in C if "bf" in k][:8])


if __name__ == "__main__":
    main()
