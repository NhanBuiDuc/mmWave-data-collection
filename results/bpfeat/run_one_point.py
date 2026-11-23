"""One cuff reading per person as calibration (the setting of PolyPulse / WaveBP fine-tuning): reading 2 (after the
radar step) predicted from reading 1 (before it) of the same person, with the drop d = median (reading 1 - reading 2)
of the OTHER subjects (leave one subject out), against plain carry-forward. Subjects with exactly 2 readings (10 of 11).
-> results/bpfeat/26_feature_scan/one_point.csv"""
import torch  # noqa: F401  (before numpy on this PC)
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import run_prereg_phat as PH  # noqa: E402

OUT = Path("results/bpfeat/26_feature_scan")


def main():
    R, _ = PH.table()
    two = R.groupby("subject").filter(lambda g: len(g) == 2).sort_values(["subject", "reading_id"])
    P = two.groupby("subject").agg(s1=("sbp", "first"), s2=("sbp", "last"), d1=("dbp", "first"), d2=("dbp", "last"))
    rows = []
    for s in P.index:
        o = P.drop(s)
        for t, a, b in (("sbp", "s1", "s2"), ("dbp", "d1", "d2")):
            d = float(np.median(o[a] - o[b]))
            rows.append({"subject": s, "target": t, "carry_forward": abs(P.loc[s, a] - P.loc[s, b]),
                         "carry_forward_minus_drop": abs(P.loc[s, a] - d - P.loc[s, b])})
    D = pd.DataFrame(rows)
    D.to_csv(OUT / "one_point.csv", index=False)
    print(D.groupby("target")[["carry_forward", "carry_forward_minus_drop"]].mean().round(2).to_string())
    print(D.pivot(index="subject", columns="target", values="carry_forward_minus_drop").round(1).to_string())


if __name__ == "__main__":
    main()
