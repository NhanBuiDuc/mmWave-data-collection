"""Analysis only (H10 is never a model input), one-point calibration: does the change of the TRUE heart rate between
the start and the end of the radar step follow the change between Omron 1 (before) and Omron 2 (after)? H10 rate and
RMSSD over the first / last W s of the step (end of cuff 1 + 5 s .. start of cuff 2), W = 30, 60, 90.
-> results/bpfeat/27_calibrated/h10_ends.csv"""
import torch  # noqa: F401  (before numpy on this PC)
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
import run_prereg_phat as PH  # noqa: E402

from radarpipe.bpstudy.manifest import readings  # noqa: E402
from radarpipe.bpstudy.sp import h10_reference  # noqa: E402
from radarpipe.recorder.store import load_session  # noqa: E402

OUT = Path("results/bpfeat/27_calibrated")


def step(f):
    Rd = readings(load_session(f)).sort_values("cuff_start_time")
    if len(Rd) != 2:
        return None
    a = (Rd.cuff_end_time.iloc[0] if pd.notna(Rd.cuff_end_time.iloc[0]) else Rd.cuff_start_time.iloc[0] + 60) + 5.0
    return Rd, a, Rd.cuff_start_time.iloc[1]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in PH.N.sessions():
        st = step(f)
        if st is None or not (f / "h10" / "hr.csv").exists():
            continue
        Rd, a, b = st
        ref = h10_reference(f)
        for W in (30.0, 60.0, 90.0):
            rr1 = ref[(ref.t >= a) & (ref.t < a + W)].rr_ms.to_numpy(float)
            rr2 = ref[(ref.t >= b - W) & (ref.t < b)].rr_ms.to_numpy(float)
            if len(rr1) < 10 or len(rr2) < 10:
                continue
            rows.append({"session": f.name, "W": W, "dsbp": Rd.sbp.iloc[1] - Rd.sbp.iloc[0], "ddbp": Rd.dbp.iloc[1] - Rd.dbp.iloc[0],
                         "dhr": 60000 / rr2.mean() - 60000 / rr1.mean(),
                         "drmssd": np.sqrt(np.mean(np.diff(rr2) ** 2)) - np.sqrt(np.mean(np.diff(rr1) ** 2))})
    D = pd.DataFrame(rows)
    D.to_csv(OUT / "h10_ends.csv", index=False)
    for W, g in D.groupby("W"):
        out = [f"W {W:.0f} s, n {len(g)}, mean dHR {g.dhr.mean():+.2f}"]
        for x in ("dhr", "drmssd"):
            for y in ("dsbp", "ddbp"):
                r, p = stats.spearmanr(g[x], g[y])
                out.append(f"{x}~{y} {r:+.2f} (p {p:.2f})")
        print("; ".join(out))
    print(D[D.W == 60].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
