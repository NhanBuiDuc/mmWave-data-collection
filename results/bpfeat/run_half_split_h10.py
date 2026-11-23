"""Analysis only (H10 is never a model input): would "first half of the radar step <-> Omron 1, second half <-> Omron 2"
labels carry information? Per labelled subject with an H10: the H10 heart rate and RMSSD in the first / second half
of the radar step (end of cuff 1 + 5 s .. start of cuff 2) against the change between the two readings.
-> results/bpfeat/23_hr_ceiling/half_split_h10.csv"""
import torch  # noqa: F401  (before numpy on this PC)
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
import run_prereg_new3 as N  # noqa: E402

from radarpipe.bpstudy.manifest import readings  # noqa: E402
from radarpipe.bpstudy.sp import h10_reference  # noqa: E402
from radarpipe.recorder.store import load_session  # noqa: E402

OUT = Path("results/bpfeat/23_hr_ceiling")


def main():
    rows = []
    for f in N.sessions():
        if not (f / "h10" / "hr.csv").exists():
            continue
        Rd = readings(load_session(f)).sort_values("cuff_start_time")
        if len(Rd) != 2:
            continue
        a = (Rd.cuff_end_time.iloc[0] if pd.notna(Rd.cuff_end_time.iloc[0]) else Rd.cuff_start_time.iloc[0] + 60) + 5.0
        b = Rd.cuff_start_time.iloc[1]
        ref = h10_reference(f)
        m = a + (b - a) / 2
        row = {"session": f.name, "step_s": b - a, "dsbp": Rd.sbp.iloc[1] - Rd.sbp.iloc[0], "ddbp": Rd.dbp.iloc[1] - Rd.dbp.iloc[0]}
        for k, (lo, hi) in {"h1": (a, m), "h2": (m, b)}.items():
            rr = ref[(ref.t >= lo) & (ref.t < hi)].rr_ms.to_numpy(float)
            row[f"hr_{k}"] = 60000.0 / rr.mean()
            row[f"rmssd_{k}"] = float(np.sqrt(np.mean(np.diff(rr) ** 2)))
        rows.append(row)
    D = pd.DataFrame(rows)
    D["dhr"] = D.hr_h2 - D.hr_h1
    D["drmssd"] = D.rmssd_h2 - D.rmssd_h1
    D.to_csv(OUT / "half_split_h10.csv", index=False)
    pd.set_option("display.width", 200)
    print(D.round(2).to_string(index=False))
    for x in ("dhr", "drmssd"):
        for y in ("dsbp", "ddbp"):
            r = stats.spearmanr(D[x], D[y])
            print(f"{x} vs {y}: spearman {r[0]:+.2f} (p {r[1]:.2f}, n {len(D)})")
    print("mean change: SBP", round(D.dsbp.mean(), 2), "DBP", round(D.ddbp.mean(), 2), "HR", round(D.dhr.mean(), 2))


if __name__ == "__main__":
    main()
