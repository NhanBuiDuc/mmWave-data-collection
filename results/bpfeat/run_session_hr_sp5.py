"""Session heart rate of the 10 labelled sessions with SP4 and SP5 (bpfeat.session_hr, radar only; cached per session)
and, for the analysis only, the Polar H10 mean over the same radar step. -> results/bpfeat/23_hr_ceiling/session_hr.csv"""
import torch  # noqa: F401  (before numpy on this PC)
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import run_prereg_new3 as N  # noqa: E402

from radarpipe.bpfeat.session_hr import session_hr  # noqa: E402
from radarpipe.bpstudy.sp import h10_reference  # noqa: E402

OUT = Path("results/bpfeat/23_hr_ceiling")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in N.sessions():
        row = {"session": f.name}
        for chain in ("E0", "SP4", "SP5"):
            t = time.perf_counter()
            h = session_hr(f, chain)
            row |= {f"{chain}_bpm": h["bpm"], f"{chain}_conf": h["confidence"], f"{chain}_iqr": h["bpm_iqr"]}
            print(f.name, chain, round(h["bpm"], 1), round(h["confidence"], 3), f"{time.perf_counter() - t:.0f} s", flush=True)
        ok = (f / "h10" / "hr.csv").exists()
        row["h10"] = 60000.0 / h10_reference(f).rr_ms.mean() if ok else np.nan
        rows.append(row)
        pd.DataFrame(rows).to_csv(OUT / "session_hr.csv", index=False)
    print(pd.DataFrame(rows).round(2).to_string())


if __name__ == "__main__":
    main()
