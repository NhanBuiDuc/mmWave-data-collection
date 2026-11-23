"""Out-of-sample check of the SCG-band radar timing (run_cardiac_timing.py, built on the labelled sessions) on the
independent Data Recorder set of 15/10 (6 recordings with a Polar H10, 5 min each; their BP tables are fake and never
read). The whole recording is one step. Per 30-s window (step 15 s): radar HR vs the H10 HR, and the session median HR
error; with the raw and with the per-beat refined marks (--refine). -> results/bpfeat/25_cardiac_timing/datarec.csv"""
import torch  # noqa: F401  (before numpy on this PC)
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import run_cardiac_timing as ct  # noqa: E402
from radarpipe.bpstudy import data  # noqa: E402

ROOT = Path("results/bpfeat/25_cardiac_timing")
REC = Path("recordings/datarec/BP_RawADC_v2_candidate")


def main():
    rows = []
    for refine in (False, True):
        ct.REFINE = refine
        for folder in sorted(p for p in REC.iterdir() if p.is_dir() and (p / "h10" / "hr.csv").exists()):
            n = len(data.cube(folder)["invalid"])
            ct.seated_steps = lambda f, n=n: [("all", 0, n)]
            W = ct.derive(ct.run_session(folder))
            k = W[W.ok]
            rows.append({"session": folder.name.split("_")[0], "marks": "refined" if refine else "raw", "windows": len(W),
                         "ok": len(k), "hr_radar": k.hr.median(), "hr_h10": k.h10_hr.median(),
                         "hr_err_median_window": k.hr_err.abs().median(), "td_ms": k.td_ms.median(),
                         "ibi_mae_ms": k.ibi_mae_ms.median()})
            print(rows[-1], flush=True)
    D = pd.DataFrame(rows)
    D["session_err"] = (D.hr_radar - D.hr_h10).abs()
    D.to_csv(ROOT / "datarec.csv", index=False)
    pd.set_option("display.width", 200)
    print(D.round(2).to_string(index=False))
    print(D.groupby("marks")[["session_err", "hr_err_median_window", "ibi_mae_ms"]].median().round(2).to_string())


if __name__ == "__main__":
    main()
