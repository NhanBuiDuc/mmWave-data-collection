"""Out-of-sample check of the per-beat mark refinement (run_beat_refine.py, chosen on the 13 labelled H10 sessions) on
the independent Data Recorder set of 15/10 (6 recordings with a Polar H10, 5 min each, same radar config; their BP
tables are fake and never read). The whole recording is one step (no steps.csv there). Same scoring: jitter of the
marks against the H10 R-peaks and beat-interval error, per 30-s window. -> results/bpfeat/40_beat_refine/datarec.csv"""
import torch  # noqa: F401  (before numpy on this PC)
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import run_beat_refine as rb  # noqa: E402
import run_cardiac_timing as ct  # noqa: E402
from radarpipe.bpstudy import data  # noqa: E402

ROOT = Path("recordings/datarec/BP_RawADC_v2_candidate")


def main():
    parts = []
    for folder in sorted(p for p in ROOT.iterdir() if p.is_dir() and (p / "h10" / "hr.csv").exists()):
        n = len(data.cube(folder)["invalid"])
        ct.seated_steps = lambda f, n=n: [("all", 0, n)]
        print(folder.name, flush=True)
        parts.append(rb.run_session(folder))
    D = pd.concat(parts)
    D.to_csv(rb.OUT / "datarec.csv", index=False)
    pd.set_option("display.width", 200)
    print(D.pivot_table(index="session", columns="method", values=["jit_ms", "ibi_mae_ms"], aggfunc="median").round(1).to_string())
    print("median over windows:", D.groupby("method")[["jit_ms", "ibi_mae_ms"]].median().round(1).to_dict())


if __name__ == "__main__":
    main()
