"""Validation of dsp.artefacts.line_artefacts on the archive with the window a live check could use (60 s, every
30 s, the chest displacement of the PCA-combined chest bin): the share of windows flagged per recording. Wanted:
sessions/20261005_Nhan_lan1 flagged, the 28 other recordings not."""
import torch  # noqa: F401  (before numpy on this PC)
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from run_archive_qc import recordings  # noqa: E402

from radarpipe.dsp import artefacts, slowtime  # noqa: E402
from radarpipe.spbench import adc, est  # noqa: E402

WIN_S = float(sys.argv[1]) if len(sys.argv) > 1 else 60.0    # 20: the live window
STEP_S = 30.0


def main():
    rows = []
    for d, rec in recordings():
        fs = rec.config.frame_rate_hz
        n = int(min(rec.num_frames, 600 * fs))
        c = adc.range_variants(d, names=("D0",), frames=n)["D0"]
        flags, ratios = [], []
        for s in range(0, n - int(WIN_S * fs) + 1, int(STEP_S * fs)):
            x = c["rF"][s:s + int(WIN_S * fs)].astype(np.complex128)
            b = est.chest_bin(x, c["r"], "motion")
            disp = slowtime.site_signal(x[:, :, b], c["lam"])[3]
            k, ratio = artefacts.line_artefacts(disp, fs)
            flags.append(k >= artefacts.MIN_LINES)
            ratios.append(ratio)
        rows.append({"recording": Path(d).name, "windows": len(flags), "flagged_share": float(np.mean(flags)),
                     "max_ratio": float(np.max(ratios))})
        print(rows[-1], flush=True)
    T = pd.DataFrame(rows)
    T.to_csv(Path("results/spbench/line_detector.csv" if WIN_S == 60 else f"results/spbench/line_detector_{WIN_S:g}s.csv"), index=False)
    print("\nrecordings with any flagged window:", T[T.flagged_share > 0].recording.tolist())


if __name__ == "__main__":
    main()
