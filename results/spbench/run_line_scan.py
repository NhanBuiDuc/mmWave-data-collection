"""Scan every recording for strictly periodic line artefacts at exact multiples of 1 Hz (found in
sessions/20261005_Nhan_lan1: lines at 1.0000 / 2.0000 / 3.0000 / 4.0000 Hz, 4 mHz wide, 7000 x the median spectrum,
which the heart-rate tracker reads as 120 /min). Chest bin by moving power, velocity of the PCA-combined chest signal
over the whole recording (at most 600 s), spectrum zero-padded x8; per line k Hz (k = 1..4) the peak / median of a
+-0.3 Hz band and its -3 dB width. A line counts as an artefact when it is narrower than 20 mHz and > 100 x median.
-> results/spbench/line_scan.csv"""
import torch  # noqa: F401  (before numpy on this PC)
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from run_archive_qc import recordings  # noqa: E402

from radarpipe.dsp import heart_rate as HR  # noqa: E402
from radarpipe.spbench import adc, est  # noqa: E402

OUT = Path("results/spbench/line_scan.csv")


def main():
    rows = []
    for d, rec in recordings():
        fs = rec.config.frame_rate_hz
        n = int(min(rec.num_frames, 600 * fs))
        c = adc.range_variants(d, names=("D0",), frames=n)["D0"]
        x = c["rF"].astype(np.complex128)
        b = est.chest_bin(x, c["r"], "motion")
        v = np.gradient(HR.body_signals(x[:, :, b:b + 1], c["lam"]), axis=1)[0]
        fr = np.fft.rfftfreq(8 * len(v), 1 / fs)
        P = np.abs(np.fft.rfft(v * np.hanning(len(v)), 8 * len(v))) ** 2
        row = {"folder": str(d), "seconds": len(v) / fs}
        for k in (1, 2, 3, 4):
            m = np.abs(fr - k) <= 0.3
            j = int(np.argmax(P[m]))
            half = P[m] >= P[m][j] / 2
            row |= {f"f{k}_hz": float(fr[m][j]), f"f{k}_ratio": float(P[m][j] / np.median(P[m])),
                    f"f{k}_width_mhz": float(1000 * (fr[m][half].max() - fr[m][half].min()))}
        row["artefact_lines"] = sum(1 for k in (1, 2, 3, 4) if abs(row[f"f{k}_hz"] - k) < 0.005
                                    and row[f"f{k}_width_mhz"] < 20 and row[f"f{k}_ratio"] > 100)
        rows.append(row)
        print(Path(d).name[:40], "lines at k Hz:", row["artefact_lines"],
              {k: round(row[f"f{k}_ratio"]) for k in (1, 2, 3, 4)}, flush=True)
    T = pd.DataFrame(rows)
    T.to_csv(OUT, index=False)
    print("recordings with >= 2 artefact lines:", int((T.artefact_lines >= 2).sum()), "of", len(T))


if __name__ == "__main__":
    main()
