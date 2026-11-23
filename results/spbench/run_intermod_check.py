"""Survey hypothesis (04/11): in the two sessions where the radar reads ~75 /min against an H10 of ~95 (Farchan, Phuc),
is the radar locked on the intermodulation product f_heart - f_breath (the phase is a nonlinear function of the
displacement), i.e. radar + breathing rate = H10? Per 30-s window: H10 rate, SP1 radar rate (spbench est), radar
breathing rate (est._resp_rate on the same signals), and the gap H10 - radar against the breathing rate. Controls:
Tin (90 /min, read correctly), Leon, Ha. -> results/spbench/intermod_check.csv"""
import torch  # noqa: F401  (before numpy on this PC)
from pathlib import Path

import numpy as np
import pandas as pd

from radarpipe.bpstudy.sp import h10_reference
from radarpipe.spbench import adc, est
from radarpipe.spbench.bench2 import SP1

FOLDERS = [Path("recordings/5min") / n for n in ("20261103_Farchan_lan1", "20261104_Phuc_lan1", "20261103_Tin_lan1",
                                                 "20261103_Leon_lan1", "20261104_Ha_lan1")]


def main():
    rows = []
    for f in FOLDERS:
        rec = adc.recording(f)
        fs = rec.config.frame_rate_hz
        c = adc.range_variants(f, names=("D0",))["D0"]
        ref = h10_reference(f)
        W = int(30 * fs)
        for s in range(0, len(c["rF"]) - W + 1, int(10 * fs)):
            t0 = s / fs
            beats = ref[(ref.t >= t0) & (ref.t < t0 + 30)]
            if len(beats) < 10:
                continue
            x = c["rF"][s:s + W].astype(np.complex128)
            bpm, _ = est.estimate(x, c["r"], c["lam"], fs, **SP1)
            b = est.chest_bin(x, c["r"], "motion")
            D = est.signals(x[:, :, max(0, b - 3):b + 4], c["lam"], "circle")
            br = 60 * est._resp_rate(D, fs)
            rows.append({"recording": f.name, "t0": t0, "h10": 60000 / beats.rr_ms.mean(), "radar": bpm, "breath": br})
        print(f.name, flush=True)
    T = pd.DataFrame(rows)
    T["gap"] = T.h10 - T.radar
    T["gap_minus_breath"] = T.gap - T.breath
    T.to_csv("results/spbench/intermod_check.csv", index=False)
    pd.set_option("display.width", 200)
    print(T.groupby("recording")[["h10", "radar", "breath", "gap", "gap_minus_breath"]].median().round(1).to_string())
    for r, G in T.groupby("recording"):
        print(r, "corr(gap, breath) =", round(float(np.corrcoef(G.gap, G.breath)[0, 1]), 2),
              "| windows with |gap - breath| < 3:", int((G.gap_minus_breath.abs() < 3).sum()), "/", len(G))


if __name__ == "__main__":
    main()
