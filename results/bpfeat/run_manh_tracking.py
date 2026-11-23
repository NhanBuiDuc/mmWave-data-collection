"""Tracking within one session (one-point calibration): Manh's session (recordings/sessions/20261005_Manh_lan1, old
radar config, 7 Omron readings, SBP 98-114) is the only labelled session where BP moves. Radar heart rate (spbench SP4
and SP5 = SP4 + |s''|, E0) of the 60 s just before each cuff (no H10 in this session) against the readings; and
calibrated prediction of readings 2-7 from reading 1: carry-forward vs reading 1 + slope * (HR - HR at reading 1),
slope fixed from the literature (WHO-CARDIAC between-person 0.27 / 0.09; within-person HR-BP coupling is larger, so
also 0.5 / 0.3 as a second fixed choice). -> results/bpfeat/27_calibrated/manh_tracking.csv"""
import torch  # noqa: F401  (before numpy on this PC)
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
from radarpipe.bpstudy import data  # noqa: E402
from radarpipe.bpstudy.manifest import readings  # noqa: E402
from radarpipe.dsp import heart_rate, slowtime  # noqa: E402
from radarpipe.recorder.store import load_session  # noqa: E402
from radarpipe.spbench import adc, est  # noqa: E402
from radarpipe.spbench.bench2 import SP4, beam_weights  # noqa: E402

OUT = Path("results/bpfeat/27_calibrated")
F = Path("recordings/sessions/20261005_Manh_lan1")
W_S = 60.0


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    Rd = readings(load_session(F)).sort_values("cuff_start_time").reset_index(drop=True)
    c = data.cube(F)
    x, fs, lam, r = c["rF"].astype(np.complex128), float(c["fs"]), float(c["lam"]), c["rBins"]
    x[c["invalid"]] = x[~c["invalid"]].mean(0)
    beams = beam_weights(adc.recording(F).config, "grid63")
    prev_end = 0.0
    rows = []
    for i, q in Rd.iterrows():
        b = q.cuff_start_time
        a = max(prev_end, b - W_S)
        prev_end = (q.cuff_end_time if pd.notna(q.cuff_end_time) else b + 60) + 5.0
        seg = x[int(a * fs):int(b * fs)]
        row = {"reading": i + 1, "t": b, "win_s": b - a, "sbp": q.sbp, "dbp": q.dbp}
        if b - a < 20:
            rows.append(row)
            continue
        for n, kw in (("SP4", SP4 | {"beams": beams}), ("SP5", SP4 | {"beams": beams, "add_s2mag": True})):
            row[n], row[f"{n}_conf"] = est.estimate(seg, r, lam, fs, **{k: v for k, v in kw.items()})
        gate = np.flatnonzero((r >= 0.30) & (r <= 0.70))
        bb = int(gate[np.argmax(slowtime.moving_power(seg)[gate])])
        lo, hi = heart_rate.body_bins(bb, seg.shape[2])
        e = heart_rate.estimate(seg[:, :, lo:hi], fs, lam, band=heart_rate.RESTING_BAND_HZ)
        row["E0"] = e.bpm if e else np.nan
        rows.append(row)
        print(row, flush=True)
    D = pd.DataFrame(rows)
    for n in ("E0", "SP4", "SP5"):
        ok = D[n].notna()
        print(n, "spearman HR~SBP", round(stats.spearmanr(D[n][ok], D.sbp[ok])[0], 2), "HR~DBP", round(stats.spearmanr(D[n][ok], D.dbp[ok])[0], 2))
    D.to_csv(OUT / "manh_tracking.csv", index=False)
    base = D.iloc[0]
    for n in ("SP5", "E0"):
        for t, slopes in (("sbp", (0.0, 0.27, 0.5)), ("dbp", (0.0, 0.09, 0.3))):
            errs = {s: float(np.nanmean(np.abs(base[t] + s * (D[n].iloc[1:] - base[n]) - D[t].iloc[1:]))) for s in slopes}
            print(n, t, "calibrated on reading 1, MAE of readings 2-7 by slope:", {k: round(v, 2) for k, v in errs.items()})
    print(D.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
