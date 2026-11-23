"""Beat-timing reference from the Polar H10 (there is no ECG in these recordings).

The belt sends the RR intervals of its ECG R-peaks (1/1024 s resolution). Their SUM is exact, only the origin is not:
a packet arrives 1.5-3 s after the beats it carries (h10.sync.REPORT_DELAY_S = 2.3 s median). So:
    1 beats of a run of packets without a gap are placed by the cumulative sum of their RR intervals;
    2 the run's origin = median over its packets of (arrival - REPORT_DELAY_S - cumulative time of the packet's last beat);
    3 in every analysis window the remaining constant offset delta (|delta| <= 1 s) is fitted to the radar beats:
      delta maximises the number of H10 beats with a radar beat within +-TOL_S.
What this gives: HR / IBI agreement, beat detection sensitivity and PPV, the timing jitter of the radar beats around
the R-peaks (SD after delta). What it cannot give: the absolute R-peak -> chest-motion delay (it is inside delta), so
the guidelines' group C (ECG-radar timing) is not measurable with this reference.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from radarpipe.h10.sync import HR_PACKET_GAP_S, REPORT_DELAY_S

TOL_S = 0.15


def beat_times(folder: Path) -> np.ndarray:
    """R-peak times of the belt on the radar time axis (s from radar frame 0), before the per-window delta."""
    h = pd.read_csv(Path(folder) / "h10" / "hr.csv")
    h = h[h.radar_t_s.notna()].sort_values("radar_t_s")
    out, run, anchors = [], [], []
    last_arrival = None

    def close():
        if run:
            t = np.cumsum([r for r, _ in run])
            ends = [(i, a) for i, (_, a) in enumerate(run) if a is not None]
            off = np.median([a - REPORT_DELAY_S - t[i] for i, a in ends])
            out.extend((t + off).tolist())

    for _, r in h.iterrows():
        rr = [float(v) / 1000.0 for v in str(r.h10_rr_ms).replace(";", " ").split() if v.replace(".", "", 1).isdigit()]
        if not rr:
            continue
        if last_arrival is not None and r.radar_t_s - last_arrival > 2 * HR_PACKET_GAP_S:
            close()
            run = []
        for i, v in enumerate(rr):
            run.append((v, float(r.radar_t_s) if i == len(rr) - 1 else None))
        last_arrival = float(r.radar_t_s)
    close()
    return np.array(sorted(out))


def align(radar_t: np.ndarray, h10_t: np.ndarray, t0: float, t1: float) -> dict:
    """Window [t0, t1): fit delta, then agreement metrics."""
    H = h10_t[(h10_t >= t0 + 1) & (h10_t < t1 - 1)]
    R = radar_t[(radar_t >= t0) & (radar_t < t1)]
    if len(H) < 5 or len(R) < 5:
        return {"n_h10": len(H), "n_radar": len(R)}
    best = (-1, 0.0)
    for delta in np.arange(-1.0, 1.0001, 0.005):
        d = np.abs(H[:, None] + delta - R[None]).min(1)
        n = int((d <= TOL_S).sum())
        if n > best[0] or (n == best[0] and abs(delta) < abs(best[1])):
            best = (n, delta)
    n, delta = best
    j = np.abs(H[:, None] + delta - R[None]).argmin(1)
    resid = R[j] - (H + delta)
    ok = np.abs(resid) <= TOL_S
    ibi_r = np.diff(R)
    ibi_h = np.diff(H)
    return {"n_h10": len(H), "n_radar": len(R), "delta_s": float(delta), "sensitivity": float(ok.mean()),
            "ppv": float(len(np.unique(j[ok])) / len(R)), "jitter_ms": float(np.std(resid[ok]) * 1e3) if ok.sum() > 2 else np.nan,
            "hr_radar": float(60 / np.median(ibi_r)), "hr_h10": float(60 / np.median(ibi_h)),
            "hr_err": float(abs(60 / np.median(ibi_r) - 60 / np.median(ibi_h)))}
