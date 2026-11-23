"""Two-site pulse transit time (PolyPulse 2026, Singh 2023): heart -> wrist, physics BP models.

Radar under the wrist (~10 cm), tilted towards the chest (~50 cm): the two sites are separated by
range. Proximal = 2nd derivative of the chest displacement (SCG-like, aortic opening = maximum);
distal = the radial pulse, whose foot is found by the intersecting-tangent rule.
"""
from __future__ import annotations

import numpy as np

from radarpipe.bp import beats as bt
from radarpipe.bp import features as ft
from radarpipe.bp import signal as sig
from radarpipe.pipeline.bp.estimate import ESTIMATE
from radarpipe.pipeline.bp.front import FRONT
from radarpipe.pipeline.bp.registry import BOTH, Algorithm, register
from radarpipe.pipeline.stage import Stage
from radarpipe.viz import bp_plots as plots


def _signals(ctx) -> dict:
    fs, p = ctx["fs"], ctx["params"]
    chest = ctx["sites"]["proximal"].displacement_mm
    wrist = ctx["sites"]["distal"].displacement_mm
    prox = sig.derivative(sig.polynomial_detrend(sig.bandpass(chest, fs, p["proximal_band"]), 4), fs, order=2)
    dist = sig.polynomial_detrend(sig.bandpass(wrist, fs, p["distal_band"]), 4)
    dist, flipped = bt.fix_polarity(sig.lowpass(dist, fs, 10.0), fs)
    return {"proximal": prox, "distal": dist, "distal_flipped": flipped}


def _ptt(ctx) -> dict:
    fs, p = ctx["fs"], ctx["params"]
    tt = ft.transit_times(ctx["proximal"], ctx["distal"], fs, plausible_s=p["ptt_range_s"])
    ptt = ft.smoothed_median(tt.ptt_s, tt.keep)
    rr = float(np.median(np.diff(tt.distal_s))) if len(tt.distal_s) > 1 else float("nan")
    iqr = float(np.subtract(*np.nanpercentile(tt.ptt_s[tt.keep], [75, 25]))) if tt.keep.any() else np.nan
    return {"transit": tt, "bp_features": {"ptt_s": ptt, "hr_bpm": 60 / rr, "aptt_s": ptt ** 2 / rr,
                                           "beats": float(tt.keep.sum()), "ptt_iqr_s": iqr}}


register(Algorithm(
    "bp-ptt", "Heart-to-wrist pulse transit time", "PolyPulse 2026, Singh 2023, ISO review models", BOTH,
    [*FRONT,
     Stage("ptt_signals", "Proximal SCG / distal pulse", _signals, plots.ptt_signals),
     Stage("ptt", "Pulse transit time", _ptt, plots.ptt,
           lambda c: {"ptt_ms": round(c["bp_features"]["ptt_s"] * 1e3, 2), "beats": int(c["transit"].keep.sum())}),
     ESTIMATE],
    "regression", 200.0, ("ptt_s",), ("identity",),
    params={"sites": {"proximal": (0.30, 0.80), "distal": (0.05, 0.28)},
            "proximal_band": (0.5, 10.0), "distal_band": (0.5, 100.0), "ptt_range_s": (0.05, 0.35)}))
