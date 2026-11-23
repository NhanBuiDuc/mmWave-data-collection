"""Cardiac systolic / diastolic timing (CardiacDuration 2025): a CHEST method.

Chest velocity 8-30 Hz -> integrated STFT energy 5-30 Hz (two peaks per beat: valve events)
-> systolic / diastolic time, IBI, pulse width at 25 % -> calibrated regression. The paper's
HSMM / U-Net segmentation needs ECG labels; an unsupervised S1/S2 rule replaces it.
"""
from __future__ import annotations

import numpy as np

from radarpipe.bp import beats as bt
from radarpipe.bp import features as ft
from radarpipe.bp import signal as sig
from radarpipe.pipeline.bp.estimate import ESTIMATE
from radarpipe.pipeline.bp.front import FRONT
from radarpipe.pipeline.bp.registry import CHEST, Algorithm, register
from radarpipe.pipeline.stage import Stage
from radarpipe.viz import bp_plots as plots


def _integrated(ctx) -> dict:
    fs, p = ctx["fs"], ctx["params"]
    if fs < 70:
        raise ValueError(f"timing needs >= 70 Hz slow time (8-30 Hz band); this recording has {fs:.0f} Hz")
    disp = ctx["sites"]["target"].displacement_mm
    hf = sig.bandpass(sig.derivative(disp, fs, order=1), fs, p["vibration_band"])
    rate = sig.dominant_rate_hz(sig.bandpass(disp, fs, (0.8, 3.0)), fs)
    return {"vibration": hf, "integrated": sig.integrated_spectrum(hf, fs, p["spectrum_band"]),
            "beat_period_s": 1 / rate}


def _median(x: np.ndarray) -> float:
    return float(np.median(x)) if len(x) else float("nan")


def _timing(ctx) -> dict:
    fs = ctx["fs"]
    timing = ft.cardiac_timing(ctx["integrated"], fs, ctx["beat_period_s"])
    pulse = sig.bandpass(ctx["sites"]["target"].displacement_mm, fs, (0.5, 2.0))
    feet = bt.feet_before(pulse, bt.detect_peaks(pulse, fs), fs)
    widths = np.array([ft.pulse_width(b, fs, 0.25) for b in bt.segment(pulse, feet, int(0.3 * fs))])
    ok = np.isfinite(timing.systolic_s) & (timing.systolic_s > 0) & (timing.diastolic_s > 0)
    feats = {"systolic_s": _median(timing.systolic_s[ok]), "diastolic_s": _median(timing.diastolic_s[ok]),
             "ibi_s": _median(timing.ibi_s), "pw25_s": _median(widths), "beats": float(ok.sum())}
    feats["hr_bpm"] = 60 / feats["ibi_s"]
    return {"timing": timing, "bp_features": feats}


register(Algorithm(
    "bp-timing", "Cardiac systolic / diastolic timing", "CardiacDuration 2025", CHEST,
    [*FRONT,
     Stage("integrated_spectrum", "Integrated high-frequency spectrum", _integrated, plots.integrated_spectrum),
     Stage("cardiac_timing", "Systolic / diastolic timing", _timing, plots.cardiac_timing,
           lambda c: {k: round(v, 4) for k, v in c["bp_features"].items()}),
     ESTIMATE],
    "regression", 100.0, ("systolic_s", "diastolic_s", "pw25_s", "hr_bpm"), ("identity",) * 4,
    params={"vibration_band": (8.0, 30.0), "spectrum_band": (5.0, 30.0)}))
