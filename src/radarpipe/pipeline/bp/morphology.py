"""Radial pulse-wave morphology (Vysotskaya 2023, Singh 2023 AUC, mmBP 2022): a WRIST method.

Pulse band 0.75-5 Hz, polarity fix, foot-to-foot beats, template SQI (r >= 0.8), then per-beat
shape features (SUT, DT, SW/DW widths, half-level area, mmBP ratios) -> calibrated regression.
The features describe an arterial pressure wave; on a chest they only describe wall motion.
"""
from __future__ import annotations

import numpy as np

from radarpipe.bp import beats as bt
from radarpipe.bp import features as ft
from radarpipe.bp import signal as sig
from radarpipe.pipeline.bp.estimate import ESTIMATE
from radarpipe.pipeline.bp.front import FRONT
from radarpipe.pipeline.bp.registry import WRIST, Algorithm, register
from radarpipe.pipeline.stage import Stage
from radarpipe.viz import bp_plots as plots


def pulse_beats(ctx) -> dict:
    fs, p = ctx["fs"], ctx["params"]
    x, flipped = bt.fix_polarity(sig.bandpass(ctx["sites"]["target"].displacement_mm, fs, p["pulse_band"]), fs)
    peaks = bt.detect_peaks(x, fs)
    feet = bt.feet_before(x, peaks, fs)
    beats = bt.segment(x, feet, min_len=int(0.3 * fs))
    r, template = bt.template_correlation(beats)
    return {"pulse": x, "pulse_flipped": flipped, "pulse_peaks": peaks, "pulse_feet": feet, "beats": beats,
            "beat_r": r, "beat_template": template, "beat_ok": r >= p["beat_min_r"]}


def _features(ctx) -> dict:
    fs = ctx["fs"]
    rows = [{**ft.pulse_wave_features(b, fs), "half_area_s": ft.half_level_area(b, fs), "pw25_s": ft.pulse_width(b, fs),
             **ft.mmbp_features(b, fs), "ibi_s": len(b) / fs}
            for b, ok in zip(ctx["beats"], ctx["beat_ok"]) if ok]
    ft.relative_amplitude(rows)
    feats = ft.aggregate(rows)
    if feats:
        feats["hr_bpm"] = 60 / feats["ibi_s"]
    feats["beats"] = float(len(rows))
    return {"beat_features": rows, "bp_features": feats}


register(Algorithm(
    "bp-morphology", "Radial pulse-wave morphology", "Vysotskaya 2023, Singh 2023 (AUC), mmBP 2022", WRIST,
    [*FRONT,
     Stage("pulse_beats", "Pulse wave and beat quality", pulse_beats, plots.pulse_beats,
           lambda c: {"beats": len(c["beats"]), "beats_kept": int(np.sum(c["beat_ok"]))}),
     Stage("morphology", "Pulse-wave features", _features, plots.morphology,
           lambda c: {"features": len(c["bp_features"])}),
     ESTIMATE],
    "regression", 100.0, ("sut_s", "dt_s", "sw50_s", "dw50_s", "half_area_s", "hr_bpm"), ("identity",) * 6,
    params={"pulse_band": (0.75, 5.0), "beat_min_r": 0.8}))
