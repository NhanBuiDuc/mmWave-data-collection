"""Radar physiological features of every study window, on the 200-Hz cube (no down-sampling before the
displacement; the heart-rate estimator decimates internally as it always does):

    chest bin   largest moving power in 0.30-0.70 m over the window (dsp.slowtime.moving_power)
    disp        chest displacement of the window (dsp.slowtime.site_signal: principal antenna combination, Taubin
                circle centre, unwrapped phase, mm, detrended)
    hr_bpm      dsp.heart_rate.estimate on the chest bin and its neighbours, band 0.8-2.0 Hz (median of the last 10 s)
    rr_bpm      dsp.vitals.breathing_and_heart(disp).breath
    disp_p2p    peak-to-peak displacement (mm)
    card_rms    RMS of disp band-passed 0.8-3 Hz (um)
    hf_ratio    log10 energy 5-20 Hz / energy 0.8-3 Hz of disp (the part only 200-Hz data hold)
    chest_m     range of the chest bin
Frames that never came are replaced by the static phasor of the recording, as in the maps.
"""
from __future__ import annotations

import numpy as np

from radarpipe.bpstudy import maps
from radarpipe.dsp import heart_rate, slowtime, vitals
from radarpipe.dsp.filters import bandpass

NAMES = ("hr_bpm", "rr_bpm", "disp_p2p", "card_rms", "hf_ratio", "chest_m")
GATE_M = (0.30, 0.70)


def window_features(cube: dict) -> np.ndarray:
    """[n windows, len(NAMES)] for the windows of maps.windows(cube) (same starts)."""
    rF, valid, fs, lam = cube["rF"], ~cube["invalid"], float(cube["fs"]), float(cube["lam"])
    r = cube["rBins"]
    gate = np.flatnonzero((r >= GATE_M[0]) & (r <= GATE_M[1]))
    static = rF[valid].mean(0)
    W, step = int(round(maps.WIN_S * fs)), int(round(maps.STEP_S * fs))
    out = []
    for s in range(0, len(rF) - W + 1, step):
        x = rF[s:s + W].astype(np.complex128)                         # float32 overflows in the Taubin fit
        x[~valid[s:s + W]] = static                                  # (v2 cfg: |rF| ~ 2e5, 4th moments)
        try:
            out.append(_one(x, gate, r, fs, lam))
        except (ValueError, np.linalg.LinAlgError):                  # a degenerate I/Q arc: no features, kept as NaN
            out.append([np.nan] * len(NAMES))
    return np.array(out)


def _one(x: np.ndarray, gate: np.ndarray, r: np.ndarray, fs: float, lam: float) -> list:
    power = slowtime.moving_power(x)
    b = int(gate[np.argmax(power[gate])])
    disp = slowtime.site_signal(x[:, :, b], lam)[3]
    lo, hi = heart_rate.body_bins(b, x.shape[2])
    hr = heart_rate.estimate(x[:, :, lo:hi], fs, lam, report_s=10.0, band=heart_rate.RESTING_BAND_HZ)
    rr = vitals.breathing_and_heart(disp, fs).breath.bpm
    card = bandpass(disp, fs, (0.8, 3.0))
    hf = bandpass(disp, fs, (5.0, 20.0))
    return [np.nan if hr is None else hr.bpm, rr, float(np.ptp(disp)), float(np.sqrt(np.mean(card ** 2)) * 1e3),
            float(np.log10((np.mean(hf ** 2) + 1e-18) / (np.mean(card ** 2) + 1e-18))), float(r[b])]


MC_NAMES = ("hr_bpm", "disp_p2p_med", "card_rms_med", "hf_ratio_med", "card_rms_iqr", "resp_rms_med")


def window_features_mc(cube: dict) -> np.ndarray:  # quality-ok: called from results/bpstudy scripts
    """Multi-channel features (SP_FINDINGS.md: demodulate every antenna x bin on its own, fuse afterwards): the chest
    bin and its neighbours x 12 virtual channels = 36 signals, each Taubin-centred, unwrapped, mm, detrended; per
    window the median over the signals of p2p, cardiac RMS (0.8-3 Hz), 5-20 / 0.8-3 Hz energy ratio, breathing RMS
    (0.1-0.6 Hz), the inter-quartile range of the cardiac RMS, and the multi-signal heart rate."""
    rF, valid, fs, lam, r = cube["rF"], ~cube["invalid"], float(cube["fs"]), float(cube["lam"]), cube["rBins"]
    gate = np.flatnonzero((r >= GATE_M[0]) & (r <= GATE_M[1]))
    static = rF[valid].mean(0)
    W, step = int(round(maps.WIN_S * fs)), int(round(maps.STEP_S * fs))
    out = []
    for s0 in range(0, len(rF) - W + 1, step):
        x = rF[s0:s0 + W].astype(np.complex128)
        x[~valid[s0:s0 + W]] = static
        try:
            b = int(gate[np.argmax(slowtime.moving_power(x)[gate])])
            lo, hi = heart_rate.body_bins(b, x.shape[2])
            D = heart_rate.body_signals(x[:, :, lo:hi], lam)               # [signals, W] mm
            card = bandpass(D, fs, (0.8, 3.0))
            hf = bandpass(D, fs, (5.0, 20.0))
            resp = bandpass(D, fs, (0.1, 0.6))
            crms = np.sqrt((card ** 2).mean(1))
            est = heart_rate.estimate(x[:, :, lo:hi], fs, lam, report_s=10.0, band=heart_rate.RESTING_BAND_HZ)
            out.append([np.nan if est is None else est.bpm, float(np.median(np.ptp(D, 1))), float(np.median(crms) * 1e3),
                        float(np.median(np.log10(((hf ** 2).mean(1) + 1e-18) / ((card ** 2).mean(1) + 1e-18)))),
                        float((np.percentile(crms, 75) - np.percentile(crms, 25)) * 1e3), float(np.median(np.sqrt((resp ** 2).mean(1))))])
        except (ValueError, np.linalg.LinAlgError):
            out.append([np.nan] * len(MC_NAMES))
    return np.array(out)
