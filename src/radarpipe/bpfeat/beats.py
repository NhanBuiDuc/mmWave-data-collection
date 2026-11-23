"""Cardiac beat segmentation of a cardiac-band waveform c (mm, 0.8-8 Hz, native rate), guidelines section 3.

    1 primary peaks: local maxima at least 0.6 / f0 apart (f0 = the spectral heart rate of the waveform in 0.8-2.5 Hz),
      prominence at least 0.3 SD
    2 beat = waveform onset (lowest point between two primary peaks) to the next onset; duration kept in seconds
    3 landmarks (neutral names, chest motion is not an arterial pressure wave): onset, primary peak, maximum positive /
      negative slope (first derivative, Savitzky-Golay), largest curvature (second derivative)
    4 quality: duration within 0.6-1.6 x the median, amplitude within 0.3-3 x the median, correlation with the window's
      template (beats resampled to 100 points) >= 0.7; rejected beats are kept with their reason
    5 normalised beats: amplitude-normalised, resampled to 100 points (for morphology only; timing stays in seconds)
"""
from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks, savgol_filter

N_NORM = 100
CORR_MIN = 0.7


def heart_f0(c: np.ndarray, fs: float) -> float:
    f = np.fft.rfftfreq(len(c), 1 / fs)
    p = np.abs(np.fft.rfft(c * np.hanning(len(c))))
    band = (f >= 0.8) & (f <= 2.5)
    return float(f[band][np.argmax(p[band])])


def _resample(seg: np.ndarray, n: int = N_NORM) -> np.ndarray:
    return np.interp(np.linspace(0, len(seg) - 1, n), np.arange(len(seg)), seg)


def segment(c: np.ndarray, fs: float, f0: float | None = None, peaks: np.ndarray | None = None) -> dict:
    """`peaks`: beat locations found elsewhere (e.g. on a matched-filtered copy); the beats are cut from c."""
    f0 = f0 or heart_f0(c, fs)
    if peaks is None:
        peaks, _ = find_peaks(c, distance=max(1, int(0.6 / f0 * fs)), prominence=0.3 * np.std(c))
    else:                                                                  # snap each to the local maximum of c (+-60 ms)
        h = int(0.06 * fs)
        peaks = np.unique([int(p - h + np.argmax(c[max(0, p - h):p + h + 1])) if p >= h else int(np.argmax(c[:p + h + 1]))
                           for p in peaks])
    if len(peaks) < 3:
        return {"n": 0, "beats": [], "consistency": 0.0, "template": None, "f0": f0, "usable": 0.0}
    onsets = [int(peaks[i - 1] + np.argmin(c[peaks[i - 1]:peaks[i]])) for i in range(1, len(peaks))]
    d1 = savgol_filter(c, 11, 3, deriv=1, delta=1 / fs)
    d2 = savgol_filter(c, 21, 3, deriv=2, delta=1 / fs)
    beats = []
    for a, b in zip(onsets[:-1], onsets[1:]):
        seg = c[a:b]
        if len(seg) < 5:
            continue
        p = int(np.argmax(seg))
        beats.append({"onset": a, "end": b, "peak": a + p, "dur_s": (b - a) / fs, "amp": float(seg[p] - seg[0]),
                      "rise_s": p / fs, "fall_s": (len(seg) - p) / fs, "max_slope": float(d1[a:b].max()),
                      "min_slope": float(d1[a:b].min()), "max_d2": float(np.abs(d2[a:b]).max()),
                      "t_max_slope_s": int(np.argmax(d1[a:b])) / fs,
                      "width50_s": float((seg >= seg[0] + 0.5 * (seg[p] - seg[0])).sum() / fs),
                      "area": float(np.trapz(seg - seg.min()) / fs), "shape": _resample((seg - seg.min()) / (np.ptp(seg) + 1e-12))})
    if len(beats) < 3:
        return {"n": len(beats), "beats": beats, "consistency": 0.0, "template": None, "f0": f0, "usable": 0.0}
    S = np.array([b["shape"] for b in beats])
    template = np.median(S, 0)
    dur = np.array([b["dur_s"] for b in beats])
    amp = np.array([b["amp"] for b in beats])
    md, ma = np.median(dur), np.median(amp)
    for b, s in zip(beats, S):
        b["corr"] = float(np.corrcoef(s, template)[0, 1])
        reasons = []
        if not 0.6 * md <= b["dur_s"] <= 1.6 * md:
            reasons.append("duration")
        if not 0.3 * ma <= b["amp"] <= 3 * ma:
            reasons.append("amplitude")
        if b["corr"] < CORR_MIN:
            reasons.append("morphology")
        b["ok"], b["reject"] = not reasons, ",".join(reasons)
    good = [b for b in beats if b["ok"]]
    return {"n": len(beats), "beats": beats, "template": template, "f0": f0, "usable": len(good) / len(beats),
            "consistency": float(np.mean([b["corr"] for b in beats]))}
