"""Heartbeat detection, fiducial points and beat quality (shared by all BP algorithms).

Sources: AMPD (Scholkmann 2012, used by RF-BP and DualStageBP), intersecting-tangent foot
(PolyPulse reference sensors), aliased/PCA beat rejection (RF-BP), template correlation
(Vysotskaya 2023, TRCCBP), polarity fix (Bahmani 2025). "(ours)" marks unspecified choices.
"""
from __future__ import annotations

import numpy as np
from scipy import signal

from radarpipe.dsp.spectral import interpolate_peak

EPS = 1e-12


def ampd(x: np.ndarray, max_scale: int | None = None) -> np.ndarray:
    """Automatic multiscale-based peak detection. Returns peak indices.

    Local-maximum scalogram over scales 1..L, the scale with most maxima sets how many scales a
    point must be a maximum at. max_scale bounds memory/time (ours: 1.5 s of samples).
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    scales = min(max_scale or n // 2 - 1, n // 2 - 1)
    if scales < 1:
        return np.zeros(0, dtype=int)
    is_max = np.zeros((scales, n), dtype=bool)
    for k in range(1, scales + 1):
        is_max[k - 1, k:n - k] = (x[k:n - k] > x[:n - 2 * k]) & (x[k:n - k] > x[2 * k:])
    best = int(np.argmax(is_max.sum(axis=1))) + 1
    return np.flatnonzero(is_max[:best].all(axis=0))


def detect_peaks(x: np.ndarray, fs: float, max_rate_hz: float = 3.0, prominence: float = 0.3) -> np.ndarray:
    """Systolic peaks: find_peaks with a refractory period and a robust prominence (ours)."""
    scale = np.median(np.abs(x - np.median(x))) * 1.4826 + EPS
    peaks, _ = signal.find_peaks(x, distance=max(1, int(fs / max_rate_hz)), prominence=prominence * scale)
    return peaks


def feet_before(x: np.ndarray, peaks: np.ndarray, fs: float, max_back_s: float = 0.5) -> np.ndarray:
    """Pulse foot = minimum in the window before each peak (bounded by the previous peak)."""
    feet = []
    for i, p in enumerate(peaks):
        lo = max(peaks[i - 1] if i else 0, p - int(max_back_s * fs))
        feet.append(lo + int(np.argmin(x[lo:p + 1])))
    return np.array(feet, dtype=int)


def tangent_feet(x: np.ndarray, peaks: np.ndarray, fs: float) -> np.ndarray:
    """Intersecting-tangent foot (fractional samples): tangent at the steepest upstroke point
    meets the horizontal line through the preceding minimum."""
    dx = np.gradient(x) * fs
    feet = feet_before(x, peaks, fs)
    out = []
    for foot, peak in zip(feet, peaks):
        if peak - foot < 2:
            out.append(float(foot))
            continue
        k = foot + int(np.argmax(dx[foot:peak + 1]))
        slope = dx[k]
        out.append(k - (x[k] - x[foot]) / slope * fs if slope > 0 else float(foot))
    return np.array(out)


parabolic = interpolate_peak          # sub-sample extremum (one implementation: dsp/spectral.py)


def fix_polarity(x: np.ndarray, fs: float) -> tuple[np.ndarray, bool]:
    """Flip the pulse so the upstroke (foot -> peak) is shorter than the downstroke (ours rule
    for Bahmani 2025's inversion check). Returns (signal, flipped)."""
    def rise_fraction(y):
        peaks = detect_peaks(y, fs)
        if len(peaks) < 3:
            return 0.5
        feet = feet_before(y, peaks, fs)
        period = np.median(np.diff(peaks))
        return float(np.median((peaks - feet) / period))
    flipped = rise_fraction(-x) < rise_fraction(x)
    return (-x if flipped else x), bool(flipped)


def segment(x: np.ndarray, boundaries: np.ndarray, min_len: int = 3) -> list[np.ndarray]:
    """Beats between consecutive boundary indices (e.g. feet)."""
    return [x[a:b] for a, b in zip(boundaries[:-1], boundaries[1:]) if b - a >= min_len]


def normalise(beat: np.ndarray, length: int = 100) -> np.ndarray:
    """Resample a beat to a fixed length and scale it to [0, 1]."""
    t = np.linspace(0, 1, len(beat))
    y = np.interp(np.linspace(0, 1, length), t, beat)
    return (y - y.min()) / (np.ptp(y) + EPS)


def template_correlation(beats: list[np.ndarray], template: np.ndarray | None = None,
                         length: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """Pearson r of every normalised beat with a template (median beat if none given)."""
    if not beats:
        return np.zeros(0), np.zeros(length)
    stack = np.array([normalise(b, length) for b in beats])
    template = np.median(stack, axis=0) if template is None else template
    r = np.array([np.corrcoef(b, template)[0, 1] for b in stack])
    return np.nan_to_num(r), template


def interval_ok(peaks: np.ndarray, samples_per_beat: float, tolerance: float = 0.25) -> np.ndarray:
    """RF-BP aliased-peak rejection: the spacing to the next peak must match the pulse period
    from the spectrum (tolerance ours)."""
    ok = np.ones(len(peaks), dtype=bool)
    spacing = np.diff(peaks)
    ok[:-1] &= np.abs(spacing - samples_per_beat) <= tolerance * samples_per_beat
    ok[1:] &= np.abs(spacing - samples_per_beat) <= tolerance * samples_per_beat
    return ok


def pca_similarity(x: np.ndarray, peaks: np.ndarray, half_width: int) -> np.ndarray:
    """RF-BP deformed-peak rejection: cosine similarity of the window around each peak with the
    first principal component of all windows (sign aligned to the mean). NaN at the edges."""
    sim = np.full(len(peaks), np.nan)
    idx = [i for i, p in enumerate(peaks) if p - half_width >= 0 and p + half_width < len(x)]
    if len(idx) < 2:
        return sim
    windows = np.array([x[peaks[i] - half_width: peaks[i] + half_width] for i in idx])
    _, _, vt = np.linalg.svd(windows, full_matrices=False)
    pc = vt[0] if vt[0] @ windows.mean(axis=0) >= 0 else -vt[0]
    sim[idx] = windows @ pc / (np.linalg.norm(windows, axis=1) * np.linalg.norm(pc) + EPS)
    return sim
