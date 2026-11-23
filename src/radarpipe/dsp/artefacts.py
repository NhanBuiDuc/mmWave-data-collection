"""Strictly periodic line artefacts in the chest signal.

Found in sessions/20261005_Nhan_lan1 (results/spbench/FINDINGS.md): lines at exactly 1, 2, 3, 4 Hz, a few mHz wide
and thousands of times the spectrum around them, from something that repeats once a second (equipment in the room
or a once-a-second glitch of that day's recording chain). The heart-rate tracker reads the 2-Hz line as 120 /min with
a HIGH confidence, so the weak-heartbeat flag does not catch it; this check does.

`remove_lines` takes the lines out of the body's displacements before the heart rate is estimated. In a 20-s window
the artefact, as strong as the heartbeat, rises only 10-130 x above the band per signal, so it uses a lower ratio
over many signals (results/spbench/run_line_gate_sweep.py: no window of the 11 H10 recordings flagged, also none
with a heart rate within 1 /min of 60, while 68 % of the windows with Nhan_lan1's artefact added are).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

LINES_HZ = (1.0, 2.0, 3.0, 4.0)    # multiples of 1 Hz
TOLERANCE_HZ = 0.01                 # the peak must sit this close to k Hz
MIN_RATIO = 100.0                   # peak power / median power of the +-0.3 Hz band around it, outside the main lobe
MAIN_LOBE = 2.5                     # / window length (s): the part of the band left out of the median
MIN_LINES = 2                       # an artefact shows at least two of the lines
REMOVE_RATIO = 10.0                 # remove_lines: line ratio per signal ...
REMOVE_SHARE = 0.1                  # ... in at least this share of the signals
HARMONICS = 8                       # remove_lines: sinusoids at k * f0, k = 1..8


@lru_cache(maxsize=8)
def _band_dft(n: int, fs: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(frequencies, line index, [n, F] Hann-windowed DFT basis) of the bins of an 8 x zero-padded FFT within +-0.3 Hz
    of every line below fs / 2: the same numbers as that FFT, only the bins that are looked at (6 x faster)."""
    fr = np.fft.rfftfreq(8 * n, 1 / fs)
    keep = [np.flatnonzero(np.abs(fr - k) <= 0.3) for k in LINES_HZ if k < fs / 2]
    idx = np.concatenate(keep)
    line = np.concatenate([np.full(len(b), i) for i, b in enumerate(keep)])
    basis = np.hanning(n)[:, None] * np.exp(-2j * np.pi * np.outer(np.arange(n), idx / (8 * n)))
    return fr[idx], line, basis


def _lines(displacements: np.ndarray, fs: float, min_ratio: float) -> tuple[np.ndarray, np.ndarray, tuple]:
    """Per signal of [signal, frame]: (lines found, largest ratio), and (frequencies, line index, summed power)."""
    v = np.gradient(np.asarray(displacements, float), axis=1)
    fr, line, basis = _band_dft(v.shape[1], float(fs))
    p = np.abs((v - v.mean(1, keepdims=True)) @ basis) ** 2                      # [signal, F]
    lobe = MAIN_LOBE * fs / v.shape[1]
    lines, largest = np.zeros(len(v), int), np.zeros(len(v))
    for i, k in enumerate(k for k in LINES_HZ if k < fs / 2):
        band = line == i
        ring = band & (np.abs(fr - k) >= lobe)
        if not ring.any():
            continue
        pb = p[:, band]
        j = pb.argmax(1)
        ratio = pb[np.arange(len(pb)), j] / (np.median(p[:, ring], axis=1) + 1e-30)
        lines += (np.abs(fr[band][j] - k) <= TOLERANCE_HZ) & (ratio >= min_ratio)
        largest = np.maximum(largest, ratio)
    return lines, largest, (fr, line, p.sum(0))


def line_artefacts(displacement: np.ndarray, fs: float, min_ratio: float = MIN_RATIO) -> tuple[int, float]:  # quality-ok: archive QC, results/spbench/run_line_detector.py
    """(number of lines at exact multiples of 1 Hz, the largest peak / band-median ratio) of one displacement
    signal (mm) of a few tens of seconds. The velocity is analysed, as dsp.heart_rate does. The Hann main lobe of a
    line (+-2 / window length) is left out of the median: in a 20-s window it covers most of the +-0.3 Hz band."""
    lines, largest, _ = _lines(np.asarray(displacement, float)[None], fs, min_ratio)
    return int(lines[0]), float(largest[0])


def remove_lines(displacements: np.ndarray, fs: float) -> tuple[np.ndarray, bool]:
    """[signal, frame] displacements -> (the same without the line artefact, whether one was found). Found when at
    least REMOVE_SHARE of the signals show MIN_LINES lines at REMOVE_RATIO; then f0 is the peak of the summed
    velocity spectrum within 1 Hz +- TOLERANCE_HZ and the sinusoids at k * f0 are fitted by least squares and
    subtracted from every signal (no filter transient in a short window)."""
    D = np.asarray(displacements, float)
    lines, _, (fr, _, p) = _lines(D, fs, REMOVE_RATIO)
    if np.mean(lines >= MIN_LINES) < REMOVE_SHARE:
        return displacements, False
    n = D.shape[1]
    near = np.abs(fr - LINES_HZ[0]) <= TOLERANCE_HZ
    f0 = fr[near][np.argmax(p[near])]
    t = np.arange(n) / fs
    ks = [k for k in range(1, HARMONICS + 1) if k * f0 < fs / 2]
    B = np.column_stack([np.ones(n)] + [g(2 * np.pi * k * f0 * t) for k in ks for g in (np.cos, np.sin)])
    coef = np.linalg.lstsq(B, D.T, rcond=None)[0]
    coef[0] = 0                                                   # keep each signal's mean
    return D - (B @ coef).T, True
