"""Zero-phase filters, resampling and derivatives shared by every pipeline (pure scipy).

One implementation for the whole package: vitals, blood pressure and the live engine all call
these, so a change of filter design happens in one place.
"""
from __future__ import annotations

from fractions import Fraction
from functools import lru_cache

import numpy as np
from scipy import signal


@lru_cache(maxsize=64)
def _butter(order: int, cutoff: tuple[float, ...] | float, btype: str, fs: float) -> np.ndarray:
    """Second-order sections, cached: pipelines design the same filters over and over."""
    return signal.butter(order, cutoff, btype=btype, fs=fs, output="sos")


def bandpass(x: np.ndarray, fs: float, band: tuple[float, float], order: int = 4, axis: int = -1) -> np.ndarray:
    """Zero-phase Butterworth band-pass; the upper edge is clipped below Nyquist."""
    lo, hi = float(band[0]), float(min(band[1], 0.45 * fs))
    return signal.sosfiltfilt(_butter(order, (lo, hi), "bandpass", float(fs)), x, axis=axis)


def lowpass(x: np.ndarray, fs: float, cutoff: float, order: int = 4, axis: int = -1) -> np.ndarray:
    return signal.sosfiltfilt(_butter(order, float(min(cutoff, 0.45 * fs)), "lowpass", float(fs)), x, axis=axis)


def resample(x: np.ndarray, fs: float, fs_new: float, axis: int = -1) -> np.ndarray:
    """Polyphase resampling to fs_new (rational approximation of the ratio)."""
    if abs(fs - fs_new) < 1e-9:
        return np.asarray(x)
    ratio = Fraction(fs_new / fs).limit_denominator(1000)
    return signal.resample_poly(x, ratio.numerator, ratio.denominator, axis=axis)


def derivative(x: np.ndarray, fs: float, order: int = 1, window_s: float = 0.025) -> np.ndarray:
    """Savitzky-Golay derivative (noise-robust; used for SCG-like 2nd derivatives)."""
    n = max(int(round(window_s * fs)) | 1, 2 * order + 3)          # odd, longer than polyorder
    return signal.savgol_filter(x, n, max(order + 1, 3), deriv=order, delta=1 / fs)


def polynomial_detrend(x: np.ndarray, degree: int = 4) -> np.ndarray:
    t = np.linspace(-1, 1, len(x))
    return x - np.polyval(np.polyfit(t, x, degree), t)
