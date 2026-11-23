"""Range FFT, Doppler FFT, clutter removal: pure functions on ndarray (no I/O, no plotting).

Array convention: [frame, chirp, rx, sample] for ADC and [frame, chirp, rx, range_bin] after the
range FFT. After TX separation: [frame, loop, tx, rx, range_bin].
"""
from __future__ import annotations

import numpy as np
from scipy import fft as sfft
from scipy.signal import get_window

EPS = 1e-12


def windowed(x: np.ndarray, axis: int, kind: str = "hann") -> np.ndarray:
    """Multiply x by a window along `axis`, normalised to unit coherent gain."""
    w = get_window(kind, x.shape[axis]).astype(np.float32)
    w /= w.sum()
    shape = [1] * x.ndim
    shape[axis] = -1
    return x * w.reshape(shape)


def range_fft(adc: np.ndarray, bins: int | None = None, window: str = "hann") -> np.ndarray:
    """Range FFT over samples, first `bins` bins (default all; pass `config.num_range_bins`).
    For complex ADC the beat tones are positive frequencies, so all N bins are real ranges
    (0 .. max_range); a real ADC only has N/2."""
    spectrum = sfft.fft(windowed(adc, -1, window), axis=-1, workers=-1)     # all cores
    return spectrum[..., :bins]


def to_db(x: np.ndarray) -> np.ndarray:
    """20*log10|x| for complex amplitudes."""
    return 20 * np.log10(np.abs(x) + EPS)


def interpolate_peak(y: np.ndarray, i: int) -> float:
    """Sub-sample position of the extremum at index i: vertex of the parabola through
    y[i-1], y[i], y[i+1] (use log power for a spectral peak). Returns i at the edges or when the
    three points are collinear."""
    if 0 < i < len(y) - 1:
        a, b, c = float(y[i - 1]), float(y[i]), float(y[i + 1])
        den = a - 2 * b + c
        if abs(den) > 1e-12:
            return i + float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))
    return float(i)


def power_db(p: np.ndarray) -> np.ndarray:
    """10*log10(p) for powers."""
    return 10 * np.log10(p + EPS)


def remove_static(x: np.ndarray, axis: int) -> np.ndarray:
    """Static clutter removal: subtract the mean along `axis` (slow time)."""
    return x - x.mean(axis=axis, keepdims=True)


def split_tx(range_cube: np.ndarray, chirps_per_loop: int) -> np.ndarray:
    """[frame, chirp, rx, bin] -> [frame, loop, tx, rx, bin] for TDM-MIMO chirp ordering."""
    frames, chirps, rx, bins = range_cube.shape
    return range_cube.reshape(frames, chirps // chirps_per_loop, chirps_per_loop, rx, bins)


def doppler_fft(loop_cube: np.ndarray, window: str = "hann") -> np.ndarray:
    """Doppler FFT over loops (axis 1), zero velocity in the centre (fftshift)."""
    spectrum = sfft.fft(windowed(loop_cube, 1, window), axis=1, workers=-1)
    return np.fft.fftshift(spectrum, axes=1)


def noncoherent_power(rd_cube: np.ndarray) -> np.ndarray:
    """[frame, doppler, tx, rx, bin] -> [frame, doppler, bin]: mean |X|^2 over virtual antennas."""
    return (np.abs(rd_cube) ** 2).mean(axis=(2, 3))


def velocity_axis(num_loops: int, max_velocity: float) -> np.ndarray:
    """Velocity of each fftshift-ed Doppler bin: bin k -> (k - L/2) * 2*v_max/L."""
    return (np.arange(num_loops) - num_loops // 2) * (2 * max_velocity / num_loops)
