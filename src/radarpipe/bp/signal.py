"""Pulse-signal processing shared by every blood-pressure algorithm (pure numpy/scipy).

What the BP papers add on top of the generic slow-time DSP: the body `Site`, VMD and the
integrated high-frequency spectrum. The generic part (virtual channels, DC correction,
displacement, periodicity) lives in radarpipe.dsp.slowtime and the filters in
radarpipe.dsp.filters; both are re-exported here so algorithm code keeps one import.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal

from radarpipe.dsp.filters import bandpass, derivative, lowpass, polynomial_detrend, resample  # noqa: F401
from radarpipe.dsp.slowtime import (  # noqa: F401
    autocorrelation, circle_fit, displacement_mm, dominant_rate_hz, ellipse_to_circle, moving_power, periodicity,
    principal_vector, site_signal, stationarity, virtual_channels)

EPS = 1e-12


# ------------------------------------------------------------------ sites
@dataclass
class Site:
    """One body site selected in the range cube and its displacement signal."""
    name: str
    bin: int
    range_m: float
    azimuth_deg: float           # direction of the moving reflector (dsp/angle.py conventions)
    elevation_deg: float
    iq: np.ndarray               # combined complex slow-time signal [frame]
    centre: complex              # circle-fit centre (static reflection)
    radius: float
    displacement_mm: np.ndarray  # detrended, DC-corrected displacement [frame]
    periodicity: np.ndarray      # score of every candidate bin in the search window
    candidates: np.ndarray       # candidate bins


# ------------------------------------------------------------------ decompositions
def vmd(x: np.ndarray, fs: float, k: int = 7, alpha: float = 2000.0, tol: float = 1e-7,
        max_iter: int = 500) -> tuple[np.ndarray, np.ndarray]:
    """Variational mode decomposition (Dragomiretskiy & Zosso 2014), tau = 0, no DC mode.

    Returns (modes [k, n], centre frequencies in Hz), sorted by centre frequency. TRCCBP keeps
    the modes from the heartbeat mode downwards in energy; airBP keeps modes 2 and 3.
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    mirrored = np.concatenate([x[: n // 2][::-1], x, x[n // 2 + n % 2:][::-1]])
    total = len(mirrored)
    freqs = np.arange(total) / total - 0.5
    spectrum = np.fft.fftshift(np.fft.fft(mirrored))
    spectrum[: total // 2] = 0                                   # analytic signal
    u = np.zeros((k, total), dtype=complex)
    omega = 0.5 / k * np.arange(k)                               # uniform initialisation
    for _ in range(max_iter):
        u_prev = u.copy()
        for i in range(k):
            residual = spectrum - u.sum(axis=0) + u[i]
            u[i] = residual / (1 + 2 * alpha * (freqs - omega[i]) ** 2)
            half = u[i, total // 2:]
            omega[i] = (freqs[total // 2:] @ np.abs(half) ** 2) / (np.sum(np.abs(half) ** 2) + EPS)
        change = np.sum(np.abs(u - u_prev) ** 2) / (np.sum(np.abs(u_prev) ** 2) + EPS)
        if change < tol:
            break
    full = np.zeros_like(u)
    full[:, total // 2:] = u[:, total // 2:]
    full[:, 1: total // 2] = np.conj(u[:, total - 1: total // 2: -1])
    full[:, 0] = np.conj(full[:, -1])
    modes = np.real(np.fft.ifft(np.fft.ifftshift(full, axes=-1), axis=-1))[:, n // 2: n // 2 + n]
    order = np.argsort(omega)
    return modes[order], omega[order] * fs


def integrated_spectrum(x: np.ndarray, fs: float, band: tuple[float, float] = (5.0, 30.0),
                        window_s: float = 0.256) -> np.ndarray:
    """CardiacDuration 2025: energy of the STFT in `band`, one value per input sample.

    The paper band-passes I/Q at 8-30 Hz first; the caller does that. Hann window (ours).
    """
    nper = max(8, int(round(window_s * fs)))
    _, _, z = signal.stft(x, fs=fs, window="hann", nperseg=nper, noverlap=nper - 1,
                          boundary="even", padded=True)
    f = np.fft.rfftfreq(nper, 1 / fs)
    sel = (f >= band[0]) & (f <= min(band[1], fs / 2))
    energy = (np.abs(z[sel]) ** 2).sum(axis=0)
    return energy[: len(x)]
