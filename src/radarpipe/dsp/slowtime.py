"""Slow-time processing of range bins: from [frame, channel, bin] to one clean displacement signal.

Generic radar DSP shared by the vital-sign pipeline, every blood-pressure algorithm and the live
tracker: TDM-MIMO virtual channels, the array response of a moving reflector, clutter-free power,
DC (circle / ellipse) correction, phase -> displacement, and periodicity scores. Nothing here
knows about blood pressure; `radarpipe.bp.signal` re-exports these names for the algorithm code.
Sources are named per function; "(ours)" marks choices the papers leave open.
"""
from __future__ import annotations

import numpy as np
from scipy import signal

from radarpipe.dsp.spectral import split_tx
from radarpipe.dsp.vitals import phase_to_displacement_mm

EPS = 1e-12


# ------------------------------------------------------------------ channels
def virtual_channels(range_cube: np.ndarray, chirps_per_loop: int) -> np.ndarray:
    """[frame, chirp, rx, bin] -> [frame, tx*rx, bin]: coherent mean over loops of each TX.

    With TDM-MIMO the chirps of one loop come from different TX, so they are averaged per TX
    and every (tx, rx) pair becomes one virtual channel sampled once per frame.
    """
    frames, _, rx, bins = range_cube.shape
    return split_tx(range_cube, chirps_per_loop).mean(axis=1).reshape(frames, chirps_per_loop * rx, bins)


def principal_vector(channels: np.ndarray) -> np.ndarray:
    """Principal eigenvector of the covariance of the moving part of [frame, ch]. For one moving
    reflector this is its array response (steering vector), so it also gives its direction."""
    moving = channels - channels.mean(axis=0)
    _, vectors = np.linalg.eigh(moving.conj().T @ moving)
    # rows of `moving` are s(t) * a^T, so M^H M = |s|^2 conj(a) a^T: its eigenvector is conj(a).
    # Return a itself (the steering vector); combining with conj(a) is then coherent.
    return vectors[:, -1].conj()


def moving_power(channels: np.ndarray, static: np.ndarray | None = None) -> np.ndarray:
    """Power of the *moving* part per range bin, [frame, ch, bin] -> [bin]. Static clutter (the
    mean over time, or `static` if given) is removed first: walls, desk and the computer vanish,
    a breathing body does not."""
    ref = channels.mean(axis=0) if static is None else static
    return (np.abs(channels - ref) ** 2).mean(axis=(0, 1))


def circle_fit(z: np.ndarray) -> tuple[complex, float]:
    """Taubin algebraic circle fit of I/Q samples (Vysotskaya 2023, Singh 2023 DC removal).
    Returns (centre, radius). Newton iteration after Chernov's formulation."""
    xm, ym = z.real.mean(), z.imag.mean()
    u, v = z.real - xm, z.imag - ym
    zz = u * u + v * v
    mxx, myy, mxy = (u * u).mean(), (v * v).mean(), (u * v).mean()
    mxz, myz, mzz = (u * zz).mean(), (v * zz).mean(), (zz * zz).mean()
    mz = mxx + myy
    cov_xy, var_z = mxx * myy - mxy * mxy, mzz - mz * mz
    a3, a2 = 4 * mz, -3 * mz * mz - mzz
    a1 = var_z * mz + 4 * cov_xy * mz - mxz * mxz - myz * myz
    a0 = mxz * (mxz * myy - myz * mxy) + myz * (myz * mxx - mxz * mxy) - var_z * cov_xy
    x, y = 0.0, np.inf
    for _ in range(100):
        y_old, y = y, a0 + x * (a1 + x * (a2 + x * a3))
        if abs(y) > abs(y_old):
            x = 0.0
            break
        x_new = x - y / (a1 + x * (2 * a2 + 3 * a3 * x))
        if abs(x_new - x) <= 1e-12 * max(abs(x_new), 1e-30):
            x = x_new
            break
        x = x_new
    det = x * x - x * mz + cov_xy
    cx = (mxz * (myy - x) - myz * mxy) / det / 2
    cy = (myz * (mxx - x) - mxz * mxy) / det / 2
    return complex(cx + xm, cy + ym), float(np.sqrt(cx * cx + cy * cy + mz))


def ellipse_to_circle(z: np.ndarray, fit_points: int = 200_000):
    """I/Q imbalance correction for CW / six-port radars (Erlangen: axis ratio 1.14-1.25).

    Direct least-squares ellipse fit (Fitzgibbon 1999, numerically stable form of Halir &
    Flusser 1998): A x^2 + B xy + C y^2 + D x + E y + F = 0 with 4AC - B^2 > 0. With centre c and
    Q = [[A, B/2], [B/2, C]], w = Q^(1/2) (u - c) lies on a circle, so arg(w) is the demodulated
    phase up to a constant. Returns (w as complex around 0, centre, "ellipse" | "circle").

    An ellipse has 5 degrees of freedom: on a short arc (a few mm of chest motion at 24 GHz) it
    fits noise and amplitude drift. It is kept only if it makes the radius more constant than
    the 3-parameter circle fit does; else the circle result is returned. On Erlangen resting
    records that is the case only for long arcs (~5 rad). Our FMCW radar samples a range-FFT
    bin, which has no I/Q imbalance: `circle_fit` is enough there.
    """
    s = z[:: max(1, len(z) // fit_points)]
    x, y = s.real - s.real.mean(), s.imag - s.imag.mean()
    scale = np.sqrt(np.mean(x * x + y * y)) + 1e-30          # conditioning
    x, y = x / scale, y / scale
    D1 = np.column_stack([x * x, x * y, y * y])
    D2 = np.column_stack([x, y, np.ones_like(x)])
    S1, S2, S3 = D1.T @ D1, D1.T @ D2, D2.T @ D2
    T = -np.linalg.solve(S3, S2.T)
    M = S1 + S2 @ T
    M = np.array([M[2] / 2, -M[1], M[0] / 2])                 # inv(C1) @ M, C1 = [[0,0,2],[0,-1,0],[2,0,0]]
    _, vecs = np.linalg.eig(M)
    vecs = np.real(vecs)
    ok = 4 * vecs[0] * vecs[2] - vecs[1] ** 2 > 0
    c_centre, _ = circle_fit(s)
    spread = lambda v: float(np.std(np.abs(v)) / (np.mean(np.abs(v)) + 1e-30))
    circle = (z - c_centre, c_centre, "circle")
    if not ok.any():                                          # degenerate conic: no ellipse
        return circle
    a = vecs[:, np.flatnonzero(ok)[0]]
    A, B, C = a
    Dd, E, _ = T @ a
    den = B * B - 4 * A * C
    cx, cy = (2 * C * Dd - B * E) / den, (2 * A * E - B * Dd) / den
    Q = np.array([[A, B / 2], [B / 2, C]]) * np.sign(A)
    ev, V = np.linalg.eigh(Q)
    root = V @ np.diag(np.sqrt(np.clip(ev, 1e-30, None))) @ V.T
    centre = complex(cx * scale + s.real.mean(), cy * scale + s.imag.mean())
    rot = lambda v: (lambda m: m[0] + 1j * m[1])(root @ np.vstack([v.real - centre.real, v.imag - centre.imag]))
    if spread(rot(s)) >= spread(s - c_centre):
        return circle
    return rot(z), centre, "ellipse"


def displacement_mm(z: np.ndarray, wavelength_m: float, centre: complex = 0j) -> np.ndarray:
    """Unwrapped phase around `centre` -> radial displacement, d = phase * lambda / (4 pi)."""
    return phase_to_displacement_mm(np.unwrap(np.angle(z - centre)), wavelength_m)


def site_signal(channels_bin: np.ndarray, wavelength_m: float):
    """[frame, ch] of one range bin -> (combined iq, centre, radius, displacement mm, weights)."""
    w = principal_vector(channels_bin)
    z = channels_bin @ w.conj()
    centre, radius = circle_fit(z)
    return z, centre, radius, signal.detrend(displacement_mm(z, wavelength_m, centre)), w


# ------------------------------------------------------------------ periodicity / quality
def autocorrelation(x: np.ndarray) -> np.ndarray:
    """Normalised autocorrelation for lags >= 0 (FFT based)."""
    x = x - x.mean()
    n = 1 << int(np.ceil(np.log2(2 * len(x))))
    f = np.fft.rfft(x, n)
    acf = np.fft.irfft(f * np.conj(f), n)[: len(x)]
    return acf / (acf[0] + EPS)


def periodicity(x: np.ndarray, fs: float, rate_band_hz: tuple[float, float] = (0.7, 3.0)) -> tuple[float, float]:
    """Highest autocorrelation peak at a lag inside the heart-rate band -> (score, lag s).

    PolyPulse ranks bins this way (0.7-3 Hz); airBP selects the range/angle cell with the
    maximum autocorrelation instead of the maximum power.
    """
    acf = autocorrelation(x)
    lo, hi = int(fs / rate_band_hz[1]), min(len(acf) - 1, int(np.ceil(fs / rate_band_hz[0])))
    peaks, _ = signal.find_peaks(acf[: hi + 1])
    peaks = peaks[peaks >= lo]
    if not len(peaks):
        return 0.0, float("nan")
    best = peaks[np.argmax(acf[peaks])]
    return float(acf[best]), float(best / fs)


def stationarity(x: np.ndarray, fs: float, lag_s: tuple[float, float] = (2.0, 10.0)) -> float:
    """RF-BP gate: maximum normalised autocorrelation over breathing-period lags (ours: 2-10 s).
    The paper keeps a 20 s segment when this exceeds 0.6."""
    acf = autocorrelation(x)
    lo, hi = int(lag_s[0] * fs), min(len(acf), int(lag_s[1] * fs))
    return float(acf[lo:hi].max()) if hi > lo else 0.0


def dominant_rate_hz(x: np.ndarray, fs: float, band: tuple[float, float] = (0.8, 3.0)) -> float:
    """Frequency of the largest spectral peak in `band` (zero-padded Hann FFT)."""
    n = max(8192, 1 << int(np.ceil(np.log2(4 * len(x)))))
    spectrum = np.abs(np.fft.rfft((x - x.mean()) * np.hanning(len(x)), n))
    freqs = np.fft.rfftfreq(n, 1 / fs)
    in_band = (freqs >= band[0]) & (freqs <= band[1])
    return float(freqs[in_band][np.argmax(spectrum[in_band])])
