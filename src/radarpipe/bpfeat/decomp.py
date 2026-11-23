"""Adaptive decompositions for the respiratory / cardiac separation (guidelines stage 3, approach B).

VMD   Dragomiretskiy & Zosso 2014, the standard ADMM in the frequency domain (mirror extension, alpha, tau = 0).
EEMD  Wu & Huang 2009: EMD (cubic-spline envelopes of the extrema, fixed number of sifting iterations) averaged over
      an ensemble of white-noise copies of the signal.
Both work on a 1-D signal at its own sampling rate.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline


def vmd(x: np.ndarray, k: int = 4, alpha: float = 2000.0, iters: int = 300, tol: float = 1e-7) -> tuple[np.ndarray, np.ndarray]:
    """(modes [k, n], centre frequencies [k] in cycles per sample)."""
    n = len(x)
    f = np.concatenate([x[n // 2 - 1::-1], x, x[:n - n // 2 - 1:-1]])       # mirror extension
    T = len(f)
    freqs = np.arange(1, T + 1) / T - 0.5 - 1 / T                          # as vmdpy
    F = np.fft.fftshift(np.fft.fft(f))
    F[:T // 2] = 0
    U = np.zeros((k, T), complex)
    omega = (0.5 / k) * np.arange(k)
    lam = np.zeros(T, complex)
    for _ in range(iters):
        prev = U.copy()
        for i in range(k):
            others = U.sum(0) - U[i]
            U[i] = (F - others + lam / 2) / (1 + 2 * alpha * (freqs - omega[i]) ** 2)
            half = U[i, T // 2:]
            omega[i] = (freqs[T // 2:] @ np.abs(half) ** 2) / (np.abs(half) ** 2).sum()
        lam = lam + 0.0 * (U.sum(0) - F)                                    # tau = 0: no dual ascent (noise-robust)
        if (np.abs(U - prev) ** 2).sum() / ((np.abs(prev) ** 2).sum() + 1e-30) < tol:
            break
    full = np.zeros((k, T), complex)
    full[:, T // 2:] = U[:, T // 2:]
    full[:, 1:T // 2 + 1] = np.conj(U[:, T // 2:][:, ::-1])[:, :T // 2]
    modes = np.real(np.fft.ifft(np.fft.ifftshift(full, axes=-1), axis=-1))
    modes = modes[:, n // 2: n // 2 + n]
    order = np.argsort(omega)
    return modes[order], omega[order]


def _imf(x: np.ndarray, sift: int = 10) -> np.ndarray | None:
    h = x.copy()
    t = np.arange(len(x))
    for _ in range(sift):
        d = np.diff(h)
        mx = np.flatnonzero((d[:-1] > 0) & (d[1:] <= 0)) + 1
        mn = np.flatnonzero((d[:-1] < 0) & (d[1:] >= 0)) + 1
        if len(mx) < 3 or len(mn) < 3:
            return None
        upper = CubicSpline(np.r_[0, mx, len(x) - 1], np.r_[h[mx[0]], h[mx], h[mx[-1]]])(t)
        lower = CubicSpline(np.r_[0, mn, len(x) - 1], np.r_[h[mn[0]], h[mn], h[mn[-1]]])(t)
        h = h - (upper + lower) / 2
    return h


def emd(x: np.ndarray, max_imfs: int = 8) -> np.ndarray:
    imfs, r = [], x.astype(float).copy()
    for _ in range(max_imfs):
        h = _imf(r)
        if h is None:
            break
        imfs.append(h)
        r = r - h
    imfs.append(r)
    return np.array(imfs)


def eemd(x: np.ndarray, ensembles: int = 20, noise: float = 0.2, max_imfs: int = 8, seed: int = 0) -> np.ndarray:
    """IMFs [m, n], averaged over `ensembles` copies with white noise of `noise` x SD(x)."""
    rng = np.random.default_rng(seed)
    acc = np.zeros((max_imfs + 1, len(x)))
    cnt = np.zeros(max_imfs + 1)
    for _ in range(ensembles):
        im = emd(x + noise * x.std() * rng.standard_normal(len(x)), max_imfs)
        acc[:len(im)] += im
        cnt[:len(im)] += 1
    keep = cnt > 0
    return acc[keep] / cnt[keep][:, None]
