"""2D CA-CFAR detection and peak grouping on a range-Doppler power map.

Cell-averaging with an ndimage convolution follows the vectorised idea in OpenRadar
(Apache-2.0, see NOTICE); the threshold here is multiplicative in linear power and derived
from a target false-alarm probability instead of an additive log-domain constant.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import convolve, maximum_filter


@dataclass(frozen=True)
class CfarParams:
    guard: tuple[int, int] = (2, 2)      # (doppler, range) guard cells on each side
    train: tuple[int, int] = (4, 8)      # (doppler, range) training cells beyond the guard
    pfa: float = 1e-6                    # target probability of false alarm
    min_range_m: float = 0.35            # nearer than this: TX->RX leakage (the caller turns it into a range bin)


def cfar_alpha(n_train: int, pfa: float) -> float:
    """CA-CFAR threshold factor for a square-law detector: T = alpha * mean(training cells),
    alpha = N (Pfa^(-1/N) - 1) (Richards, Fundamentals of Radar Signal Processing)."""
    return n_train * (pfa ** (-1.0 / n_train) - 1.0)


def ca_cfar_1d(power: np.ndarray, guard: int, train: int, pfa: float, smallest_of: bool = False) -> np.ndarray:
    """power [n] (linear) -> detection mask; `train` cells beyond `guard` on each side, edges replicated.

    Cell averaging over both sides masks a target that has a stronger one inside its training
    cells (a hand 25 cm in front of the chest). `smallest_of` (SO-CFAR) takes the quieter side as
    the noise level instead, which keeps closely spaced targets apart at the price of more false
    alarms at clutter edges."""
    padded = np.pad(power, guard + train, mode="edge")
    window = np.lib.stride_tricks.sliding_window_view(padded, 2 * (guard + train) + 1)
    lead, lag = window[:, :train].mean(axis=1), window[:, -train:].mean(axis=1)
    if smallest_of:
        return power > cfar_alpha(train, pfa) * np.minimum(lead, lag)
    return power > cfar_alpha(2 * train, pfa) * 0.5 * (lead + lag)


def ca_cfar_2d(power: np.ndarray, params: CfarParams = CfarParams(), min_range_bin: int = 0
               ) -> tuple[np.ndarray, np.ndarray]:
    """power [doppler, range] (linear). Returns (detection mask, threshold map). Nothing is detected
    below `min_range_bin` (config.range_bin(params.min_range_m): the bin width belongs to the config).

    Doppler wraps around (circular FFT axis); range uses edge replication.
    """
    gd, gr = params.guard
    td, tr = params.train
    kernel = np.ones((2 * (gd + td) + 1, 2 * (gr + tr) + 1), dtype=np.float64)
    kernel[td: td + 2 * gd + 1, tr: tr + 2 * gr + 1] = 0.0
    n_train = kernel.sum()
    # pad Doppler circularly, range by edge, then 'valid'-sized convolution via ndimage
    padded = np.pad(power, ((gd + td, gd + td), (0, 0)), mode="wrap")
    padded = np.pad(padded, ((0, 0), (gr + tr, gr + tr)), mode="edge")
    noise = convolve(padded, kernel / n_train, mode="constant")[gd + td: -(gd + td), gr + tr: -(gr + tr)]
    threshold = cfar_alpha(int(n_train), params.pfa) * noise
    mask = power > threshold
    mask[:, :min_range_bin] = False
    return mask, threshold


def group_peaks(power: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Keep only detections that are the local maximum of their 3x3 neighbourhood."""
    # Doppler (axis 0) is circular, range (axis 1) is not: the first and last range bins are not neighbours
    return mask & (power == maximum_filter(power, size=3, mode=("wrap", "nearest")))


def detections(power: np.ndarray, mask: np.ndarray, threshold: np.ndarray) -> np.ndarray:
    """Structured array of (doppler_bin, range_bin, snr_db) for each detected cell."""
    d, r = np.nonzero(mask)
    out = np.zeros(len(d), dtype=[("doppler_bin", "i4"), ("range_bin", "i4"), ("snr_db", "f4")])
    out["doppler_bin"], out["range_bin"] = d, r
    out["snr_db"] = 10 * np.log10(power[d, r] / (threshold[d, r] + 1e-12) + 1e-12)
    return out
