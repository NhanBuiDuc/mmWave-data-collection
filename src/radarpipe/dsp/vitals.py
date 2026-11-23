"""Breathing and heart rate from the slow-time phase of one range bin.

Pipeline: pick the chest bin -> combine RX coherently -> phase -> unwrap -> impulse removal ->
displacement -> band-pass -> spectral peak with confidence and breathing-harmonic rejection.
Impulse removal, the confidence metric and harmonic rejection re-implement ideas from
mmVital-Signs / TI vital-signs lab (Apache-2.0, see NOTICE).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal

from radarpipe.dsp.filters import bandpass  # noqa: F401  (one implementation for the package)

BREATH_BAND = (0.1, 0.5)      # Hz, 6-30 breaths/min
HEART_BAND = (0.8, 2.0)       # Hz, 48-120 beats/min
MAX_CONFIDENCE = 1e6          # a pure tone has no energy elsewhere: finite, so summary.json stays valid JSON


def select_target_bin(range_frames: np.ndarray, lo: int, hi: int) -> tuple[int, np.ndarray]:
    """range_frames [frame, rx, bin] complex. Returns (bin, motion score per bin).

    The score is the mean deviation from the static (time-average) value, so a breathing chest
    beats a stronger but motionless wall or table.
    """
    motion = np.abs(range_frames - range_frames.mean(axis=0)).mean(axis=(0, 1))
    return lo + int(np.argmax(motion[lo:hi + 1])), motion


def combine_rx(per_rx: np.ndarray) -> np.ndarray:
    """[frame, rx] -> [frame]: align each RX to RX0 by its mean phase offset, then sum."""
    offset = np.angle((per_rx * np.conj(per_rx[:, :1])).mean(axis=0))
    return (per_rx * np.exp(-1j * offset)).sum(axis=1)


def remove_impulses(x: np.ndarray, threshold: float) -> np.ndarray:
    """Replace a sample that jumps by more than `threshold` against both neighbours in the same
    direction with the mean of the neighbours (removes phase-unwrap glitches)."""
    y = x.copy()
    left, mid, right = y[:-2], y[1:-1], y[2:]
    spike = (((mid - left) > threshold) & ((mid - right) > threshold)) | \
            (((left - mid) > threshold) & ((right - mid) > threshold))
    y[1:-1][spike] = 0.5 * (left[spike] + right[spike])
    return y


def phase_to_displacement_mm(phase: np.ndarray, wavelength_m: float) -> np.ndarray:
    """Round-trip path: d = phase * lambda / (4*pi)."""
    return phase * wavelength_m / (4 * np.pi) * 1e3


@dataclass
class RateEstimate:
    bpm: float
    freq_hz: float
    confidence: float            # energy near the peak / remaining energy in the band
    freqs: np.ndarray
    spectrum: np.ndarray


def estimate_rate(x: np.ndarray, fs: float, band: tuple[float, float],
                  avoid_hz: tuple[float, ...] = (), tolerance_hz: float = 0.07,
                  peak_halfwidth_hz: float = 0.1) -> RateEstimate:
    """Dominant spectral peak in `band`, skipping peaks within tolerance of `avoid_hz`
    (e.g. 2x and 3x the breathing rate when estimating the heart rate)."""
    n = max(4096, 1 << int(np.ceil(np.log2(len(x) * 4))))
    spectrum = np.abs(np.fft.rfft(x * np.hanning(len(x)), n))
    freqs = np.fft.rfftfreq(n, 1 / fs)
    in_band = (freqs >= band[0]) & (freqs <= band[1])
    band_idx = np.flatnonzero(in_band)
    peaks, _ = signal.find_peaks(spectrum[band_idx])
    candidates = band_idx[peaks] if len(peaks) else band_idx[[np.argmax(spectrum[band_idx])]]
    candidates = candidates[np.argsort(spectrum[candidates])[::-1]]
    chosen = next((i for i in candidates if all(abs(freqs[i] - a) > tolerance_hz for a in avoid_hz)),
                  candidates[0])
    near = in_band & (np.abs(freqs - freqs[chosen]) <= peak_halfwidth_hz)
    power = spectrum ** 2
    rest = power[in_band & ~near].sum()
    confidence = float(min(power[near].sum() / rest, MAX_CONFIDENCE)) if rest > 0 else MAX_CONFIDENCE
    return RateEstimate(bpm=float(freqs[chosen] * 60), freq_hz=float(freqs[chosen]),
                        confidence=confidence, freqs=freqs, spectrum=spectrum)


@dataclass
class Vitals:
    breath: RateEstimate
    heart: RateEstimate
    breath_mm: np.ndarray
    heart_mm: np.ndarray
    avoid_hz: tuple[float, float]


def breathing_and_heart(displacement_mm: np.ndarray, fs: float, breath_band=BREATH_BAND,
                        heart_band=HEART_BAND) -> Vitals:
    """Both rates from one displacement signal; the heart peak skips 2x and 3x the breathing rate."""
    breath_mm, heart_mm = bandpass(displacement_mm, fs, breath_band), bandpass(displacement_mm, fs, heart_band)
    breath = estimate_rate(breath_mm, fs, breath_band)
    avoid = (2 * breath.freq_hz, 3 * breath.freq_hz)
    return Vitals(breath, estimate_rate(heart_mm, fs, heart_band, avoid_hz=avoid), breath_mm, heart_mm, avoid)
