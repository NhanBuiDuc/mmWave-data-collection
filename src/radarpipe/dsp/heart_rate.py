"""Heart rate from several radar signals at once, tracked over time.

The single-spectrum estimator (`vitals.estimate_rate`) takes the largest peak of one 20 s
spectrum of one eigen-combined signal. On the public 60 GHz set with an ECG reference
(scripts/bench_vitals_public.py) that peak is the heartbeat in only about a third of the
windows: breathing harmonics and slow body movement are often larger. Three changes, each kept
because it lowered the error on that benchmark:

* every virtual channel of the chest bin and of its two neighbours is used as its own signal and
  the short-time spectra are added: what the channels share (the heartbeat) adds up, what they do
  not share averages out. Eigen-combining weights the channels by breathing power instead.
* the velocity (1st derivative of the displacement) is analysed: it weights a component by its
  frequency, so the heartbeat stands out against breathing and drift, and a candidate rate is
  scored by its fundamental plus half its 2nd harmonic (a heartbeat is not a sine).
* the rate is a path through the short-time score map (Viterbi) that pays for jumps, so one
  window in which a harmonic wins does not move the reported rate by 20-30 /min.

Tried and dropped:
* the acceleration (2nd derivative): best on the 10 frames/s benchmark, but on this project's own
  200 frames/s recordings of a resting person it locked onto 128-170 /min where every other
  variant and the single-spectrum estimator agree on 55-63 /min;
* notching the breathing harmonics: it also removes heartbeats that sit on one;
* choosing the range bin by autocorrelation, and a harmonic-constrained multivariate VMD
  (Sumi & Sakamoto 2025): no better than the single spectrum on the benchmark;
* an octave guard (damp a rate whose half is also a spectral line): no effect or slightly worse
  on the benchmark, where doubled rates do not occur.

SP1 (results/spbench/FINDINGS.md, raw ADC up against a Polar H10, 11 recordings): the chest bin +-14 cm
(SP1_SPREAD_M, `body_bins(b, n, sp1_spread(range_resolution_m))`) and 4-s short-time windows (SP1_STFT_S, the
`stft_s` argument) lower the 30-s window error from 3.04 to 2.11 /min on the selection recordings (7.43 -> 7.29 on the
confirmation ones). Opt-in: the defaults stay, because session-level rates feeding the pre-registered BP methods
(bpfeat.session_hr) were fixed with them.

Band: the live view measures a seated person at rest and uses RESTING_BAND_HZ. With the wide
band a first live session on the device (2026-10-02, person often moving) showed the rate
jumping between about 70 and 140-155 /min, i.e. to the 2nd harmonic; there is no reference for
those data, so the wide band is kept for recordings after exercise only (the benchmark).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy import signal

from radarpipe.dsp import artefacts, slowtime
from radarpipe.dsp.filters import bandpass

RESTING_BAND_HZ = (0.8, 2.0)       # 48-120 beats/min: a seated person at rest (the live view)
WIDE_BAND_HZ = (0.8, 3.0)          # up to 180 beats/min: shortly after exercise
GRID_STEP_HZ = 1 / 120             # candidate rates 0.5 /min apart
WORK_FS = 25.0                     # the analysis rate: enough for 2 x 3 Hz, cheap at 200 frames/s
STFT_S, HOP_S = 8.0, 1.0
HARMONIC_WEIGHT = 0.5
JUMP_COST = 15.0                   # per Hz of rate change between two hops (log-score units)
SCORE_FLOOR = 1e-3
BIN_SPREAD = 1
SP1_SPREAD_M, SP1_STFT_S = 0.14, 4.0  # opt-in chain SP1 (module text)
# SP4 = SP1 + 63 steered beams (azimuth -40..40, elevation -30..30 deg, step 10) as extra signals beside the channels
# (results/spbench/FINDINGS.md rounds 12-14): dsp.angle.beam_weights(tx_order, rx_channels, SP4_DIRECTIONS)
SP4_DIRECTIONS = tuple((a, e) for a in range(-40, 41, 10) for e in range(-30, 31, 10))
# SP2 = SP1 + 15 beams (azimuth -20..20, elevation -10..10, step 10): almost SP4's accuracy for a third of the signals
SP2_DIRECTIONS = tuple((a, e) for a in range(-20, 21, 10) for e in range(-10, 11, 10))

def sp1_spread(range_resolution_m: float) -> int:
    """Bins on each side of the chest bin for SP1 at a range resolution (3 at 4.4-4.7 cm)."""
    return max(1, int(round(SP1_SPREAD_M / range_resolution_m)))


@dataclass
class HeartRate:
    bpm: float
    confidence: float              # score on the path / mean score of the map (1 = no peak at all)
    times_s: np.ndarray            # centre of each short-time window
    path_bpm: np.ndarray           # the tracked rate
    scores: np.ndarray             # [time, candidate rate] summed, normalised score map


@lru_cache(maxsize=8)
def rate_grid(band: tuple[float, float]) -> np.ndarray:
    """Candidate rates (Hz) of a band."""
    return np.arange(band[0], band[1] + 1e-9, GRID_STEP_HZ)


def body_bins(b: int, n_bins: int, spread: int = BIN_SPREAD) -> tuple[int, int]:
    """Range bins [lo, hi) used for a body at bin `b` (bin 0 is the radar's own leakage)."""
    return max(1, b - spread), min(n_bins, b + spread + 1)


def body_signals(channels: np.ndarray, wavelength_m: float) -> np.ndarray:
    """[frame, ch, bin] holding only the body's bins -> displacement (mm) of every channel of
    every bin, [signal, frame]: per channel circle-fit DC removal, unwrapped phase, detrend."""
    out = []
    for k in range(channels.shape[2]):
        for c in range(channels.shape[1]):
            z = channels[:, c, k]
            out.append(signal.detrend(slowtime.displacement_mm(z, wavelength_m, slowtime.circle_fit(z)[0])))
    return np.array(out)


def accel_signals(channels: np.ndarray) -> np.ndarray:
    """[frame, ch, bin] -> |second derivative| of every raw complex signal, detrended, [signal, frame] (Iwata et al.
    2024): no circle fit and no unwrapping, so it still shows a heartbeat where the phase is lost (spbench round 21:
    Phuc 19.1 -> 8.4 /min)."""
    a = np.abs(np.gradient(np.gradient(channels, axis=0), axis=0))
    return signal.detrend(a.reshape(a.shape[0], -1).T.astype(float))


@lru_cache(maxsize=16)
def _grid_dft(n: int, fs: float, band: tuple[float, float]) -> np.ndarray:
    """[n, 2 x grid] DFT basis at the candidate rates and their doubles, each rounded to the bin of a zero-padded
    FFT (>= 4096 points) as the spectrum lookup did before: the same numbers (to 1e-15), the 4096-point FFT of every
    signal and window replaced by one matrix product (5x faster for many signals, spbench SP4)."""
    grid = rate_grid(band)
    nfft = max(4096, 1 << int(np.ceil(np.log2(4 * n))))
    hz = np.concatenate([grid, 2 * grid])
    k = np.minimum(np.rint(hz * nfft / fs), nfft // 2)
    return np.exp(-2j * np.pi * np.outer(np.arange(n), k / nfft))


def score_map(displacements: np.ndarray, fs: float, band: tuple[float, float] = WIDE_BAND_HZ, stft_s: float = STFT_S,
              accel: np.ndarray | None = None):
    """[signal, frame] displacement -> (window centres s, [time, rate_grid(band)] summed score).
    Per signal and window: spectrum of the band-passed velocity at each candidate rate plus
    HARMONIC_WEIGHT times the spectrum at twice that rate, normalised to its maximum.
    `accel` [signal, frame]: `accel_signals`, scored as they are (not differentiated) beside the velocities."""
    grid = rate_grid(band)
    step = max(1, int(round(fs / WORK_FS)))
    if step > 1:
        displacements = signal.decimate(displacements, step, axis=1, zero_phase=True)
        accel = signal.decimate(accel, step, axis=1, zero_phase=True) if accel is not None else None
        fs = fs / step
    x = np.gradient(displacements, axis=1)
    if accel is not None:
        x = np.concatenate([x, accel])
    x = bandpass(x, fs, (band[0], min(2 * band[1], 0.45 * fs)))
    n, hop = int(stft_s * fs), max(1, int(HOP_S * fs))
    starts = np.arange(0, x.shape[1] - n + 1, hop)
    if not len(starts):
        return np.zeros(0), np.zeros((0, len(grid)))
    frames = np.stack([x[:, s:s + n] for s in starts], axis=1) * np.hanning(n)       # [signal, time, n]
    spectrum = np.abs(frames @ _grid_dft(n, float(fs), band))                        # [signal, time, 2 x grid]
    score = spectrum[..., :len(grid)] + HARMONIC_WEIGHT * spectrum[..., len(grid):] * (2 * grid < fs / 2)
    score = score / (score.max(axis=-1, keepdims=True) + 1e-12)
    total = score.sum(axis=0)
    return (starts + n / 2) / fs, total / (total.max(axis=-1, keepdims=True) + 1e-12)


def track(scores: np.ndarray, grid: np.ndarray, jump_cost: float = JUMP_COST) -> np.ndarray:
    """Viterbi path (index into `grid` per time step) through [time, rate]: maximum summed log
    score minus jump_cost * |rate change in Hz|."""
    logs = np.log(scores + SCORE_FLOOR)
    cost = jump_cost * np.abs(grid[:, None] - grid[None, :])
    best, back = logs[0].copy(), []
    for row in logs[1:]:
        total = best[None, :] - cost
        back.append(total.argmax(axis=1))
        best = total.max(axis=1) + row
    path = [int(best.argmax())]
    for step in reversed(back):
        path.append(int(step[path[-1]]))
    return np.array(path[::-1])


def estimate(channels: np.ndarray, fs: float, wavelength_m: float, report_s: float | None = None,
             band: tuple[float, float] = WIDE_BAND_HZ, stft_s: float = STFT_S,
             extra: np.ndarray | None = None, remove_lines: bool = False, accel: bool = False) -> HeartRate | None:
    """Heart rate from [frame, ch, bin] holding the body's bins (`body_bins`); None when the
    window is shorter than one short-time window. The whole window is tracked; the reported rate
    is the median of the path over its last `report_s` seconds (all of it when None), so a long
    history steadies the track without delaying the answer. `stft_s`: SP1_STFT_S for SP1.
    `extra` [frame, signals, bins]: more complex signals (steered beams, SP2 / SP4) demodulated the same way.
    `remove_lines`: take a 1-Hz line artefact out first (dsp.artefacts.remove_lines; never found on clean recordings).
    `accel`: `accel_signals` of the channels (and `extra`) scored beside the displacements (SP5 = SP4 + accel)."""
    if channels.shape[0] < stft_s * fs:                   # also too short for the zero-phase filters, which raise
        return None
    D = body_signals(channels, wavelength_m)
    if extra is not None:
        D = np.concatenate([D, body_signals(extra, wavelength_m)])
    if remove_lines:
        D = artefacts.remove_lines(D, fs)[0]
    A = None
    if accel:
        A = accel_signals(channels if extra is None else np.concatenate([channels, extra], axis=1))
    times, scores = score_map(D, fs, band, stft_s, A)
    if not len(times):
        return None
    grid = rate_grid(band)
    path = track(scores, grid)
    on_path = scores[np.arange(len(path)), path]
    recent = slice(None) if report_s is None else times >= channels.shape[0] / fs - report_s
    return HeartRate(float(60 * np.median(grid[path][recent])), float(on_path[recent].mean() / (scores.mean() + 1e-12)),
                     times, 60 * grid[path], scores)
