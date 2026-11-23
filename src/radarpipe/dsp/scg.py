"""Heart rate beat by beat from the SCG band of the chest's radar signals.

The beat detection of the blood-pressure study (results/bpfeat/run_cardiac_timing.py up to the beat marks, REPORT.md
(22); the per-beat refinement of run_beat_refine.py, REPORT (35)), the same code moved here for the Recorder; the
study's scripts keep their own copy so their results stay reproducible. Against a Polar H10 (30-s windows, step 15 s,
offline, range FFT without a window): |session HR - H10| 0.14 /min and 0.36 /min per window on the 6 Data Recorder
recordings of 15/10, which played no part in choosing the method (REPORT (43)-(44)); beat intervals 12.8 ms off.

    signals    chest bin +-3 bins x (12 virtual channels + 63 steered beams, heart_rate.SP4_DIRECTIONS): 525
               unwrapped-phase displacements (Taubin circle centre removed, detrended), 2nd derivative (acceleration)
    envelopes  per band (18-35 Hz, the Doppler-radar SCG band; 7-35 Hz) |Hilbert| low-passed 15 Hz, / median, clipped
               at the 98th percentile (motion bursts), band-passed 0.8-15 Hz (breathing harmonics out), z-scored
    period     S(lag) = mean autocorrelation of the TOP most periodic signals at each lag (both bands): the shortest
               local maximum in 0.42-1.5 s reaching 0.85 x the largest (pitch rule: 2 beats score as high as 1)
    beats      per band the TOP signals most periodic at that period averaged, the bands averaged, the period refined
               on that mean; peaks >= 0.6 period apart -> median beat -> matched filter -> peaks >= 0.65 period apart,
               each snapped to the envelope maximum (+-60 ms); rejected: a motion burst (raw envelope > 3x the median
               beat's) or an interval outside 0.7-1.3x the median
    refine     each good beat moved by the lag (+-25 ms, 2 passes) of its best match with the mean beat
    rate       60 / median interval between consecutive good beats
    quality    the study's window gate, radar only and set before the H10 was looked at (`Beats.ok`): >= 15 good beats
               with 0.35 s before and 1 s after them in the window, periodicity >= 0.3, and on their 18-35 Hz ensemble
               an aortic closure that stands out (AC contrast >= 0.1) and LVET of the odd and of the even beats within
               20 ms (a beat train that alternates opening and closing - the rate doubled - fails it)
Those offline numbers are medians, which hide the windows where the period came out doubled. On the 13 labelled 5-min
sessions (247 windows with an H10): mean |HR - H10| 3.04 /min over all windows, 1.22 over the 72 % that pass the gate
(> 10 /min off: 7.7 % -> 1.7 %). A 30-s window takes ~2 s on the study PC (525 signals).
In the Recorder (results/spbench/FINDINGS.md, round 23) a gated window is an accurate 30-s mean (1.2 /min against the
H10 over the same 30 s) but no better than SP5 at what the live view shows, the rate of the last 10 s.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal
from scipy.signal import find_peaks, hilbert

from radarpipe.dsp import slowtime
from radarpipe.dsp.filters import bandpass, lowpass

WINDOW_S = 30.0
SPREAD, TOP = 3, 20                  # chest bin +- SPREAD bins; signals averaged per band
BANDS = {"hf": (18.0, 35.0), "lf": (7.0, 35.0)}
LAG_S = (0.42, 1.5)                  # beat period search, 40-143 /min
AO_TOL_S = 0.06                      # a beat mark is snapped to the envelope maximum within this
REFINE_PAD_S, REFINE_PRE_S, REFINE_POST_S = 0.025, 0.15, 0.35
PRE_S, POST_S = 0.35, 1.0            # the beat ensemble of the quality check
AC_S, AC_RR = (0.18, 0.42), 0.55     # aortic closure: AO + 180 ms .. min(420 ms, 0.55 RR)
MIN_BEATS, MIN_PERIODICITY, MIN_CONTRAST, MAX_SPLIT_MS = 15, 0.3, 0.1, 20.0
CHUNK = 105                          # signals filtered at a time (memory)


@dataclass
class Beats:
    bpm: float                       # nan: no rate in this window
    confidence: float                # periodicity: autocorrelation of the beat envelope at the beat period, 0 .. 1
    marks: np.ndarray                # beat times, frames from the window start (refined)
    good: np.ndarray                 # the beats kept (no burst, both intervals plausible)
    n_good: int = 0                  # good beats with PRE_S before and POST_S after them in the window
    contrast: float = np.nan         # AC prominence / AO height above the ensemble median (18-35 Hz)
    split_ms: float = np.nan         # |LVET of the odd beats - LVET of the even beats|

    @property
    def ok(self) -> bool:
        return bool(self.n_good >= MIN_BEATS and self.confidence >= MIN_PERIODICITY and self.contrast >= MIN_CONTRAST
                    and self.split_ms <= MAX_SPLIT_MS)


def signals(channels: np.ndarray, wavelength_m: float) -> np.ndarray:
    """[frame, signal, bin] -> displacement (mm) of every signal of every bin, [signal, frame] (bin-major)."""
    out = []
    for k in range(channels.shape[2]):
        for c in range(channels.shape[1]):
            z = channels[:, c, k].astype(np.complex128)
            out.append(signal.detrend(slowtime.displacement_mm(z, wavelength_m, slowtime.circle_fit(z)[0])))
    return np.array(out)


def acf(Z: np.ndarray) -> np.ndarray:
    """normalised autocorrelation of every row (FFT), lags 0 .. n-1."""
    n = Z.shape[-1]
    X = np.fft.rfft(Z, 2 * n, axis=-1)
    a = np.fft.irfft(np.abs(X) ** 2, 2 * n, axis=-1)[..., :n]
    return a / (a[..., :1] + 1e-30)


def envelopes(acc: np.ndarray, fs: float, band, chunk: int = CHUNK) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """[signal, frame] acceleration -> (z-scored envelopes, raw envelopes / median, autocorrelation up to LAG_S),
    float32, `chunk` signals at a time."""
    Z, E = np.empty(acc.shape, np.float32), np.empty(acc.shape, np.float32)
    for i in range(0, len(acc), chunk):
        e = lowpass(np.abs(hilbert(bandpass(acc[i:i + chunk], fs, band), axis=1)), fs, 15.0)
        e = e / (np.median(e, 1, keepdims=True) + 1e-30)
        c = bandpass(np.minimum(e, np.percentile(e, 98, axis=1, keepdims=True)), fs, (0.8, 15.0))
        Z[i:i + chunk], E[i:i + chunk] = c / (c.std(1, keepdims=True) + 1e-30), e
    n = int(LAG_S[1] * fs) + 2
    return Z, E, np.concatenate([acf(Z[i:i + chunk])[:, :n] for i in range(0, len(Z), chunk)])


def beat_period(B: dict, fs: float) -> float:
    """pitch rule on S(lag) = mean autocorrelation of the TOP signals at that lag (all bands); nan: no period."""
    S = np.mean([np.sort(v[2], 0)[-TOP:].mean(0) for v in B.values()], 0)
    pk, _ = find_peaks(S[:int(LAG_S[1] * fs) + 1])
    pk = pk[pk >= int(LAG_S[0] * fs)]
    if not len(pk):
        return np.nan
    return float(pk[S[pk] >= 0.85 * S[pk].max()][0] / fs)


def top_mean(B: tuple, lags: slice) -> tuple[np.ndarray, np.ndarray, float]:
    """(mean z envelope, mean raw envelope, periodicity) of the TOP signals of largest autocorrelation within `lags`."""
    per = B[2][:, lags].max(1)
    top = np.argsort(per)[::-1][:TOP]
    return B[0][top].mean(0), B[1][top].mean(0), float(per[top].mean())


def beat_marks(e: np.ndarray, raw: np.ndarray, fs: float, T: float) -> tuple[np.ndarray, np.ndarray]:
    """(marks, good) on the detection envelope e: peaks, median beat, matched filter, peaks again."""
    L = T * fs
    pk, _ = find_peaks(e, distance=max(1, int(0.6 * L)))
    a, b = int(0.25 * L), int(0.75 * L)                                    # template: one cycle around the peak
    seg = [e[i - a:i + b] for i in pk if i >= a and i + b <= len(e)]
    if len(seg) < 5:
        return np.zeros(0, int), np.zeros(0, bool)
    tpl = np.median(seg, 0)
    m = signal.correlate(e - e.mean(), tpl - tpl.mean(), mode="valid")     # m[k] ~ beat peak at k + a
    pk, _ = find_peaks(m, distance=max(1, int(0.65 * L)))
    h = int(AO_TOL_S * fs)
    pk = np.unique([max(0, i + a - h) + int(np.argmax(e[max(0, i + a - h):i + a + h + 1])) for i in pk if i + a < len(e)])
    if len(pk) < 5:
        return pk, np.zeros(len(pk), bool)
    burst = np.array([raw[max(0, i - int(0.1 * fs)):i + int(0.6 * fs)].max() for i in pk])
    good = burst <= 3 * np.median(burst)
    ibi = np.diff(pk)
    md = np.median(ibi)
    okb = (ibi >= 0.7 * md) & (ibi <= 1.3 * md)
    good &= np.r_[okb, True] & np.r_[True, okb]                            # both intervals of the beat plausible
    return pk, good


def shifts(B: np.ndarray, pad: int) -> np.ndarray:
    """per-beat lag (samples, event later = positive) of best match with the template, 2 passes; B [beat, sample]."""
    total = np.zeros(len(B), int)
    for _ in range(2):
        tpl = B.mean(0)[pad:-pad]
        k = np.array([int(np.argmax([np.dot(tpl, b[pad + d:len(b) - pad + d]) for d in range(-pad, pad + 1)])) - pad for b in B])
        B = np.stack([np.roll(b, -d) for b, d in zip(B, k)])
        total += k
    return total


def parabolic(y: np.ndarray, i: int) -> float:
    """sub-sample peak position."""
    if 0 < i < len(y) - 1 and (d := y[i - 1] - 2 * y[i] + y[i + 1]) < 0:
        return i + 0.5 * (y[i - 1] - y[i + 1]) / d
    return float(i)


def ao_ac(ens: np.ndarray, fs: float, T: float) -> tuple[float, float, float, float]:
    """(AO, AC in s from the mark, AC prominence, AO height) of an ensemble starting PRE_S before the mark."""
    p0, h = int(PRE_S * fs), int(AO_TOL_S * fs)
    ao = p0 - h + int(np.argmax(ens[p0 - h:p0 + h + 1]))
    i0, i1 = ao + int(AC_S[0] * fs), ao + int(min(AC_S[1], AC_RR * T) * fs)
    pk, pr = find_peaks(ens[i0:i1 + 1], prominence=0)
    if not len(pk):
        return (parabolic(ens, ao) - p0) / fs, np.nan, np.nan, float(ens[ao])
    j = int(np.argmax(ens[i0 + pk]))
    return ((parabolic(ens, ao) - p0) / fs, (parabolic(ens, i0 + pk[j]) - p0) / fs, float(pr["prominences"][j]),
            float(ens[ao]))


def heart_beats(channels: np.ndarray, fs: float, wavelength_m: float, beams: np.ndarray) -> Beats:
    """Beats and rate of one window. channels [frame, 12 virtual channels, chest bin +- SPREAD], beams [channel, beam]
    (dsp.angle.beam_weights with heart_rate.SP4_DIRECTIONS)."""
    none = Beats(np.nan, 0.0, np.zeros(0, int), np.zeros(0, bool))
    D = signals(np.concatenate([channels, np.einsum("fcb,cd->fdb", channels, beams.astype(np.complex64))], axis=1),
                wavelength_m)
    acc = (np.gradient(np.gradient(D, axis=1), axis=1) * fs * fs).astype(np.float32)   # mm/s^2
    del D
    B = {k: envelopes(acc, fs, band) for k, band in BANDS.items()}
    del acc
    T = beat_period(B, fs)
    if not np.isfinite(T):
        return none
    lags = slice(int(0.9 * T * fs), int(1.1 * T * fs) + 1)                 # signals ranked at that period
    env = [top_mean(v, lags) for v in B.values()]
    del B
    e = np.mean([v[0] for v in env], 0)
    raw = np.mean([v[1] for v in env], 0)
    a = acf(e[None])[0]
    T = (lags.start + int(np.argmax(a[lags]))) / fs                        # refined on the detection envelope
    marks, good = beat_marks(e, raw, fs, T)
    pad, a0, a1 = int(REFINE_PAD_S * fs), int(REFINE_PRE_S * fs), int(REFINE_POST_S * fs)
    idx = np.flatnonzero(good & (marks >= a0 + pad) & (marks + a1 + pad <= len(e)))
    if len(idx) >= 6:
        marks = marks.copy()
        marks[idx] += shifts(np.stack([e[i - a0 - pad:i + a1 + pad] for i in marks[idx]]), pad)
    ibi = np.diff(marks)[good[:-1] & good[1:]] / fs if len(marks) > 1 else np.zeros(0)
    beats = Beats(60 / float(np.median(ibi)) if len(ibi) else np.nan, float(a[lags].max()), marks, good)
    pre, post = int(PRE_S * fs), int(POST_S * fs)
    g = marks[good & (marks >= pre) & (marks + post <= len(e))]
    beats.n_good = len(g)
    if len(g) >= 5:                                                        # the quality check on the 18-35 Hz ensemble
        z = env[0][0]
        S = np.array([z[i - pre:i + post] for i in g])
        ao, ac, prom, h = ao_ac(S.mean(0), fs, T)
        lvet = lambda E: (lambda o, c: (c - o) * 1e3)(*ao_ac(E, fs, T)[:2])
        beats.contrast = prom / (h - np.median(S.mean(0)) + 1e-30)
        beats.split_ms = abs(lvet(S[0::2].mean(0)) - lvet(S[1::2].mean(0)))
    return beats
