"""Hand-crafted BP features, one function per paper family (pure functions).

Every per-beat function takes one beat (foot to next foot) and fs and returns a dict of floats,
so algorithms can mix families and `aggregate` reduces beats to one value per recording.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal

from radarpipe.bp import beats as bt
from radarpipe.bp import signal as sig

EPS = 1e-12
WIDTH_LEVELS = (0.10, 0.25, 0.33, 0.50, 0.66, 0.75)


# ------------------------------------------------------------------ pulse-wave analysis
def _smoothed(p: np.ndarray, fs: float) -> np.ndarray:
    """Savitzky-Golay (cubic, ~50 ms) before derivatives: raw 2nd differences are mostly noise."""
    n = len(p)
    return signal.savgol_filter(p, min(n - (n % 2 == 0), max(5, int(0.05 * fs) | 1)), 3) if n >= 7 else p


def _crossings(d2: np.ndarray, lo: int, hi: int, rising: bool) -> np.ndarray:
    """Indices in [lo, hi) where d2 changes sign (- -> + if rising, else + -> -)."""
    seg = d2[lo:hi + 1]
    if len(seg) < 2:
        return np.zeros(0, int)
    hit = (seg[:-1] < 0) & (seg[1:] >= 0) if rising else (seg[:-1] > 0) & (seg[1:] <= 0)
    return np.flatnonzero(hit) + lo


def inflection(smooth: np.ndarray, i_peak: int, i_notch: int | None = None) -> int:
    """Reflected-wave inflection (augmentation point). Early reflection (type A): a shoulder on the
    upstroke = the 2nd derivative turns - -> + between the steepest upstroke and the peak. Late
    reflection (type C): the first + -> - turn between the peak and the notch. Else the peak."""
    d1 = np.gradient(smooth)
    d2 = np.gradient(d1)
    i_up = int(np.argmax(d1[: i_peak + 1])) if i_peak > 0 else 0
    early = _crossings(d2, i_up, i_peak, rising=True)
    if len(early):
        return int(early[0])
    late = _crossings(d2, i_peak + 1, i_notch if i_notch is not None else len(d2) - 1, rising=False)
    return int(late[0]) if len(late) else i_peak


def _level_crossing(p: np.ndarray, i_peak: int, level: float, after: bool) -> float:
    """Sub-sample index where p crosses `level`: the last upward crossing before the peak or the
    first downward crossing after it (linear interpolation); the beat edge if never crossed."""
    if after:
        below = np.flatnonzero(p[i_peak:] < level)
        if not len(below):
            return float(len(p) - 1)
        j = i_peak + int(below[0])
        return j - 1 + (p[j - 1] - level) / (p[j - 1] - p[j] + EPS)
    below = np.flatnonzero(p[: i_peak + 1] < level)
    if not len(below):
        return 0.0
    j = int(below[-1])
    return j + (level - p[j]) / (p[j + 1] - p[j] + EPS)


def pulse_wave_features(beat: np.ndarray, fs: float) -> dict[str, float]:
    """Vysotskaya 2023: amplitude and timing features of one pulse wave.

    SUT systolic upstroke time, DT diastolic time, SWx / DWx systolic / diastolic width at x% of
    the pulse height (at the level crossings, interpolated), TR time of the reflected-wave
    inflection (`inflection`), notch = dicrotic notch height, pp = pulse height in radar units.
    Shape amplitudes are normalised by the pulse height, so they do not depend on the radar gain
    (the paper scales them with a cuff reading instead); `pp` keeps the amplitude, whose session-
    relative value (`relative_amplitude`) stands in for pulse pressure, a top correlate there.
    Inflection and notch rules are not given in the paper (ours: see `inflection`; notch = first
    local minimum after the peak).
    """
    p = beat - beat.min()
    height = p.max() + EPS
    i_s = int(np.argmax(p))
    n = len(p)
    after = p[i_s: i_s + max(3, int(0.6 * (n - i_s)))]
    minima = np.flatnonzero((after[1:-1] < after[:-2]) & (after[1:-1] <= after[2:]))
    i_notch = i_s + int(minima[0]) + 1 if len(minima) else None
    i_pr = inflection(_smoothed(p, fs), i_s, i_notch)
    out = {"sut_s": i_s / fs, "dt_s": (n - i_s) / fs, "tr_s": i_pr / fs, "pp": float(height),
           "reflection_rel": float(p[i_pr] / height),
           "notch_rel": float(p[i_notch] / height) if i_notch is not None else float("nan"),
           "augmentation": float((height - p[i_pr]) / height * (1 if i_pr < i_s else -1))}
    for level in WIDTH_LEVELS:
        tag = int(round(level * 100))
        out[f"sw{tag}_s"] = (i_s - _level_crossing(p, i_s, level * height, after=False)) / fs
        out[f"dw{tag}_s"] = (_level_crossing(p, i_s, level * height, after=True) - i_s) / fs
    return out


def relative_amplitude(rows: list[dict[str, float]], key: str = "pp") -> None:
    """Adds `<key>_rel` = beat amplitude / session median (in place): radar gain and distance
    cancel, changes of pulse pressure within the session remain."""
    ref = np.nanmedian([r[key] for r in rows]) if rows else np.nan
    for r in rows:
        r[f"{key}_rel"] = float(r[key] / ref) if ref > 0 else float("nan")


def half_level_area(beat: np.ndarray, fs: float) -> float:
    """Singh 2023 AUC: area of the peak-normalised beat above the 0.5 level (seconds).
    A sharper pulse (higher PWV) gives a smaller area."""
    p = (beat - beat.min()) / (np.ptp(beat) + EPS)
    return float(np.clip(p - 0.5, 0, None).sum() / fs)


def pulse_width(beat: np.ndarray, fs: float, level: float = 0.25) -> float:
    """CardiacDuration 2025 PW25: time the beat spends above min + level * (max - min)."""
    return float(np.count_nonzero(beat >= beat.min() + level * np.ptp(beat)) / fs)


def mmbp_features(beat: np.ndarray, fs: float) -> dict[str, float]:
    """mmBP 2022: max peak, first inflection point, max/min and max/inflection ratios, mean,
    variance. The ratios of a zero-mean radar signal are unstable, so they are taken relative
    to the beat minimum and mean (ours): MMR = (max-mean)/(mean-min), MIR = max/FIP heights."""
    p = beat - beat.min()
    i_s = int(np.argmax(p))
    zc = _crossings(np.gradient(np.gradient(_smoothed(p, fs))), i_s, len(p) - 1, rising=True)
    fip = float(p[zc[0]]) if len(zc) else float("nan")
    mean = p.mean()
    return {"mp": float(p.max()), "fip": fip, "mmr": float((p.max() - mean) / (mean + EPS)),
            "mir": float(p.max() / (fip + EPS)) if np.isfinite(fip) else float("nan"),
            "mean": float(mean), "var": float(p.var())}


def aggregate(rows: list[dict[str, float]]) -> dict[str, float]:
    """Median over beats, ignoring NaN; empty -> {}."""
    if not rows:
        return {}
    keys = rows[0].keys()
    return {k: float(np.nanmedian([r.get(k, np.nan) for r in rows])) for k in keys}


# ------------------------------------------------------------------ cardiac timing
@dataclass
class CardiacTiming:
    s1: np.ndarray            # systole onsets (s)
    s2: np.ndarray            # diastole onsets (s), NaN where not found
    systolic_s: np.ndarray    # per beat
    diastolic_s: np.ndarray
    ibi_s: np.ndarray


def cardiac_timing(integrated: np.ndarray, fs: float, beat_period_s: float,
                   systole_window: tuple[float, float] = (0.20, 0.50)) -> CardiacTiming:
    """Systole / diastole split from the two peaks per beat of the integrated spectrum.

    CardiacDuration 2025 segments the integrated spectrum with an HSMM or a U-Net trained on
    ECG labels (systole = R-peak to T-wave end). Without ECG we use an unsupervised rule (ours):
    S1 = the largest peak of each cardiac cycle, S2 = the largest peak in
    [S1 + 0.20 s, S1 + min(0.50 s, 0.6 IBI)]. If the "systoles" come out longer than the
    "diastoles" at a resting heart rate, the larger peak was the second heart sound: roles swap.
    """
    env = sig.lowpass(integrated, fs, 15.0, order=2) if fs > 40 else integrated
    s1 = bt.detect_peaks(env, fs, max_rate_hz=1.3 / beat_period_s, prominence=0.5)
    s2 = np.full(len(s1), np.nan)
    for i, a in enumerate(s1):
        ibi = (s1[i + 1] - a) / fs if i + 1 < len(s1) else beat_period_s
        lo = a + int(systole_window[0] * fs)
        hi = min(len(env) - 1, a + int(min(systole_window[1], 0.6 * ibi) * fs))
        if hi > lo + 2:
            peaks, _ = signal.find_peaks(env[lo:hi + 1])
            if len(peaks):
                s2[i] = (lo + peaks[np.argmax(env[lo + peaks])]) / fs
    t1 = s1 / fs
    ibi = np.diff(t1)
    systolic = (s2 - t1)[:-1] if len(t1) > 1 else np.zeros(0)
    ok = np.isfinite(systolic)
    if ok.sum() >= 3 and np.median(ibi[ok]) > 0.6 and np.median(systolic[ok]) > np.median((ibi - systolic)[ok]):
        # detected "S1" is really S2: the next beat starts at this beat's S2
        t1, s2 = s2[np.isfinite(s2)], t1[1:][np.isfinite(s2[:-1])]
        s2 = np.r_[s2, np.nan][: len(t1)]
        ibi = np.diff(t1)
        systolic = (s2 - t1)[:-1] if len(t1) > 1 else np.zeros(0)
    return CardiacTiming(s1=t1, s2=s2, systolic_s=systolic, diastolic_s=ibi - systolic, ibi_s=ibi)


# ------------------------------------------------------------------ transit time
@dataclass
class TransitTimes:
    distal_s: np.ndarray       # distal pulse feet (s)
    proximal_s: np.ndarray     # proximal events (s), aligned with distal_s
    ptt_s: np.ndarray          # raw per-beat PTT
    keep: np.ndarray           # plausible and not an outlier
    window_s: float            # broad-search window w*


def proximal_events(proximal: np.ndarray, fs: float, distal_s: np.ndarray,
                    w_range_s: tuple[float, float] = (0.10, 0.30), step_s: float = 0.005,
                    delta_s: float = 0.030, interior: float = 0.8) -> tuple[np.ndarray, float]:
    """PolyPulse broad/refined search, made well-posed.

    Broad: for each distal foot t the proximal event is the maximum of the proximal signal in
    [t - w, t]. The paper picks w* = argmax_w sum_i SCG[event_i(w)], but the windows are nested,
    so that sum never decreases with w: as printed it picks the window that fits the worst beat.
    Here the paper's score is kept but only over windows whose events are real local maxima
    (>= `interior` of them strictly inside the window, not on an edge) and consistent from beat
    to beat (PTT spread, MAD, within 10 % + 1 ms of the best): w* = the smallest such window
    reaching 98 % of the best score. The aortic opening is the LARGEST SCG peak, a consistent
    small ripple next to the foot is not. Refined: each event is re-searched within +-delta
    around its OWN broad event (it may sit just outside the window)."""
    n = len(proximal)

    def argmax_in(t0, t1):
        a, b = max(0, int(np.floor(t0 * fs))), min(n - 1, int(np.ceil(t1 * fs)))
        if b <= a:
            return None
        i = a + int(np.argmax(proximal[a:b + 1]))
        return bt.parabolic(proximal, i) / fs

    widths = np.arange(w_range_s[0], w_range_s[1] + 1e-9, step_s)
    broad, spread, covered, score = [], [], [], []
    for w in widths:
        ev = np.array([np.nan if (e := argmax_in(t - w, t)) is None else e for t in distal_s])
        ptt = distal_s - ev
        ok = np.isfinite(ptt)
        broad.append(ev)
        covered.append(np.mean((ptt[ok] > 2 / fs) & (ptt[ok] < w - 2 / fs)) if ok.any() else 0.0)
        spread.append(np.median(np.abs(ptt[ok] - np.median(ptt[ok]))) if ok.sum() >= 3 else np.inf)
        score.append(np.sum(proximal[np.round(ev[ok] * fs).astype(int)]) if ok.any() else -np.inf)
    spread, covered, score = np.array(spread), np.array(covered), np.array(score)
    usable = covered >= interior
    if not usable.any():
        usable = covered >= covered.max()
    usable &= spread <= 1.1 * spread[usable].min() + 1e-3
    top = score[usable].max()
    k = int(np.flatnonzero(usable & (score >= top - 0.02 * abs(top)))[0])
    events = [np.nan if not np.isfinite(e) or (r := argmax_in(e - delta_s, e + delta_s)) is None else r
              for e in broad[k]]
    return np.array(events, float), float(widths[k])


def clean_series(values: np.ndarray, plausible: tuple[float, float], z_max: float = 2.0) -> np.ndarray:
    """PolyPulse PTT post-processing mask: physiological range, then |z| <= 2."""
    keep = np.isfinite(values) & (values >= plausible[0]) & (values <= plausible[1])
    if keep.sum() > 2:
        v = values[keep]
        z = np.abs(v - v.mean()) / (v.std() + EPS)
        idx = np.flatnonzero(keep)
        keep[idx[z > z_max]] = False
    return keep


def transit_times(proximal: np.ndarray, distal: np.ndarray, fs: float,
                  plausible_s: tuple[float, float] = (0.05, 0.35), **search) -> TransitTimes:
    """Per-beat PTT from a proximal (chest SCG-like) and a distal (arterial pulse) signal."""
    peaks = bt.detect_peaks(distal, fs)
    feet = bt.tangent_feet(distal, peaks, fs) / fs
    prox, w = proximal_events(proximal, fs, feet, **search)
    ptt = feet - prox
    return TransitTimes(distal_s=feet, proximal_s=prox, ptt_s=ptt,
                        keep=clean_series(ptt, plausible_s), window_s=w)


def smoothed_median(values: np.ndarray, keep: np.ndarray, kernel: int = 5) -> float:
    """PolyPulse: moving average over 5 kept beats, then the median of the session."""
    v = values[keep]
    if not len(v):
        return float("nan")
    k = min(kernel, len(v))
    return float(np.median(np.convolve(v, np.ones(k) / k, mode="valid")))
