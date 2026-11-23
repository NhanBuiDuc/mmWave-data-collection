"""Cardiac timing from the 60-GHz radar alone (no blood pressure is read or used here): left-ventricular ejection time
LVET (aortic opening AO -> aortic closure AC), diastolic time Td = RR - LVET and the rate-corrected LVETI = LVET +
1.7 x HR (Weissler 1968), per 30-s window (step 15 s) of the seated steps (steps.csv type radar / rest: protocol timing
only) of the 11 study sessions (results/bpstudy/study11/protocol.json) + the 3 sessions of 05/11 (Manh, SamChen,
ChengChun). Float32 / complex64 and 105 signals at a time from the 05/11 sessions on (memory; the 11 were run in
float64, the same values within rounding).
    signals   chest bin (largest moving power in 0.30-0.70 m) +-3 bins, 12 channels + 63 steered beams (grid63):
              525 unwrapped-phase displacements (spbench.est.signals, Taubin circle), 2nd derivative (acceleration)
    envelope  per band (hf 18-35 Hz, the Doppler-radar SCG band of IEEE Sensors J. 18; lf 7-35 Hz) |Hilbert| low-passed
              15 Hz, / median, clipped at the 98th percentile (motion bursts), band-passed 0.8-15 Hz (breathing
              harmonics out), z-scored
    period    from the envelopes alone: S(lag) = mean autocorrelation of the 20 most periodic signals at each lag,
              the shortest local maximum in 0.42-1.5 s reaching 0.85 x the largest (pitch rule: 2 beats score as high
              as 1). The SP4 rate (spbench.est) is kept as a column only: it misses some subjects (Farchan 70 vs 95 /min)
              per band the 20 signals of largest autocorrelation within +-10 % of the period averaged; the period
              refined on their mean
    beats     on the mean of the two band envelopes: peaks >= 0.6 period apart -> median beat -> matched filter -> peaks
              >= 0.65 period apart, each snapped to the envelope maximum (+-60 ms); rejected: a motion burst (raw
              envelope > 3x the median beat's) or an interval outside 0.7-1.3x the median
    AO / AC   ensemble average of each band's envelope over the good beats: AO = largest peak within +-60 ms of the beat
              mark, AC = largest peak in AO + [180 ms, min(420 ms, 0.55 RR)], LVET = AC - AO; the same on the odd and on
              the even beats (split half) and beat by beat (median). The window range is rate independent: the Weissler
              line is a test (b), not a prior. Systole < diastole at these rates fixes which complex is AO.
    quality   radar only, set a priori (not tuned on the H10): >= 15 good beats, periodicity >= 0.3, AC contrast (AC
              prominence / AO height above the ensemble median) >= 0.1, |LVET odd - even| <= 20 ms; primary band hf.
              Session values = medians over its ok windows; 'reliable' = >= 5 ok windows and >= 40 % of the windows ok
              (chosen after the run, radar quantities only; the H10 confirms it: the 3 sessions below are the poor ones)
Validation without BP (the Polar H10 is never an input): (a) H10 R-peaks (bpfeat.h10ref, offset fitted per window)
against the AO marks: sensitivity, PPV, jitter (SD of AO - R; also AC - R), beat-interval error of matched beat pairs,
HR error; (b) LVET vs HR (Theil-Sen pooled, within session, between sessions) against Weissler 413 - 1.7 HR;
(c) within-session SD of window LVET and first / second half medians.
python results/bpfeat/run_cardiac_timing.py [session-name-part ...] [--redo] [--sqi (only beats whose hf envelope
correlates >= 0.5 with the window template; results/bpdl N4; -> 25_cardiac_timing_sqi/)] [--refine (per-beat refined marks,
run_beat_refine.py; -> 25_cardiac_timing_refined/)]
-> results/bpfeat/25_cardiac_timing/cardiac_timing.csv (per session), windows.csv (per window), validation_sessions.csv
   (H10 columns, kept apart from the radar features), validation.txt; windows/<session>.csv cached per session"""
import torch  # noqa: F401  (before numpy on this PC)
import csv
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal, stats
from scipy.signal import find_peaks, hilbert

from radarpipe.bpfeat import h10ref
from radarpipe.bpstudy import data
from radarpipe.dsp.filters import bandpass, lowpass
from radarpipe.spbench import adc, est
from radarpipe.spbench.bench2 import beam_weights

OUT = Path("results/bpfeat/25_cardiac_timing")
REFINE = False                                                             # --refine -> 25_cardiac_timing_refined
SQI = False                                                                # --sqi -> 25_cardiac_timing_sqi
WIN_S, STEP_S, SPREAD, TOP = 30.0, 15.0, 3, 20
GATE_M = (0.30, 0.70)
BANDS = {"hf": (18.0, 35.0), "lf": (7.0, 35.0)}
AO_TOL_S, AC_S, AC_RR = 0.06, (0.18, 0.42), 0.55
PRE_S, POST_S = 0.35, 1.0
PRIMARY = "hf"
MIN_BEATS, MIN_PER, MIN_CONTRAST, MAX_SPLIT_MS = 15, 0.3, 0.1, 20.0
MIN_OK, MIN_SHARE = 5, 0.4                                                # session flag 'reliable' (radar only)
LAG_S = (0.42, 1.5)                                                       # beat period search, 40-143 /min
SP4 = {"spread_m": 0.141, "stft_s": 4.0, "with_channels": True}


def sessions() -> list[Path]:
    """the labelled sessions (results/bpfeat/labelled.py: the 15 up to 05/11, then each scored new one)."""
    from labelled import sessions as labelled
    return labelled()


def seated_steps(folder: Path) -> list[tuple[str, int, int]]:
    with open(folder / "steps.csv", encoding="utf-8-sig") as f:
        return [(s["name"], int(s["frame_start"]), int(s["frame_end"])) for s in csv.DictReader(f)
                if s["type"] in ("radar", "rest") and s["status"] == "done"]


def acf(Z: np.ndarray) -> np.ndarray:
    """normalised autocorrelation of every row (FFT), lags 0 .. n-1."""
    n = Z.shape[-1]
    X = np.fft.rfft(Z, 2 * n, axis=-1)
    a = np.fft.irfft(np.abs(X) ** 2, 2 * n, axis=-1)[..., :n]
    return a / (a[..., :1] + 1e-30)


def envelopes(acc: np.ndarray, fs: float, band, chunk: int = 105) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """[signal, frame] acceleration -> (z-scored envelopes, raw envelopes / median, autocorrelation up to LAG_S),
    float32, `chunk` signals at a time (memory)."""
    Z, E = np.empty(acc.shape, np.float32), np.empty(acc.shape, np.float32)
    for i in range(0, len(acc), chunk):
        e = lowpass(np.abs(hilbert(bandpass(acc[i:i + chunk], fs, band), axis=1)), fs, 15.0)
        e = e / (np.median(e, 1, keepdims=True) + 1e-30)
        c = bandpass(np.minimum(e, np.percentile(e, 98, axis=1, keepdims=True)), fs, (0.8, 15.0))  # bursts clipped;
        Z[i:i + chunk], E[i:i + chunk] = c / (c.std(1, keepdims=True) + 1e-30), e   # > 0.8 Hz: breathing harmonics
    n = int(LAG_S[1] * fs) + 2                                             # (0.5-0.75 Hz) out, they made the
    return Z, E, np.concatenate([acf(Z[i:i + chunk])[:, :n] for i in range(0, len(Z), chunk)])  # acf peak at 1.3-1.5 s


def beat_period(B: dict, fs: float) -> float:
    """pitch rule on the curve S(lag) = mean autocorrelation of the TOP signals at that lag (both bands): the
    shortest local maximum in LAG_S reaching 0.85 x the largest (a lag of 2 beats scores as high as 1 beat)."""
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


def parabolic(y: np.ndarray, i: int) -> float:
    """sub-sample peak position (5 ms frames)."""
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


def per_beat(e: np.ndarray, marks: np.ndarray, fs: float, T: float) -> tuple[np.ndarray, np.ndarray]:
    """beat-by-beat AO and AC (frames) on one band envelope."""
    h = int(AO_TOL_S * fs)
    ao, ac = [], []
    for m in marks:
        a = max(0, m - h) + int(np.argmax(e[max(0, m - h):m + h + 1]))
        i0, i1 = a + int(AC_S[0] * fs), min(len(e), a + int(min(AC_S[1], AC_RR * T) * fs) + 1)
        ao.append(a)
        ac.append(i0 + int(np.argmax(e[i0:i1])) if i1 > i0 + 2 else -1)
    return np.array(ao), np.array(ac)


def h10_check(H: np.ndarray, ao_t: np.ndarray, ac_t: dict, t0: float, t1: float) -> dict:
    """validation only: H10 R-peaks (offset fitted, bpfeat.h10ref.align) against the radar AO marks and AC times."""
    a = h10ref.align(ao_t, H, t0, t1)
    if "delta_s" not in a:
        return {}
    Hh = H[(H >= t0 + 1) & (H < t1 - 1)] + a["delta_s"]
    j = np.abs(Hh[:, None] - ao_t[None]).argmin(1)
    ok = np.abs(ao_t[j] - Hh) <= h10ref.TOL_S
    pair = ok[:-1] & ok[1:] & (np.diff(j) == 1)
    err = (np.diff(ao_t[j]) - np.diff(Hh))[pair] * 1e3
    out = {"h10_hr": a["hr_h10"], "hr_err": a["hr_radar"] - a["hr_h10"], "sens": a["sensitivity"], "ppv": a["ppv"],
           "jit_ao_ms": a["jitter_ms"], "ibi_mae_ms": float(np.mean(np.abs(err))) if len(err) else np.nan,
           "ibi_bias_ms": float(np.mean(err)) if len(err) else np.nan, "n_ibi": int(pair.sum())}
    for k, t in ac_t.items():                                              # AC - R spread: a real event is time-locked
        r = (t[j] - Hh)[ok & np.isfinite(t[j])]
        out[f"jit_ac_{k}_ms"] = float(np.std(r) * 1e3) if len(r) > 4 else np.nan
    return out


def window_row(x: np.ndarray, r: np.ndarray, lam: float, fs: float, W: np.ndarray) -> tuple[dict, dict]:
    """radar row of one window x [frame, ch, bin] complex128 + what the H10 check needs."""
    gate = np.flatnonzero((r >= GATE_M[0]) & (r <= GATE_M[1]))
    b = int(gate[np.argmax(((np.abs(x - x.mean(0)) ** 2).mean((0, 1)))[gate])])
    hr, conf = est.estimate(x, r, lam, fs, beams=W, **SP4)
    row = {"bin": b, "hr_sp4": hr, "sp4_conf": conf}
    if not np.isfinite(hr):
        return row, {}
    xs = x[:, :, max(1, b - SPREAD):b + SPREAD + 1]
    D = est.signals(np.concatenate([xs, np.einsum("fcb,cd->fdb", xs, W.astype(np.complex64))], axis=1), lam, "circle")
    acc = (np.gradient(np.gradient(D, axis=1), axis=1) * fs * fs).astype(np.float32)   # mm/s^2
    del D
    B = {k: envelopes(acc, fs, band) for k, band in BANDS.items()}
    del acc
    T = beat_period(B, fs)                                                 # from the envelopes alone (the SP4 rate
    if not np.isfinite(T):                                                 # misses some subjects: Farchan 70 vs 95)
        return row, {}
    lags = slice(int(0.9 * T * fs), int(1.1 * T * fs) + 1)                 # signals ranked at that period
    env = {k: top_mean(v, lags) for k, v in B.items()}
    del B
    e = np.mean([v[0] for v in env.values()], 0)
    raw = np.mean([v[1] for v in env.values()], 0)
    a = acf(e[None])[0]
    T = (lags.start + int(np.argmax(a[lags]))) / fs                        # refined on the detection envelope
    row |= {"T_env_s": T, "periodicity": float(a[lags].max())}
    marks, good = beat_marks(e, raw, fs, T)
    if REFINE:                                                             # run_beat_refine.py: each good mark moved to
        pad, a0, a1 = int(0.025 * fs), int(0.15 * fs), int(0.35 * fs)      # its best match with the envelope template
        idx = np.flatnonzero(good & (marks >= a0 + pad) & (marks + a1 + pad <= len(e)))   # (H10 jitter 26 -> 14 ms)
        if len(idx) >= 6:
            from run_beat_refine import shifts
            marks = marks.copy()
            marks[idx] += shifts(np.stack([e[i - a0 - pad:i + a1 + pad] for i in marks[idx]]), pad)
    pre, post = int(PRE_S * fs), int(POST_S * fs)
    g = marks[good & (marks >= pre) & (marks + post <= len(e))]
    if SQI and len(g) >= 5:                                                # --sqi (results/bpdl N4): only the beats whose
        Z = np.stack([env[PRIMARY][0][i - pre:i + post] for i in g])       # hf envelope correlates >= 0.5 with the window
        g = g[np.array([np.corrcoef(v, Z.mean(0))[0, 1] for v in Z]) >= 0.5]   # template enter the ensembles
    ibi = np.diff(marks)[good[:-1] & good[1:]] / fs if len(marks) > 1 else np.zeros(0)
    row |= {"n_beats": len(marks), "n_good": len(g), "hr": 60 / np.median(ibi) if len(ibi) else np.nan,
            "rr_ms": 1e3 * np.median(ibi) if len(ibi) else np.nan}
    val = {"ao_t": marks / fs, "ac_t": {}}
    for k, (z, _, per) in env.items():
        row[f"per_{k}"] = per
        if len(g) < 5:
            continue
        S = np.array([z[i - pre:i + post] for i in g])
        ao, ac, prom, h = ao_ac(S.mean(0), fs, T)
        lv = lambda E: (lambda o, c: (c - o) * 1e3)(*ao_ac(E, fs, T)[:2])
        bao, bac = per_beat(z, g, fs, T)
        bl = (bac - bao)[bac > 0] / fs * 1e3
        row |= {f"lvet_{k}": (ac - ao) * 1e3, f"lvet_odd_{k}": lv(S[0::2].mean(0)), f"lvet_even_{k}": lv(S[1::2].mean(0)),
                f"lvet_beat_{k}": float(np.median(bl)) if len(bl) else np.nan,
                f"lvet_beat_iqr_{k}": float(np.subtract(*np.percentile(bl, [75, 25]))) if len(bl) else np.nan,
                f"ao_off_{k}_ms": ao * 1e3, f"ac_contrast_{k}": prom / (h - np.median(S.mean(0)) + 1e-30)}
        ac_t = np.full(len(marks), np.nan)                                 # AC time of every mark (good beats only)
        ac_t[np.searchsorted(marks, g)] = np.where(bac > 0, bac / fs, np.nan)
        val["ac_t"][k] = ac_t
    return row, val


def run_session(folder: Path, max_windows: int | None = None) -> pd.DataFrame:
    info = json.loads((folder / "session.json").read_text(encoding="utf-8")) if (folder / "session.json").exists() else {}
    data.CHUNK = min(data.CHUNK, 250)                                      # a missing cube is built in small ADC chunks
    c = data.cube(folder)
    rF, inv, fs, lam, r = c["rF"], c["invalid"], float(c["fs"]), float(c["lam"]), c["rBins"]
    del c
    W = beam_weights(adc.recording(folder).config, "grid63")
    H = h10ref.beat_times(folder) if (folder / "h10" / "hr.csv").exists() else None
    N, S = int(WIN_S * fs), int(STEP_S * fs)
    rows = []
    for name, f0, f1 in seated_steps(folder):
        for s0 in range(f0, min(f1, len(rF)) - N + 1, S):
            t = time.time()
            x = rF[s0:s0 + N].copy()                                      # complex64 (memory)
            v = ~inv[s0:s0 + N]
            if v.mean() < 0.9:
                continue
            x[~v] = x[v].mean(0)
            row, val = window_row(x, r, lam, fs, W)
            t0 = s0 / fs
            row = {"session": folder.name, "subject": info.get("subject", ""), "step": name, "t0_s": t0,
                   "missing": float(1 - v.mean())} | row
            if H is not None and len(val.get("ao_t", [])) >= 5:
                row |= h10_check(H, t0 + val["ao_t"], {k: t0 + a for k, a in val["ac_t"].items()}, t0, t0 + WIN_S)
            rows.append(row)
            print(f"  {folder.name} {name} t0 {t0:6.0f} hr {row.get('hr', np.nan):5.1f} per {row.get('periodicity', np.nan):.2f}"
                  f" good {row.get('n_good', 0):2d} lvet hf {row.get('lvet_hf', np.nan):4.0f} ({row.get('lvet_odd_hf', np.nan):4.0f}/"
                  f"{row.get('lvet_even_hf', np.nan):4.0f}) c {row.get('ac_contrast_hf', np.nan):.2f} lf {row.get('lvet_lf', np.nan):4.0f}"
                  f" | h10 sens {row.get('sens', np.nan):.2f} jit ao {row.get('jit_ao_ms', np.nan):3.0f} ac {row.get('jit_ac_hf_ms', np.nan):3.0f}"
                  f" ibi {row.get('ibi_mae_ms', np.nan):3.0f}  {time.time() - t:.1f}s", flush=True)
            if max_windows and len(rows) >= max_windows:
                return pd.DataFrame(rows)
    return pd.DataFrame(rows)


def theil(x, y) -> tuple[float, float]:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return np.nan, np.nan
    s, i, _, _ = stats.theilslopes(y[ok], x[ok])
    return float(s), float(i)


def gate(Wd: pd.DataFrame, k: str) -> pd.Series:
    """radar-only window quality (set a priori, not tuned on the H10)."""
    return ((Wd.n_good >= MIN_BEATS) & (Wd.periodicity >= MIN_PER) & (Wd[f"ac_contrast_{k}"] >= MIN_CONTRAST)
            & ((Wd[f"lvet_odd_{k}"] - Wd[f"lvet_even_{k}"]).abs() <= MAX_SPLIT_MS))


def derive(Wd: pd.DataFrame) -> pd.DataFrame:
    Wd = Wd.copy()
    for k in BANDS:
        Wd[f"ok_{k}"] = gate(Wd, k)
    Wd["ok"], Wd["lvet_ms"] = Wd[f"ok_{PRIMARY}"], Wd[f"lvet_{PRIMARY}"]
    Wd["td_ms"], Wd["lveti_ms"] = Wd.rr_ms - Wd.lvet_ms, Wd.lvet_ms + 1.7 * Wd.hr
    return Wd


def summarise(Wd: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    rows, vrows, lines = [], [], []
    for s, g in Wd.groupby("session", sort=False):
        k = g[g.ok]
        half = k.t0_s <= k.t0_s.median()
        q = lambda v: float(np.subtract(*np.nanpercentile(v, [75, 25]))) if len(v) else np.nan
        rows.append({"session": s, "subject": g.subject.iloc[0], "n_windows": len(g), "n_ok": len(k),
                     "lvet_ms": k.lvet_ms.median(), "lvet_iqr_ms": q(k.lvet_ms), "td_ms": k.td_ms.median(),
                     "lveti_ms": k.lveti_ms.median(), "hr_bpm": k.hr.median(), "rr_ms": k.rr_ms.median(),
                     "lvet_beat_ms": k[f"lvet_beat_{PRIMARY}"].median(), "n_ok_lf": int(g.ok_lf.sum()),
                     "lvet_lf_ms": g.lvet_lf[g.ok_lf].median(), "quality": len(k) / max(1, len(g)),
                     "periodicity": g.periodicity.median(), "lvet_sd_ms": k.lvet_ms.std(),
                     "lvet_half1_ms": k.lvet_ms[half].median(), "lvet_half2_ms": k.lvet_ms[~half].median(),
                     "slope_ms_bpm": theil(k.hr.to_numpy(float), k.lvet_ms.to_numpy(float))[0] if len(k) >= 5 else np.nan,
                     "reliable": bool(len(k) >= MIN_OK and len(k) / max(1, len(g)) >= MIN_SHARE)})
        if "sens" in g and g.sens.notna().any():
            vrows.append({"session": s, "subject": g.subject.iloc[0], "n_windows": int(g.sens.notna().sum()),
                          **{c: g[c].median() for c in ("h10_hr", "hr_err", "sens", "ppv", "jit_ao_ms", "jit_ac_hf_ms",
                                                         "jit_ac_lf_ms", "ibi_mae_ms", "ibi_bias_ms") if c in g},
                          "hr_err_ok": k.hr_err.median() if len(k) else np.nan,
                          "jit_ao_ok": k.jit_ao_ms.median() if len(k) else np.nan,
                          "jit_ac_hf_ok": k.jit_ac_hf_ms.median() if len(k) else np.nan})
    Ss, V = pd.DataFrame(rows), pd.DataFrame(vrows)
    K = Wd[Wd.ok].copy()
    rel = set(Ss.session[Ss.reliable])
    lines.append(f"windows {len(Wd)}, ok {len(K)} ({len(K) / max(1, len(Wd)):.0%}); reliable sessions (>= {MIN_OK} ok "
                 f"windows and >= {MIN_SHARE:.0%} of them, radar only): {len(rel)} / {len(Ss)}: "
                 + ", ".join(Ss.subject[Ss.reliable]))
    if len(V):
        lines.append("(a) H10 (all windows with a check, median over sessions of the session medians): "
                     f"sens {V.sens.median():.2f} ppv {V.ppv.median():.2f} AO jitter {V.jit_ao_ms.median():.0f} ms, "
                     f"AC(hf) jitter {V.jit_ac_hf_ms.median():.0f} ms, IBI MAE {V.ibi_mae_ms.median():.0f} ms, "
                     f"HR err {V.hr_err.median():+.1f} bpm")
        A = Wd[Wd.h10_hr.notna()]
        lines.append(f"    every window (n {len(A)}): |HR - H10| median beats {(A.hr - A.h10_hr).abs().median():.1f} bpm, "
                     f"SP4 {(A.hr_sp4 - A.h10_hr).abs().median():.1f}; within 5 bpm beats "
                     f"{((A.hr - A.h10_hr).abs() <= 5).mean():.0%}, SP4 {((A.hr_sp4 - A.h10_hr).abs() <= 5).mean():.0%}")
        Kh = K[K.sens.notna()] if "sens" in K else K.iloc[:0]
        if len(Kh):
            lines.append(f"    ok windows only (n {len(Kh)}): sens {Kh.sens.median():.2f} ppv {Kh.ppv.median():.2f} AO jitter "
                         f"{Kh.jit_ao_ms.median():.0f} ms AC(hf) {Kh.jit_ac_hf_ms.median():.0f} ms AC(lf) "
                         f"{Kh.jit_ac_lf_ms.median():.0f} ms IBI MAE {Kh.ibi_mae_ms.median():.0f} ms |HR err| "
                         f"{Kh.hr_err.abs().median():.1f} bpm; window HR radar vs H10 r = "
                         f"{np.corrcoef(Kh.hr, Kh.h10_hr)[0, 1]:.2f}")
    for band, sel in [(b, r) for r in ("all", "reliable") for b in BANDS]:
        K = Wd[Wd[f"ok_{band}"] & (Wd.session.isin(rel) if sel == "reliable" else True)]
        y = K[f"lvet_{band}"].to_numpy(float)
        b, a = theil(K.hr.to_numpy(float), y)
        dm = K.groupby("session")
        bw, _ = theil((K.hr - dm.hr.transform("mean")).to_numpy(float), (K[f"lvet_{band}"] - dm[f"lvet_{band}"].transform("mean")).to_numpy(float))
        M = K.groupby("session")[["hr", f"lvet_{band}"]].median()
        bb, ab = theil(M.hr.to_numpy(float), M[f"lvet_{band}"].to_numpy(float))
        rho = stats.spearmanr(M.hr, M[f"lvet_{band}"], nan_policy="omit")[0] if len(M) > 2 else np.nan
        boot = []                                                          # session bootstrap of the within slope
        rng = np.random.default_rng(0)
        ss = K.session.unique()
        for _ in range(500 if len(ss) > 2 else 0):
            Kb = pd.concat([K[K.session == x].assign(session=f"{x}#{i}") for i, x in enumerate(rng.choice(ss, len(ss)))])
            g = Kb.groupby("session")
            boot.append(theil((Kb.hr - g.hr.transform("mean")).to_numpy(float),
                              (Kb[f"lvet_{band}"] - g[f"lvet_{band}"].transform("mean")).to_numpy(float))[0])
        ci = np.nanpercentile(boot, [2.5, 97.5]) if boot else (np.nan, np.nan)
        lines.append(f"(b) {band} {sel} sessions (n windows {len(K)}): LVET median {np.nanmedian(y):.0f} ms (IQR {np.subtract(*np.nanpercentile(y, [75, 25])):.0f}),"
                     f" share in 250-350 ms {np.mean((y >= 250) & (y <= 350)):.0%}; slope vs HR pooled {b:+.2f} ms/bpm "
                     f"(at 70 bpm {a + 70 * b:.0f}), within session {bw:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}], between sessions {bb:+.2f} (rho {rho:+.2f}); "
                     f"Weissler -1.7, 294 at 70; LVETI median {np.nanmedian(y + 1.7 * K.hr):.0f} (Weissler 413 men / 418 women)")
    for sel, R in (("all", Ss), ("reliable", Ss[Ss.reliable])):
        d = (R.lvet_half1_ms - R.lvet_half2_ms).abs()
        lines.append(f"(c) {sel} sessions: within-session SD of window LVET median {R.lvet_sd_ms.median():.0f} ms; |first - "
                     f"second half| median {d.median():.0f} ms, max {d.max():.0f} ms; between-session SD of medians "
                     f"{R.lvet_ms.std():.0f} ms; Spearman(half1, half2) {stats.spearmanr(R.lvet_half1_ms, R.lvet_half2_ms, nan_policy='omit')[0]:+.2f}")
    return Ss, V, "\n".join(lines)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    redo = "--redo" in argv
    global OUT, REFINE, SQI
    if "--refine" in argv:
        OUT, REFINE = Path("results/bpfeat/25_cardiac_timing_refined"), True
    if "--sqi" in argv:
        OUT, SQI = Path("results/bpfeat/25_cardiac_timing_sqi"), True
    mx = next((int(a.split("=")[1]) for a in argv if a.startswith("--max=")), None)
    names = [a for a in argv if not a.startswith("--")]
    (OUT / "windows").mkdir(parents=True, exist_ok=True)
    parts = []
    for f in sessions():
        if names and not any(n in f.name for n in names):
            continue
        p = OUT / "windows" / f"{f.name}.csv"
        if p.exists() and not redo:
            parts.append(pd.read_csv(p))
            continue
        print(f.name, flush=True)
        D = run_session(f, mx)
        if not mx:
            D.to_csv(p, index=False)
        parts.append(D)
        gc.collect()
    Wd = derive(pd.concat(parts, ignore_index=True))
    Ss, V, text = summarise(Wd)
    pd.set_option("display.width", 250)
    print(Ss.round(1).to_string(index=False))
    if len(V):
        print(V.round(2).to_string(index=False))
    print(text)
    if not names and not mx:
        Wd.to_csv(OUT / "windows.csv", index=False)
        Ss.to_csv(OUT / "cardiac_timing.csv", index=False)
        V.to_csv(OUT / "validation_sessions.csv", index=False)
        (OUT / "validation.txt").write_text(text + "\n", encoding="utf-8")
        figure(Wd)
    return 0


def figure(Wd: pd.DataFrame) -> None:
    """LVET of the ok windows against the radar HR, per band, with the Weissler lines."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, len(BANDS), figsize=(6 * len(BANDS), 4.5), sharey=True)
    h = np.linspace(50, 110, 2)
    for a, k in zip(ax, BANDS):
        for i, (s, g) in enumerate(Wd[Wd[f"ok_{k}"]].groupby("session")):
            a.plot(g.hr, g[f"lvet_{k}"], "o", ms=3, color=plt.cm.tab20(i % 20), label=f"{g.subject.iloc[0]} {s[:8]}")
        a.plot(h, 413 - 1.7 * h, "k--", lw=1, label="Weissler men")
        a.plot(h, 418 - 1.6 * h, "k:", lw=1, label="Weissler women")
        a.set(title=f"{k} {BANDS[k][0]:g}-{BANDS[k][1]:g} Hz (ok windows)", xlabel="radar HR (/min)", ylabel="LVET (ms)")
        a.grid(alpha=.3)
    ax[0].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "fig_lvet_hr.png", dpi=90)
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
