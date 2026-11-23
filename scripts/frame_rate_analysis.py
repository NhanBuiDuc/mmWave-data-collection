"""Is 200 frames/s enough? Numbers only, on the recordings that exist (A1-A6 of the frame-rate question).

    python scripts/frame_rate_analysis.py [recordings/datarec] [--out results/frame_rate] [--stage load|all] [--only TEXT]

Three rates are kept apart: 200 frames/s (slow-time rate of each TX), 125 Hz (input rate of the WaveBP model) and
62.5 Hz (Nyquist frequency of 125 Hz). Recordings: the TX x loops grid (results/tx_grid) and HPF A / B / C
(results/hpf_test); all 200 frames/s, 60 s.

Front end of scripts/tx_grid_analysis.py: range FFT, mean over the loops of each TX, chest bin = most moving power in
0.30-0.70 m, frames of lost packets bridged, ONE set of weights for the whole recording (principal vector,
slowtime.site_signal); for 2 and 3 TX also "tx1": the 4 channels of TX1 alone. Only clean stretches are used:
  lost frames   dropped with +-0.25 s around them
  phase jumps   a step of the combined displacement above JUMP_UM in one frame (an unwrapping error or a pass of the
                signal through the centre of its circle), dropped with +-0.5 s around it
A1  sampling of one frame read from the cfg, and the response of the loop mean at 62.5 and 100 Hz.
A2  Welch spectrum (8 s windows, 50 % overlap, Hann, linear detrend) of the chest displacement, power in 10 bands from 0.8
    to 100 Hz, against the receiver noise as the SNR gives it: white, sigma^2 / (fs / 2) per Hz with sigma as
    floor_6_10_from_snr_um of tx_grid_analysis (sd_frame).
A3  beat-locked part of the signal: displacement high-passed at 0.8 Hz (zero phase, whole recording), beats cut from -0.15 s to
    +0.45 s round the heart-band peak; every mark refined by cross-correlation on 5-25 Hz with the mean of the OTHER beats
    (+-40 ms, parabolic, 3 rounds); repeatable power per band = cross-spectrum between the mean of the even and the mean of
    the odd beats, noise = variance of X_k(f) between all beats, both summed over the bins of the band; expected loss of the
    mean beat from the jitter left, exp(-(2 pi f sigma)^2) at the band centre; at 0.8-3 Hz also r / (1 - r) with r the median
    beat-to-beat correlation of the same recording in results/tx_grid/all.json.
A4  200 -> 125 Hz with to_125hz of radarpipe.bp.wavebp_inputs (polyphase 5/8, padtype mean) for the complex chest-bin
    series (then phase -> displacement at 125 Hz) and for the displacement; power above 62.5 Hz that is thrown away
    (displacement, velocity, 2nd derivative, I/Q minus mean) and the mean beat of the 125 Hz series (cubic interpolation
    to a 200 Hz grid at the SAME beat times) against the mean beat of the 200 Hz series.
A4 at 150 Hz: the same with resample_poly(x, 3, 4) (padtype mean), power above 75 Hz.
A5  the same comparison with the 200 Hz series passed through a zero-phase low-pass (Butterworth 4, forward-backward)
    at 62.5 / 40 / 30 / 20 / 15 / 10 Hz.
A6  power in 80-100 Hz against the receiver noise (part of A2).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

import numpy as np
from scipy import ndimage, signal as sps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from radarpipe.bp.wavebp_inputs import to_125hz  # noqa: E402
from radarpipe.dsp import heart_rate, slowtime  # noqa: E402
from radarpipe.dsp.filters import bandpass  # noqa: E402
from radarpipe.dsp.spectral import range_fft, split_tx  # noqa: E402
from radarpipe.io.recording import ADC_FILE, Recording, decode_complex_2lane  # noqa: E402
from tx_grid_analysis import GATE_M, MAX_M, SKIP_S, ZERO_RUN, bridge, wanted  # noqa: E402
from tx_test_extra import beats  # noqa: E402

BANDS = ((0.8, 3), (3, 6), (6, 10), (10, 15), (15, 20), (20, 30), (30, 45), (45, 62.5), (62.5, 80), (80, 100))
CUTOFFS = (62.5, 40, 30, 20, 15, 10)
HB = (0.8, 3.0)
JUMP_UM, JUMP_PAD_S, LOST_PAD_S = 500.0, 0.5, 0.25
WIN_S = 8.0
PRE, POST = 0.5, 0.8                       # s cut round a beat for the alignment
CUT = (-60, 120)                           # samples at 200 Hz: -0.3 s .. +0.6 s (180 samples)
MAXLAG = 12                                # samples = 60 ms
MIN_BEATS = 8
A3_CUT = (-30, 90)                         # samples at 200 Hz: -0.15 s .. +0.45 s (120 samples), the beat window of A3
A3_MAXLAG, A3_ROUNDS, A3_BAND = 8, 3, (5.0, 25.0)   # +-40 ms, rounds of alignment, band of the cross-correlation
NEAR_S = 0.05                             # A4 / A5: extreme of the other mean beat searched within +-50 ms of the 200 Hz one
FS_MODEL, FS_NYQ = 125.0, 62.5
FS_150, FS_NYQ_150 = 150.0, 75.0
FEATURE_WINDOWS = {"peak": (-0.15, 0.15), "upslope": (-0.25, 0.05), "acc_max": (-0.25, 0.25), "acc_min": (-0.25, 0.25)}   # s round the beat mark; inside the +-0.3 s of the cut


# ------------------------------------------------------------------ loading (cached)
def load(folder: Path, cache_dir: Path):
    """(recording, M [frame, tx*rx, bin], lost-frame mask, chest bin, noise covariance Rn [ch, ch] at that bin, loops).
    Rn as tx_grid_analysis: half the covariance of the difference of neighbouring loops, lost frames left out."""
    rec = Recording.load(folder)
    cfg = rec.config
    cache = cache_dir / f"{folder.name}.npz"
    if cache.exists():
        d = np.load(cache)
        return rec, d["M"], d["bad"], int(d["k"]), d["Rn"], cfg.num_loops
    fs, T, R, L = cfg.frame_rate_hz, len(cfg.tx_order), cfg.num_rx, cfg.num_loops
    C = T * R
    nb = int(cfg.range_bin(MAX_M)) + 1
    lo, hi = cfg.bin_gate(*GATE_M)
    keep = hi + 4
    per_frame = cfg.bytes_per_frame // 2
    chunk = max(20, 3000 // cfg.chirps_per_frame)
    parts, bads = [], []
    rn = np.zeros((keep, C, C), np.complex128)
    count = 0
    with (folder / ADC_FILE).open("rb") as fh:
        for first in range(int(SKIP_S * fs), rec.num_frames, chunk):
            n = min(chunk, rec.num_frames - first)
            fh.seek(first * cfg.bytes_per_frame)
            raw = np.fromfile(fh, dtype="<i2", count=n * per_frame)
            n = len(raw) // per_frame
            if not n:
                break
            raw = raw[:n * per_frame]
            zero = (raw.reshape(n, -1, ZERO_RUN) == 0).all(-1).any(-1)
            bads.append(zero)
            cube = decode_complex_2lane(raw, cfg.sample_swap == 1).reshape(n, cfg.chirps_per_frame, R, cfg.num_samples)
            x = range_fft(split_tx(cube, cfg.chirps_per_loop), nb)[..., :keep].astype(np.complex64)   # [n, L, T, R, keep]
            xs = x.reshape(n, L, C, keep)
            parts.append(xs.mean(1))
            good = ~zero
            if good.any():
                e = (xs[good][:, 1:] - xs[good][:, :-1]).astype(np.complex128)                       # [g, L-1, C, keep]
                rn += np.einsum("glcb,gldb->bcd", e, e.conj())
                count += e.shape[0] * e.shape[1]
    M, bad = np.concatenate(parts), np.concatenate(bads)
    Mg = M[~bad]
    move = (np.abs(Mg - Mg.mean(0)) ** 2).mean((0, 1))
    k = lo + int(np.argmax(move[lo:hi + 1]))
    Rn = rn[k] / max(count, 1) / 2
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(cache, M=M, bad=bad, k=k, Rn=Rn)
    return rec, M, bad, k, Rn, L


# ------------------------------------------------------------------ small helpers
def dilate(mask: np.ndarray, n: int) -> np.ndarray:
    return ndimage.binary_dilation(mask, structure=np.ones(2 * n + 1, bool)) if mask.any() else mask.copy()


def lin_detrend(x: np.ndarray) -> np.ndarray:
    return sps.detrend(x.real) + 1j * sps.detrend(x.imag) if np.iscomplexobj(x) else sps.detrend(x)


def starts_in(valid: np.ndarray, n: int, step: int) -> list[int]:
    return [a for a in range(0, len(valid) - n + 1, step) if valid[a:a + n].all()]


def psd(x: np.ndarray, starts: list[int], fs: float, n: int):
    """Averaged periodogram (Hann, linear detrend); one-sided for a real series, two-sided for a complex one. [unit^2 / Hz]"""
    w = np.hanning(n)
    s2 = float((w ** 2).sum())
    acc = 0.0
    for a in starts:
        seg = lin_detrend(x[a:a + n]) * w
        X = np.fft.fft(seg) if np.iscomplexobj(x) else np.fft.rfft(seg)
        acc = acc + np.abs(X) ** 2
    P = acc / len(starts) / (fs * s2)
    if np.iscomplexobj(x):
        return np.fft.fftfreq(n, 1 / fs), P
    P = P * 2
    P[0] /= 2
    if n % 2 == 0:
        P[-1] /= 2
    return np.fft.rfftfreq(n, 1 / fs), P


def band_power(f: np.ndarray, P: np.ndarray, lo: float, hi: float, last: bool = False) -> float:
    sel = (f >= lo) & ((f <= hi) if last else (f < hi))
    return float(P[sel].sum() * (f[1] - f[0]))


def db(x: float) -> float | None:
    return None if x is None or not np.isfinite(x) or x <= 0 else float(10 * np.log10(x))


def snr_pv(Mk_good: np.ndarray, Rn: np.ndarray, L: int, cols: slice) -> float:
    """SNR (power ratio) of the combined moving signal as tx_grid_analysis defines it, for the channels `cols`."""
    Mc = Mk_good[:, cols] - Mk_good[:, cols].mean(0)
    w_, v_ = np.linalg.eigh((Mc.conj().T @ Mc) / len(Mc))
    v = v_[:, -1]
    return float(L * w_[-1] / np.real(v.conj() @ Rn[cols, cols] @ v))


def refine(y: np.ndarray, i: int) -> float:
    if 0 < i < len(y) - 1:
        den = y[i - 1] - 2 * y[i] + y[i + 1]
        if den:
            return i + 0.5 * (y[i - 1] - y[i + 1]) / den
    return float(i)


# ------------------------------------------------------------------ A1
def sampling(cfg_path: Path) -> dict:
    from radarpipe.config import RadarConfig
    cfg = RadarConfig.from_file(cfg_path)
    cp, cpl, L, fs = cfg.chirp_period_s, cfg.chirps_per_loop, cfg.num_loops, cfg.frame_rate_hz
    delta = cpl * cp                                          # same TX, next loop
    resp = lambda f: 20 * np.log10(abs(np.sin(np.pi * f * L * delta) / (L * np.sin(np.pi * f * delta))))
    slots = [cfg.tx_per_chirp.index(tx) for tx in cfg.tx_order]
    first = {tx: [(loop * cpl + s) * cp * 1e6 for loop in range(L)] for tx, s in zip(cfg.tx_order, slots)}
    return {"cfg": cfg_path.name, "fps": fs, "frame_period_ms": cfg.frame_period_ms, "samples_per_s_per_tx": fs,
            "tx_order": list(cfg.tx_order), "loops": L, "chirps_per_frame": cfg.chirps_per_frame,
            "chirp_period_us": cp * 1e6, "same_tx_spacing_us": delta * 1e6, "frame_active_ms": cfg.chirps_per_frame * cp * 1e3,
            "chirp_start_us": {str(tx): v for tx, v in first.items()},
            "tx_mean_time_us": {str(tx): float(np.mean(v)) for tx, v in first.items()},
            "loop_mean_response_db": {"62.5": float(resp(62.5)), "100": float(resp(100.0))}}


# ------------------------------------------------------------------ beats
def cut_samples(series: np.ndarray, centres: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """Cubic-spline values of `series` at centres[:, None] + offsets[None, :] (sample units)."""
    coords = (centres[:, None] + offsets[None, :]).ravel()
    return ndimage.map_coordinates(series, [coords], order=3, mode="nearest").reshape(len(centres), len(offsets))


def beat_marks(d: np.ndarray, fs: float, bpm: float, valid: np.ndarray) -> np.ndarray:
    hb = bandpass(d, fs, HB)
    peaks, _ = sps.find_peaks(hb, distance=max(1, int(0.7 * fs / (bpm / 60))))
    pre, post = int(PRE * fs), int(POST * fs)
    ok = [p for p in peaks if p - pre - 3 >= 0 and p + post + 3 < len(d) and valid[p - pre - 3:p + post + 4].all()]
    return np.array(ok, float)


def align3(d: np.ndarray, marks: np.ndarray, fs: float):
    """Refine the marks (peaks of the 0.8-3 Hz band) beat by beat: cross-correlation on 5-25 Hz with the mean of all the OTHER
    beats, search +-40 ms, parabolic sub-sample, 3 rounds, total shift kept within +-40 ms of the coarse mark.
    Returns (marks, rms of the lags that are still found [before, after round 1, 2, 3] in ms)."""
    x = bandpass(d, fs, A3_BAND)
    off = np.arange(A3_CUT[0] - A3_MAXLAG - 4, A3_CUT[1] + A3_MAXLAG + 5)
    crop = np.arange(A3_CUT[0], A3_CUT[1])
    idx = crop - off[0]
    taper = np.hanning(len(crop))
    coarse = marks.copy()

    def measure(cur: np.ndarray) -> np.ndarray:
        segs = cut_samples(x, cur, off)
        S = segs[:, idx] * taper
        tot = S.sum(0)
        lag = np.zeros(len(cur))
        for i in range(len(cur)):
            tmpl = (tot - S[i]) / (len(cur) - 1)
            c = np.array([np.dot(segs[i, idx + t], tmpl) for t in range(-A3_MAXLAG, A3_MAXLAG + 1)])
            j = int(np.argmax(c))
            lag[i] = (j if j in (0, len(c) - 1) else refine(c, j)) - A3_MAXLAG
        return lag

    cur = coarse.copy()
    lag = measure(cur)
    jitter = [float(np.sqrt(np.mean(lag ** 2)) / fs * 1e3)]
    for _ in range(A3_ROUNDS):
        cur = np.clip(cur + lag, coarse - A3_MAXLAG, coarse + A3_MAXLAG)
        lag = measure(cur)
        jitter.append(float(np.sqrt(np.mean(lag ** 2)) / fs * 1e3))
    return cur, jitter


def beat_matrix(series: np.ndarray, fs_series: float, marks_sec: np.ndarray) -> np.ndarray:
    """Beats on the 200 Hz grid -0.3 .. +0.6 s round each mark, linear trend removed. [K, 180]"""
    off = np.arange(CUT[0], CUT[1]) / 200.0
    coords = (marks_sec[:, None] + off[None, :]) * fs_series
    seg = ndimage.map_coordinates(series, [coords.ravel()], order=3, mode="nearest").reshape(len(marks_sec), len(off))
    return sps.detrend(seg, axis=1)


def beats_for_a3(dh: np.ndarray, marks: np.ndarray) -> np.ndarray:
    """Beats of the 0.8 Hz high-passed series on the 200 Hz grid, -0.15 .. +0.45 s round each mark (no detrend). [K, 120]"""
    return cut_samples(dh, marks, np.arange(A3_CUT[0], A3_CUT[1]))


def band_snr_repeatable(beats_k: np.ndarray, fs: float = 200.0):
    """Repeatable SNR per band: the repeatable power is the cross-spectrum between the mean of the even and the mean of the odd
    beats (noise of the two halves is independent, so the alignment cannot follow it), the noise is the variance of X_k(f)
    between all beats; both summed over the bins of the band before dividing. Returns (list of dB or None, bins per band)."""
    K, n = beats_k.shape
    w = np.hanning(n)
    X = np.fft.rfft(beats_k * w, axis=1)
    f = np.fft.rfftfreq(n, 1 / fs)
    sig2 = (np.abs(X - X.mean(0)) ** 2).sum(0) / (K - 1)
    cross = np.real(X[0::2].mean(0) * np.conj(X[1::2].mean(0)))
    out, bins = [], []
    for i, (lo, hi) in enumerate(BANDS):
        sel = (f >= lo) & ((f <= hi) if i == len(BANDS) - 1 else (f < hi))
        num, den = cross[sel].sum(), sig2[sel].sum()
        out.append(db(num / den) if den > 0 and num > 0 else None)
        bins.append(int(sel.sum()))
    return out, bins


def top_band(snr_db: list, limit: float):
    hit = [BANDS[i][1] for i, v in enumerate(snr_db) if v is not None and v >= limit]
    return max(hit) if hit else None


def features(T: np.ndarray, dt: float = 0.005, near: dict | None = None) -> dict:
    """Times (s round the mark) of the peak, the steepest rise, the maximum and the minimum of the 2nd derivative of a mean beat.
    Without `near`: inside FEATURE_WINDOWS. With `near` (the times found on the 200 Hz beat): within +-NEAR_S of them."""
    u = np.arange(CUT[0], CUT[1]) * dt
    v = np.gradient(T, dt)
    a = np.gradient(v, dt)
    out = {}
    for name, y in (("peak", T), ("upslope", v), ("acc_max", a), ("acc_min", -a)):
        lo, hi = FEATURE_WINDOWS[name] if near is None else (near[name] - NEAR_S, near[name] + NEAR_S)
        sel = np.flatnonzero((u >= lo) & (u <= hi))
        yy = y[sel]
        i = int(np.argmax(yy))
        out[name] = float((sel[0] + refine(yy, i)) * dt + u[0])
    return out


def compare(ref: np.ndarray, other: np.ndarray, dt: float = 0.005) -> dict:
    a_ref, a_oth = np.gradient(np.gradient(ref, dt), dt), np.gradient(np.gradient(other, dt), dt)
    fr = features(ref, dt)
    fo = features(other, dt, near=fr)
    return {"rms_disp_um": float(np.sqrt(np.mean((other - ref) ** 2))), "rms_acc_um_s2": float(np.sqrt(np.mean((a_oth - a_ref) ** 2))),
            "ref_rms_disp_um": float(np.sqrt(np.mean(ref ** 2))), "ref_rms_acc_um_s2": float(np.sqrt(np.mean(a_ref ** 2))),
            "dt_ms": {k: (fo[k] - fr[k]) * 1e3 for k in fr}}


# ------------------------------------------------------------------ one variant
def variant(Mk: np.ndarray, bad: np.ndarray, cfg, lam: float, bpm: float, pv: float, cols: slice,
            grid_r: float | None = None) -> dict:
    fs = cfg.frame_rate_hz
    z, centre, _, d_mm, w = slowtime.site_signal(Mk[:, cols], lam)
    d = d_mm * 1e3                                                           # um
    jump = np.zeros(len(d), bool)
    big = np.flatnonzero(np.abs(np.diff(d)) > JUMP_UM)
    jump[big] = jump[big + 1] = True
    lost = dilate(bad, int(LOST_PAD_S * fs))
    jumped = dilate(jump, int(JUMP_PAD_S * fs))
    valid = ~(lost | jumped)
    out = {"jumps": int(len(big)),
           "jump_list": [{"frame": int(i), "t_s": float(SKIP_S + (i + 1) / fs), "step_um": float(d[i + 1] - d[i])} for i in big],  # t_s: file time of the frame after the step
           "dropped_s": {"lost": float(lost.sum() / fs), "jump_only": float((jumped & ~lost).sum() / fs),
                         "total": float((~valid).sum() / fs), "clean": float(valid.sum() / fs), "recording": float(len(d) / fs)}}
    n = int(WIN_S * fs)
    starts = starts_in(valid, n, n // 2)
    out["windows"] = len(starts)
    sigma = 1e6 * lam / (4 * np.pi) / np.sqrt(2 * pv)                         # sd_frame of tx_grid_analysis, um
    out["snr_combined_db"] = db(pv)
    out["sigma_um"] = float(sigma)
    if len(starts) < 2:
        return out
    # ---- A2 / A6
    f, P = psd(d, starts, fs, n)
    bp = [band_power(f, P, lo, hi, i == len(BANDS) - 1) for i, (lo, hi) in enumerate(BANDS)]
    noise = [float(sigma ** 2 * (hi - lo) / (fs / 2)) for lo, hi in BANDS]
    out["bands_hz"] = [list(b) for b in BANDS]
    out["band_power_um2"], out["noise_um2"] = bp, noise
    out["band_over_noise_db"] = [db(p / q) for p, q in zip(bp, noise)]
    # ---- A4 power thrown away above 62.5 Hz
    v = np.gradient(d) * fs
    acc = np.gradient(v) * fs
    zc = z - z.mean()
    ratio = {}
    for name, x in (("disp", d), ("vel", v), ("acc", acc), ("iq", zc)):
        ff, PP = psd(x, starts, fs, n)
        a = np.abs(ff)
        top = PP[(a > FS_NYQ) & (a <= fs / 2)].sum()
        tot = PP[(a >= 0.1) & (a <= fs / 2)].sum()
        ratio[name] = float(top / tot)
    out["power_above_62_5_share"] = ratio
    ratio75 = {}
    for name, x in (("disp", d), ("vel", v), ("acc", acc), ("iq", zc)):
        ff, PP = psd(x, starts, fs, n)
        a = np.abs(ff)
        ratio75[name] = float(PP[(a > FS_NYQ_150) & (a <= fs / 2)].sum() / PP[(a >= 0.1) & (a <= fs / 2)].sum())
    out["power_above_75_share"] = ratio75
    # ---- beats
    marks = beat_marks(d, fs, bpm, valid)
    out["beats_found"] = int(len(marks))
    if len(marks) < MIN_BEATS:
        return out
    marks, jitter = align3(d, marks, fs)
    msec = marks / fs
    B3 = beats_for_a3(sps.sosfiltfilt(sps.butter(4, 0.8 / (fs / 2), "high", output="sos"), d), marks)
    snr_rep, bins = band_snr_repeatable(B3)
    sj = jitter[-1] * 1e-3
    out["A3"] = {"K": int(len(marks)), "jitter_rms_ms": jitter, "snr_repeatable_db": snr_rep, "bins_per_band": bins,
                 "jitter_attenuation_db": [db(float(np.exp(-(2 * np.pi * (lo + hi) / 2 * sj) ** 2))) for lo, hi in BANDS],
                 "top_band_ge_0db_hz": top_band(snr_rep, 0.0), "top_band_ge_10db_hz": top_band(snr_rep, 10.0),
                 "mean_beat_rms_um": float(np.sqrt(np.mean(B3.mean(0) ** 2)))}
    if grid_r is not None and grid_r < 1:
        out["A3"]["cross_check"] = {"r_median_tx_grid": float(grid_r), "r_over_1_minus_r_db": db(grid_r / (1 - grid_r)),
                                    "snr_repeatable_0.8_3_db": snr_rep[0]}
    T200 = beat_matrix(d, fs, msec).mean(0)
    # ---- A4 200 -> 125 Hz
    d125 = to_125hz(d, fs)
    z125 = to_125hz(z, fs)
    d125c = sps.detrend(slowtime.displacement_mm(z125, lam, centre)) * 1e3
    out["A4"] = {"disp_path": compare(T200, beat_matrix(d125, FS_MODEL, msec).mean(0)),
                 "iq_path": compare(T200, beat_matrix(d125c, FS_MODEL, msec).mean(0))}
    # ---- A4 at 150 Hz: resample_poly(x, 3, 4); padtype mean as in to_125hz (the static reflection is large)
    d150 = sps.resample_poly(d, 3, 4, padtype="mean")
    z150 = sps.resample_poly(z, 3, 4, padtype="mean")
    d150c = sps.detrend(slowtime.displacement_mm(z150, lam, centre)) * 1e3
    out["A4_150"] = {"disp_path": compare(T200, beat_matrix(d150, FS_150, msec).mean(0)),
                     "iq_path": compare(T200, beat_matrix(d150c, FS_150, msec).mean(0))}
    # ---- A5 low-pass sweep
    out["A5"] = {}
    for fc in CUTOFFS:
        sos = sps.butter(4, fc / (fs / 2), "low", output="sos")
        out["A5"][str(fc)] = compare(T200, beat_matrix(sps.sosfiltfilt(sos, d), fs, msec).mean(0))
    # ---- beat consistency of the longest clean stretch (project function)
    edges = np.flatnonzero(np.diff(np.r_[0, valid.astype(int), 0]))
    runs = list(zip(edges[::2], edges[1::2]))
    a, b = max(runs, key=lambda r: r[1] - r[0])
    if (b - a) >= 20 * fs:
        out["beats_longest_clean"] = {"seconds": float((b - a) / fs), **beats(d[a:b], fs, bpm)}
    return out


# ------------------------------------------------------------------ one recording
def group_of(folder: Path, cfg) -> str:
    m = re.search(r"HPF_test_([ABC])", folder.name)
    return f"HPF-{m.group(1)}" if m else f"{len(cfg.tx_order)}TX×{cfg.num_loops}"


def analyse(folder: Path, cache_dir: Path, grid_r: dict) -> dict:
    rec, M, bad, k, Rn, L = load(folder, cache_dir)
    cfg = rec.config
    fs, lam = cfg.frame_rate_hz, cfg.wavelength_m
    T, R = len(cfg.tx_order), cfg.num_rx
    keep = M.shape[2]
    Mk_all = bridge(M[:, :, k].astype(np.complex128), bad)
    b0, b1 = heart_rate.body_bins(k, keep)
    body = bridge(M[:, :, b0:b1].astype(np.complex128), bad)
    try:
        bpm = heart_rate.estimate(body, fs, lam, band=heart_rate.RESTING_BAND_HZ).bpm
    except Exception:
        bpm = 70.0
    good = ~bad
    out = {"folder": folder.name, "group": group_of(folder, cfg), "tx": T, "loops": L, "fps": fs, "frames": int(len(M)),
           "chest_bin": int(k), "bpm": float(bpm), "lost_frame_share": float(bad.mean()), "variants": {}}
    for name, cols in (("all", slice(0, T * R)), ("tx1", slice(0, R))):
        if name == "tx1" and T == 1:
            continue
        pv = snr_pv(M[good, :, k].astype(np.complex128), Rn, L, cols)
        out["variants"][name] = variant(Mk_all, bad, cfg, lam, bpm, pv, cols, grid_r.get(folder.name) if name == "all" else None)
    return out


def folders_of(root: Path, only: str) -> list[Path]:
    out = []
    for f in sorted(root.glob("**/*2026[0-9][0-9][0-9][0-9]_[0-9][0-9][0-9][0-9][0-9][0-9]*")):
        if "looptest" in f.name or not (f / "meta.json").exists() or only not in f.name:
            continue
        if wanted(f) or "HPF_test_" in f.name:
            out.append(f)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", nargs="?", default=str(ROOT / "recordings" / "datarec"))
    ap.add_argument("--out", default=str(ROOT / "results" / "frame_rate"))
    ap.add_argument("--stage", choices=("load", "all"), default="all")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "per_recording").mkdir(parents=True, exist_ok=True)
    folders = folders_of(Path(a.root), a.only)
    grid_r = {r["folder"]: r["beats"]["r_median"] for r in json.loads((ROOT / "results" / "tx_grid" / "all.json").read_text(encoding="utf-8"))}
    folders.sort(key=lambda f: (f / ADC_FILE).stat().st_size)
    results = []
    for folder in folders:
        if a.stage == "load":
            print("loading", folder.name, flush=True)
            load(folder, out / "cache")
            continue
        cache = out / "per_recording" / f"{folder.name}.json"
        if cache.exists():
            results.append(json.loads(cache.read_text(encoding="utf-8")))
            continue
        print("analysing", folder.name, flush=True)
        r = analyse(folder, out / "cache", grid_r)
        cache.write_text(json.dumps(r, indent=1), encoding="utf-8")
        results.append(r)
    if a.stage == "all":
        results.sort(key=lambda r: r["folder"])
        cfgs = {"base_line": ROOT / "configs" / "base_line.cfg", "1TX_4loops": ROOT / "configs" / "tx_test" / "TX_test_1TX_4loops.cfg"}
        (out / "all.json").write_text(json.dumps({"A1": {k: sampling(v) for k, v in cfgs.items()}, "recordings": results,
                                                  "params": {"bands_hz": BANDS, "jump_um": JUMP_UM, "jump_pad_s": JUMP_PAD_S,
                                                             "lost_pad_s": LOST_PAD_S, "window_s": WIN_S, "cutoffs_hz": CUTOFFS}}, indent=1),
                                      encoding="utf-8")
        print(len(results), "recordings ->", out / "all.json")


if __name__ == "__main__":
    main()
