"""The multi-signal Viterbi heart-rate estimator of dsp.heart_rate (body_signals -> score_map -> track) with every
knob as an argument instead of a module constant. Defaults = the project's values (EST0)."""
from __future__ import annotations

import numpy as np
from scipy import signal
from scipy.signal import detrend

from radarpipe.dsp import slowtime
from radarpipe.dsp.filters import bandpass

EST0 = {"band": (0.8, 2.0), "stft_s": 8.0, "hop_s": 1.0, "harm": 0.5, "jump": 15.0, "spread_m": 0.047, "bin": "motion",
        "work_fs": 25.0, "deriv": True, "phase": "circle", "norm": "max", "floor": 1e-3, "harm3": 0.0, "fusion": "sum",
        "resp_notch": False}


def _resp_rate(D: np.ndarray, fs: float) -> float:
    """breathing rate (Hz) of the window: peak of the summed 0.1-0.5 Hz spectra of the signals."""
    r = bandpass(D, fs, (0.1, 0.5))
    nfft = 1 << int(np.ceil(np.log2(8 * r.shape[1])))
    f = np.fft.rfftfreq(nfft, 1 / fs)
    p = (np.abs(np.fft.rfft(r * np.hanning(r.shape[1]), nfft, axis=1)) ** 2).sum(0)
    band = (f >= 0.1) & (f <= 0.5)
    return float(f[band][np.argmax(p[band])])


def chest_bin(x: np.ndarray, r: np.ndarray, how: str, gate=(0.30, 0.70)) -> int:
    g = np.flatnonzero((r >= gate[0]) & (r <= gate[1]))
    if how == "static":
        return int(g[np.argmax(np.abs(x.mean(0)[:, g]).mean(0))])
    return int(g[np.argmax(slowtime.moving_power(x)[g])])


def signals(x: np.ndarray, lam: float, phase: str, block: int = 1000, fs: float = 200.0) -> np.ndarray:
    """[frame, ch, bin] -> displacement (mm) per channel and bin, [signal, frame]; `block`: frames per circle fit
    for phase 'circle_block'."""
    out = []
    lp = signal.butter(2, 0.7, fs=fs, output="sos")
    for k in range(x.shape[2]):
        for c in range(x.shape[1]):
            z = x[:, c, k].astype(np.complex128)
            if phase == "dacm":
                zc = z - slowtime.circle_fit(z)[0]
                d = (zc.real[:-1] * np.diff(zc.imag) - zc.imag[:-1] * np.diff(zc.real)) / (np.abs(zc[:-1]) ** 2 + 1e-30)
                ph = np.r_[0.0, np.cumsum(d)]
            elif phase == "raw":
                ph = np.unwrap(np.angle(z))
            elif phase == "s2mag":                                         # round 20 (survey: Iwata et al. 2024): |s''(t)| of
                out.append(detrend(np.abs(np.gradient(np.gradient(z)))))  # the raw complex signal, no unwrapping
                continue
            elif phase == "s2norm":                                        # round 22: breathing modulates |s''| (a product,
                a = np.abs(np.gradient(np.gradient(z)))                    # harmonics of the breathing rate in the heart band):
                env = signal.sosfiltfilt(lp, a)                            # divided by its own slow envelope
                out.append(detrend(a / np.maximum(env, 1e-3 * a.mean() + 1e-30) - 1))
                continue
            elif phase == "circle_block":                                  # round 9: centre refitted every `block` frames
                w = np.concatenate([z[i:i + block] - slowtime.circle_fit(z[i:i + block])[0] for i in range(0, len(z), block)])
                ph = np.unwrap(np.angle(w))
            else:
                ph = np.unwrap(np.angle(z - slowtime.circle_fit(z)[0]))
            out.append(detrend(ph * lam / (4 * np.pi) * 1e3))
    return np.array(out)


def estimate(x: np.ndarray, r: np.ndarray, lam: float, fs: float, **kw) -> tuple[float, float]:
    """(bpm, confidence) of one window x [frame, ch, bins in the gate]."""
    p = EST0 | kw
    b = chest_bin(x, r, p["bin"])
    dr = r[1] - r[0]
    spread = max(0, int(round(p["spread_m"] / dr)))
    lo, hi = max(0, b - spread), min(x.shape[2], b + spread + 1)
    xs = x[:, :, lo:hi]
    if p.get("beams") is not None:                                         # round 12: steered beams instead of / with
        bs = xs                                                            # the raw channels ([ch, beam] weights)
        if p.get("beam_bins") is not None:                                 # round 17: beams on the chest bin +- k only
            k, mid = int(p["beam_bins"]), b - lo
            bs = xs[:, :, max(0, mid - k):mid + k + 1]
        bx = np.einsum("fcb,cd->fdb", bs, p["beams"])
        if p.get("with_channels") and bx.shape[2] != xs.shape[2]:          # different bin counts: stack as signals
            D = np.concatenate([signals(xs, lam, p["phase"], int(5 * fs)), signals(bx, lam, p["phase"], int(5 * fs))])
        else:
            xs = np.concatenate([xs, bx], axis=1) if p.get("with_channels") else bx
            D = signals(xs, lam, p["phase"], int(5 * fs))
    else:
        D = signals(xs, lam, p["phase"], int(5 * fs))
    if p.get("resp_null"):                                                 # round 19: the spatial pattern(s) of breathing
        L = bandpass(D, fs, (0.1, 0.5))                                    # (0.1-0.5 Hz) projected out of every signal,
        U = np.linalg.svd(L - L.mean(1, keepdims=True), full_matrices=False)[0][:, :int(p["resp_null"])]
        D = D - U @ (U.T @ D)                                              # its harmonics with it
    band = p["band"]
    grid = np.arange(band[0], band[1] + 1e-9, 1 / 120)
    step = max(1, int(round(fs / p["work_fs"])))
    S2 = signals(xs, lam, "s2norm" if p.get("s2_norm") else "s2mag", fs=fs) if p.get("add_s2mag") else None   # round 21:
    # |s''| of the channels as more signals (round 22 s2_norm: divided by its own < 0.7 Hz envelope)
    if step > 1:
        D = signal.decimate(D, step, axis=1, zero_phase=True)
        S2 = signal.decimate(S2, step, axis=1, zero_phase=True) if S2 is not None else None
    f2 = fs / step
    y = np.gradient(D, axis=1) if p["deriv"] else D
    if S2 is not None:                                                     # (not differentiated: |s''| already is)
        y = np.concatenate([y, S2 * (np.std(y) / (np.std(S2) + 1e-30))])
    if p.get("deriv2"):                                                    # round 20: acceleration (NLHS uses it)
        y = np.gradient(y, axis=1)
    y = bandpass(y, f2, (band[0], p.get("high_hz") or min(2 * band[1], 0.45 * f2)))
    n, hop = int(p["stft_s"] * f2), max(1, int(p["hop_s"] * f2))
    starts = np.arange(0, y.shape[1] - n + 1, hop)
    if not len(starts):
        return np.nan, np.nan
    nfft = max(4096, 1 << int(np.ceil(np.log2(4 * n))))
    frames = np.stack([y[:, s:s + n] for s in starts], axis=1) * np.hanning(n)
    if p.get("nlhs"):                                                      # round 20 (survey: Shimomura et al. 2025): the
        X = np.fft.rfft(frames, nfft, axis=-1)                             # autocorrelation of the higher harmonics,
        nb = X.shape[-1] - 1                                               # c(f) = sum_n |sum_f' X(nf + f + f') X*(nf + f')|,
        fp = np.arange(0.0, 0.5, 0.05)                                     # n = 1..nlhs, f' over 0.5 Hz in 0.05 Hz steps
        spec_n = np.zeros(X.shape[:2] + (len(grid),))
        for k in range(1, int(p["nlhs"]) + 1):
            a = np.rint(((k + 1) * grid[:, None] + fp[None, :]) * nfft / f2).astype(int)
            b = np.rint((k * grid[:, None] + fp[None, :]) * nfft / f2).astype(int)
            ok = (a <= nb).all(1)
            v = np.abs((X[..., np.minimum(a, nb)] * np.conj(X[..., np.minimum(b, nb)])).sum(-1))
            spec_n += v * ok
        score = spec_n
    spec = np.abs(np.fft.rfft(frames, nfft, axis=-1))
    if p.get("tilt"):                                                      # round 18: x (f / 1 Hz)^tilt against the
        spec = spec * (np.fft.rfftfreq(nfft, 1 / f2) ** p["tilt"])         # falling spectrum that pulls the peak low
    if p["resp_notch"] or (S2 is not None and p.get("s2_notch")):          # breathing harmonics 2..8 x f_r zeroed (+-0.05 Hz)
        fr = _resp_rate(D, f2)                                             # (round 22 s2_notch: on the |s''| rows only)
        f = np.fft.rfftfreq(nfft, 1 / f2)
        mask = np.ones(len(f), bool)
        for k in range(2, 9):
            mask &= np.abs(f - k * fr) > 0.05
        if p["resp_notch"]:
            spec = spec * mask
        else:
            spec[-len(S2):] = spec[-len(S2):] * mask
    at = lambda hz: spec[..., np.minimum(np.rint(hz * nfft / f2).astype(int), spec.shape[-1] - 1)]
    if not p.get("nlhs"):
        score = at(grid) + p["harm"] * at(2 * grid) * (2 * grid < f2 / 2) + p["harm3"] * at(3 * grid) * (3 * grid < f2 / 2)
    if p["norm"] == "max":
        score = score / (score.max(axis=-1, keepdims=True) + 1e-12)
    else:                                                                  # 'sum': signals weighted by their peakedness
        score = score / (score.sum(axis=-1, keepdims=True) + 1e-12)
    if S2 is not None and p.get("s2_w") is not None:                       # round 22: weight of the |s''| rows in the fusion
        score[-len(S2):] = score[-len(S2):] * p["s2_w"]
    if p.get("topk"):                                                      # per frame, only the most peaked signals
        peak = score.max(-1) / (score.mean(-1) + 1e-12)                    # [signal, time]
        keep = peak >= np.quantile(peak, 1 - p["topk"], axis=0, keepdims=True)
        score = score * keep[..., None]
    if p.get("motion_gate"):                                               # frames with large broadband motion: no evidence
        energy = (frames ** 2).sum(-1).sum(0)                              # [time]
        bad = energy > p["motion_gate"] * np.median(energy)
        score[:, bad] = 1.0
    if p["fusion"] == "log":                                               # product over the signals (geometric mean)
        total = np.exp(np.log(score + 1e-3).mean(axis=0))
    else:
        total = score.sum(axis=0)
    total = total / (total.max(axis=-1, keepdims=True) + 1e-12)
    logs = np.log(total + p["floor"])
    cost = p["jump"] * np.abs(grid[:, None] - grid[None, :])
    best, back = logs[0].copy(), []
    for row in logs[1:]:
        tot = best[None, :] - cost
        back.append(tot.argmax(axis=1))
        best = tot.max(axis=1) + row
    path = [int(best.argmax())]
    for st in reversed(back):
        path.append(int(st[path[-1]]))
    path = np.array(path[::-1])
    on = total[np.arange(len(path)), path]
    if p.get("refine"):                                                    # round 18: the path re-placed on the peak of the
        fund = at(grid)                                                    # fundamental alone (no 2nd-harmonic term)
        fund = (fund / (fund.max(axis=-1, keepdims=True) + 1e-12)).sum(0)  # within +-refine /min of the tracked rate
        k = int(round(p["refine"] / 60 * 120))
        path = np.array([max(0, j - k) + int(np.argmax(fund[t, max(0, j - k):j + k + 1])) for t, j in enumerate(path)])
    if p.get("report_s"):                                                  # round 11: the last report_s seconds only
        centres = (starts + n / 2) / f2
        recent = centres >= y.shape[1] / f2 - p["report_s"]
        return float(60 * np.median(grid[path][recent])), float(on[recent].mean() / (total.mean() + 1e-12))
    return float(60 * np.median(grid[path])), float(on.mean() / (total.mean() + 1e-12))
