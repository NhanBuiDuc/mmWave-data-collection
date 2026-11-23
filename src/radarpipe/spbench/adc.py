"""Range stage from the raw ADC (complex 16-bit, [frame, chirp, rx, sample]), every variant in one pass.

D0 (the project's chain): loops of every TX averaged, no window, no zero padding, all samples, FFT / N.
Variants change one thing:
    dc_chirp        the mean of each chirp's samples removed before the FFT (ADC DC / leakage)
    trim8           the first 8 samples dropped (synthesiser settling), zero-padded back to N
    hamming | blackmanharris | tukey25 | hann      range window (normalised to unit mean)
    pad2 | pad4     zero padding x2 / x4 (finer range grid)
    loop0           first loop only (no loop averaging)
    loops_coh       the 4 loops kept as 4 extra 'channels' (48 signals instead of 12)
Only the bins between GATE_M are kept (with their ranges), complex64.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.signal import get_window

from radarpipe.dsp.spectral import split_tx
from radarpipe.io.recording import Recording
from radarpipe.recorder.store import load_session

GATE_M = (0.20, 0.80)
VARIANTS = {"D0": {}, "dc_chirp": {"dc": True}, "trim8": {"trim": 8}, "hann": {"window": "hann"},
            "hamming": {"window": "hamming"}, "blackmanharris": {"window": "blackmanharris"},
            "tukey25": {"window": ("tukey", 0.25)}, "pad2": {"pad": 2}, "pad4": {"pad": 4}, "loop0": {"loops": "first"},
            "loops_coh": {"loops": "separate"},
            # round 6: half the sweep (first 128 samples: half the bandwidth, 2x coarser range), TX1 + TX3 only
            "half_bw": {"samples": 128}, "tx13": {"tx": (0, 1)},
            # round 9: I/Q imbalance corrected per channel (Gram-Schmidt of Q against I, Q rescaled to the I power)
            "iq_gs": {"iq": True}}


def recording(folder: Path) -> Recording:
    try:
        return load_session(folder).recording
    except Exception:
        return Recording.load(Path(folder))


def range_variants(folder: Path, names=tuple(VARIANTS), chunk: int = 1500, frames: int | None = None) -> dict[str, dict]:
    """name -> {rF [T, channels, bins] complex64, r (m), lam, pad}; `frames`: only the first ones (a quick check)."""
    rec = recording(folder)
    cfg = rec.config
    total = rec.num_frames if frames is None else min(frames, rec.num_frames)
    N = cfg.num_samples
    plan = {}
    for n in names:
        v = VARIANTS[n]
        pad = int(v.get("pad", 1))
        ns = int(v.get("samples", N))                                   # samples of the sweep used
        L = ns * pad
        r = np.arange(L) * cfg.range_resolution_m * N / ns / pad
        keep = np.flatnonzero((r >= GATE_M[0]) & (r <= GATE_M[1]))
        w = v.get("window")
        n_win = ns - v.get("trim", 0)
        win = np.ones(n_win) if w is None else get_window(w, n_win, fftbins=False)
        plan[n] = {"v": v, "L": L, "keep": keep, "r": r[keep], "win": (win / win.mean()).astype(np.float32), "out": [],
                   "pad": pad}
    for s in range(0, total, chunk):
        adc = rec.cube(slice(s, min(total, s + chunk))).astype(np.complex64)            # [f, chirp, rx, sample]
        loops = split_tx(adc, cfg.chirps_per_loop)                                      # [f, loop, tx, rx, sample]
        for n, p in plan.items():
            v = p["v"]
            x = loops
            if v.get("samples"):
                x = x[..., :v["samples"]]
            if v.get("tx"):
                x = x[:, :, list(v["tx"])]
            if v.get("iq"):                                             # per (tx, rx): stats over the chunk's chirps x samples
                I, Q = x.real - x.real.mean((0, 1, 4), keepdims=True), x.imag - x.imag.mean((0, 1, 4), keepdims=True)
                k = (I * Q).sum((0, 1, 4), keepdims=True) / ((I * I).sum((0, 1, 4), keepdims=True) + 1e-12)
                Qo = Q - k * I
                g = np.sqrt((I * I).sum((0, 1, 4), keepdims=True) / ((Qo * Qo).sum((0, 1, 4), keepdims=True) + 1e-12))
                x = (I + 1j * g * Qo).astype(np.complex64)
            if v.get("dc"):
                x = x - x.mean(-1, keepdims=True)
            if v.get("trim"):
                x = x[..., v["trim"]:]
            x = x * p["win"]
            if v.get("loops") == "first":
                x = x[:, 0]
            elif v.get("loops") != "separate":
                x = x.mean(axis=1)
            X = np.fft.fft(x, n=p["L"], axis=-1)[..., p["keep"]] / x.shape[-1]
            p["out"].append(X.reshape(len(X), -1, len(p["keep"])).astype(np.complex64))
    return {n: {"rF": np.concatenate(p["out"]), "r": p["r"], "lam": float(cfg.wavelength_m), "pad": p["pad"]}
            for n, p in plan.items()}
