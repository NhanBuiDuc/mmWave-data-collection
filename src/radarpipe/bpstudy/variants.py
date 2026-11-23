"""Representation variants of the Parralejo / best40 experiment list, ported to the 200-Hz windows (30 s, step 10 s).
Every helper gets the window x [W, 12 antennas, 16 bins] complex128 (frames that never came already filled with the
static phasor) and returns an array; `build(cube)` runs them over all windows of a session.

Map variants ([antennas or beams, bins, cells], log10 power; best40 3.3 and REPORT sections 2-3):
    logf    48 log-spaced cells over 0.05-100 Hz                       (best40 'logf', helped)
    hrn     48 cells of f / f0 over 0-16 harmonics, f0 = heart rate of the window from the chest displacement
                                                                        (best40 'hrn', small help at 10 Hz)
    beam    the 12 antennas replaced by 12 beams (FFT over the antenna axis), abs cells   (hurt at 10 Hz)
    relmod  abs cells minus log10 |static|^2 of the antenna and bin      (hurt at 10 Hz)
    align   abs cells on 16 bins aligned at the chest bin (b0 - 4 .. b0 + 11)          (hurt at 10 Hz)
Window features (ridge / TNN inputs; REPORT 2a items 1, 13, 14):
    rdm4    log10 of the motion power per range bin in 6 bands (0.03-0.3, 0.3-0.8, 0.8-2.5, 2.5-5 as best40, +5-20,
            20-100 Hz that only 200-Hz data hold), powers summed over the antennas (not coherently)       [16 x 6]
    rdm4mov the same with the static part = a 5-s moving average instead of the window mean            [16 x 6]
    circ    I/Q non-circularity rho = |E[z^2]| / E[|z|^2] of the dynamic part per bin, antenna mean       [16]
    ampm    AM / PM ratio at the chest bin: RMS of d|z|/|z| over RMS of d(angle) in 0.8-3 Hz, antenna mean  [1]
"""
from __future__ import annotations

import numpy as np

from radarpipe.bpstudy import maps
from radarpipe.dsp import slowtime
from radarpipe.dsp.filters import bandpass

BANDS = ((0.03, 0.3), (0.3, 0.8), (0.8, 2.5), (2.5, 5.0), (5.0, 20.0), (20.0, 100.0))
GATE_M = (0.30, 0.70)
MAP_VARIANTS = ("logf", "hrn", "beam", "relmod", "align")


def _cellmap(P: np.ndarray, cell: np.ndarray, nf: int) -> np.ndarray:
    return np.log10(np.stack([P[cell == j].sum(0) for j in range(nf)], -1) + 1e-12).astype(np.float32)


def _chest(x: np.ndarray, r: np.ndarray) -> int:
    gate = np.flatnonzero((r >= GATE_M[0]) & (r <= GATE_M[1]))
    return int(gate[np.argmax(slowtime.moving_power(x)[gate])])


def _f0(x: np.ndarray, b: int, fs: float, lam: float) -> float:
    """Heart rate (Hz) of the window: spectral peak of the 0.8-4 Hz band of the chest displacement in 0.8-2.5 Hz."""
    d = bandpass(slowtime.site_signal(x[:, :, b], lam)[3], fs, (0.8, 4.0))
    f = np.fft.rfftfreq(len(d), 1 / fs)
    s = np.abs(np.fft.rfft(d * np.hanning(len(d))))
    band = (f >= 0.8) & (f <= 2.5)
    return float(f[band][np.argmax(s[band])])


def window_variants(x: np.ndarray, fs: float, lam: float, r: np.ndarray) -> dict:
    W = len(x)
    f = np.abs(np.fft.fftfreq(W, 1 / fs))
    hann = np.hanning(W)[:, None, None]
    dyn = x - x.mean(0)
    F = np.fft.fft(dyn * hann, axis=0)
    P = np.abs(F) ** 2
    nf = maps.NF
    b = _chest(x, r)
    out = {}
    out["logf"] = _cellmap(P, np.minimum(((np.log(np.maximum(f, 0.05)) - np.log(0.05)) / (np.log(100.0) - np.log(0.05)) * nf)
                                         .astype(int), nf - 1), nf)
    try:
        f0 = _f0(x, b, fs, lam)
    except (ValueError, np.linalg.LinAlgError):
        f0 = 1.2
    out["hrn"] = _cellmap(P, np.minimum((f / f0 / (16.0 / nf)).astype(int), nf - 1), nf)
    abs_cell = maps.cells(f)
    out["beam"] = _cellmap(np.abs(np.fft.fft(F, axis=1) / np.sqrt(F.shape[1])) ** 2, abs_cell, nf)
    st = np.log10(np.abs(x.mean(0)) ** 2 + 1e-12).astype(np.float32)        # [antennas, bins]
    out["relmod"] = _cellmap(P, abs_cell, nf) - st[..., None]
    idx = np.clip(np.arange(b - 4, b + 12), 0, x.shape[2] - 1)
    out["align"] = _cellmap(P[:, :, idx], abs_cell, nf)
    # ---- window features
    Ps = P.sum(1)                                                            # [W, bins], powers summed over antennas
    out["rdm4"] = np.log10(np.stack([Ps[(f >= lo) & (f < hi)].sum(0) for lo, hi in BANDS], -1) + 1e-12).ravel()
    k = int(round(5 * fs))
    ker = np.ones(k) / k
    cs = np.cumsum(np.concatenate([np.zeros((1,) + x.shape[1:]), x]), 0)
    half = k // 2
    lo_i = np.clip(np.arange(W) - half, 0, W)
    hi_i = np.clip(np.arange(W) - half + k, 0, W)
    moving = (cs[hi_i] - cs[lo_i]) / (hi_i - lo_i)[:, None, None]
    Pm = (np.abs(np.fft.fft((x - moving) * hann, axis=0)) ** 2).sum(1)
    out["rdm4mov"] = np.log10(np.stack([Pm[(f >= lo) & (f < hi)].sum(0) for lo, hi in BANDS], -1) + 1e-12).ravel()
    out["circ"] = (np.abs((dyn ** 2).mean(0)) / ((np.abs(dyn) ** 2).mean(0) + 1e-30)).mean(0)          # [bins]
    z = x[:, :, b]
    am = bandpass(np.diff(np.abs(z), axis=0) / (np.abs(z[1:]) + 1e-30), fs, (0.8, 3.0), axis=0)
    pm = bandpass(np.diff(np.unwrap(np.angle(z), axis=0), axis=0), fs, (0.8, 3.0), axis=0)
    pm_rms = np.sqrt((pm ** 2).mean(0))
    ok = pm_rms > 1e-9                                       # a window of repeated (lost) frames has no phase motion:
    out["ampm"] = np.array([float(np.mean(np.sqrt((am[:, ok] ** 2).mean(0)) / pm_rms[ok])) if ok.any() else np.nan])  # no ratio
    del ker
    return out


def beam_rdm4(cube: dict, beams: np.ndarray) -> dict:  # quality-ok: called from results/bpfeat/run_round11_beamrdm.py
    """rdm4 in the angle domain (spbench rounds 12-14): the window's channels steered to `beams` [ch, beam]; 'rdm4best'
    = the band powers of the single beam with the largest 0.8-2.5 Hz motion power at the chest bin, 'rdm4beams' = the
    powers summed over the beams. Same windows as build()."""
    rF, valid, fs, r = cube["rF"], ~cube["invalid"], float(cube["fs"]), cube["rBins"]
    static = rF[valid].mean(0)
    W, step = int(round(maps.WIN_S * fs)), int(round(maps.STEP_S * fs))
    f = np.abs(np.fft.fftfreq(W, 1 / fs))
    hann = np.hanning(W)[:, None, None]
    card = (f >= 0.8) & (f < 2.5)
    acc: dict = {"rdm4best": [], "rdm4beams": []}
    for s in range(0, len(rF) - W + 1, step):
        x = rF[s:s + W].astype(np.complex128)
        x[~valid[s:s + W]] = static
        xb = np.einsum("fcb,cd->fdb", x, beams)                              # [W, beams, bins]
        P = np.abs(np.fft.fft((xb - xb.mean(0)) * hann, axis=0)) ** 2
        b = _chest(x, r)
        best = int(np.argmax(P[card, :, b].sum(0)))
        for k, Q in (("rdm4best", P[:, best]), ("rdm4beams", P.sum(1))):
            acc[k].append(np.log10(np.stack([Q[(f >= lo) & (f < hi)].sum(0) for lo, hi in BANDS], -1) + 1e-12).ravel())
    return {k: np.stack(v).astype(np.float32) for k, v in acc.items()}


def build(cube: dict) -> dict:
    """{name: array [n windows, ...]} of every variant for the windows of maps.windows(cube)."""
    rF, valid, fs, lam, r = cube["rF"], ~cube["invalid"], float(cube["fs"]), float(cube["lam"]), cube["rBins"]
    static = rF[valid].mean(0)
    W, step = int(round(maps.WIN_S * fs)), int(round(maps.STEP_S * fs))
    acc: dict = {}
    for s in range(0, len(rF) - W + 1, step):
        x = rF[s:s + W].astype(np.complex128)
        x[~valid[s:s + W]] = static
        for k, v in window_variants(x, fs, lam, r).items():
            acc.setdefault(k, []).append(v)
    return {k: np.stack(v).astype(np.float32) for k, v in acc.items()}
