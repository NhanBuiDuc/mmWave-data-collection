"""Raw ADC -> model features, written step by step from 05_README_Signal_to_Model.pdf (deployed v8.2), Part A.

Every function is one section of the PDF and returns plain numpy arrays, so each step can be looked at on its own.
A.2-A.10 are written here from the formulas of the PDF; pipeline.py checks them against the deployed code
(fivemin.final_v81 / final_v8, hand-over copy) on the same frames. A.11-A.13 (coherency streams, beat tokens,
chest candidates) are long research functions: pipeline.py calls the deployed ones and keeps their intermediates.

Shapes use n = frames, c = 12 virtual channels (TX slot x 4 + RX; TX slots in chirp order TX1, TX3, TX2), b = bins.
"""
from __future__ import annotations

import numpy as np
from scipy import signal as sg

FS = 200                                   # frames per second (frameCfg period 5 ms)
NLOOP, NTX, NRX, NS = 4, 3, 4, 256         # A.3 frame layout, slowest -> fastest
INT16_PER_FRAME = NLOOP * NTX * NRX * NS * 2
RANGE_BIN_M = 0.04682                      # A.1: one native bin of the 256-point FFT (code value)
WAVELENGTH_MM = 4.8198                     # A.1: centre 62.20 GHz
HPF_GAIN_DB = np.array([-30.0, -30.0, -24.5646, -18.2599, -14.1774, -11.3245, -9.2381, -7.6629, -6.4448, -5.4844,
                        -4.7149, -4.0901, -3.5767, -3.1503, -2.793, -2.491])          # A.6, positions 0..15
WB = np.arange(3, 21)                      # A.7: absolute bins kept, 3..20 (18 bins)
GS9 = (0, -1, 1, 3, -3, 4, -4, 5, -5)      # A.7: the nine readings, in code order
DELTA = {0: 0.0, -1: -0.5, 1: 0.5, 3: 0.25, -3: -0.25, 4: 0.125, -4: -0.125, 5: 0.375, -5: -0.375}
G5, G3 = (0, -1, 1, 3, -3), (0, -1, 1)
W10 = 2000                                 # A.8: 10-s window
CELLS = np.geomspace(0.1, 50.0, 41)        # A.9: 40 log-spaced frequency cells
HF_CELLS = np.geomspace(50.0, 100.0 + 1e-6, 41)
HAD = np.array([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]], np.float32) / 2
GATE, SEARCH = (6, 16), (4, 20)            # A.10: chest gate, search region


# ------------------------------------------------------------------------------------------------- A.2 / A.3
def decode(adc: np.ndarray) -> np.ndarray:
    """adc (n, 24576) int16 -> (n, loop 4, TX slot 3, RX 4, sample 256) complex64.
    Deployed reading: even int16 = real part, odd = imaginary (I0 Q0 I1 Q1 ...). PDF A.2 notes the data rather fit
    the DCA1000 two-lane order (Q0 Q1 I0 I1 ...); the deployed models were trained on this reading, so it is kept."""
    x = np.asarray(adc, np.float32).reshape(len(adc), -1)
    return (x[:, 0::2] + 1j * x[:, 1::2]).reshape(len(adc), NLOOP, NTX, NRX, NS).astype(np.complex64)


def decode_two_lane(adc: np.ndarray) -> np.ndarray:
    """The alternative reading of A.2 (Q0 Q1 I0 I1 per 4 int16): only for showing the mirror test, never used downstream."""
    x = np.asarray(adc, np.float32).reshape(len(adc), -1, 4)
    q, i = x[..., 0:2].reshape(len(adc), -1), x[..., 2:4].reshape(len(adc), -1)
    return (i + 1j * q).reshape(len(adc), NLOOP, NTX, NRX, NS).astype(np.complex64)


# ------------------------------------------------------------------------------------------------- A.4
def fill_invalid(x: np.ndarray, invalid: np.ndarray) -> np.ndarray:
    """Linear interpolation in time over the invalid frames, real and imaginary parts apart (on range profiles)."""
    invalid = np.asarray(invalid, bool)
    if not invalid.any():
        return x
    t = np.arange(len(x))
    flat = x.reshape(len(x), -1).copy()
    for j in range(flat.shape[1]):
        flat[invalid, j] = (np.interp(t[invalid], t[~invalid], flat[~invalid, j].real)
                            + 1j * np.interp(t[invalid], t[~invalid], flat[~invalid, j].imag))
    return flat.reshape(x.shape)


# ------------------------------------------------------------------------------------------------- A.5
def range_fft(c: np.ndarray, N: int) -> np.ndarray:
    """(n, 4, 3, 4, 256) -> (n, 12, N) complex64: per-chirp DC removal, N-point FFT (rectangular, zero padded),
    coherent mean over the 4 loops, / 128. Bin j of the N grid lies at native position j * 256 / N."""
    X = np.fft.fft(c - c.mean(-1, keepdims=True), n=N, axis=-1).mean(1) / 128.0
    return X.reshape(len(c), NTX * NRX, N).astype(np.complex64)


def range_grids(c: np.ndarray, chunk: int = 200):
    """The three grids the readings need: rF512 bins 0..41, rQ odd 1024 bins 1..83, rE odd 2048 bins 1..167."""
    n = len(c)
    g512 = np.empty((n, 12, 42), np.complex64)
    gq = np.empty((n, 12, 42), np.complex64)
    ge = np.empty((n, 12, 84), np.complex64)
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        x = np.asarray(c[a:b], np.complex64)
        g512[a:b] = range_fft(x, 512)[..., :42]
        gq[a:b] = range_fft(x, 1024)[..., 1:84:2]
        ge[a:b] = range_fft(x, 2048)[..., 1:168:2]
    return g512, gq, ge


def range_grids_from_adc(adc: np.ndarray, chunk: int = 100):
    """range_grids on raw int16 frames, decoded chunk by chunk (a 30-s measurement decoded at once is 590 MB)."""
    n = len(adc)
    g512 = np.empty((n, 12, 42), np.complex64)
    gq = np.empty((n, 12, 42), np.complex64)
    ge = np.empty((n, 12, 84), np.complex64)
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        g512[a:b], gq[a:b], ge[a:b] = range_grids(decode(adc[a:b]), chunk)
    return g512, gq, ge


# ------------------------------------------------------------------------------------------------- A.6
def hpf_gain_db(pos) -> np.ndarray:
    """IF high-pass gain (dB) at native position p (interpolated, held at -2.491 dB beyond 15)."""
    return np.interp(pos, np.arange(16), HPF_GAIN_DB)


def hpf_compensate(Y: np.ndarray, pos) -> np.ndarray:
    return Y * (10 ** (-hpf_gain_db(pos) / 20)).astype(np.float32)


# ------------------------------------------------------------------------------------------------- A.7
def reading(g512, gq, ge, go: int) -> np.ndarray:
    """One reading: the 21-bin profile at positions k + delta(go), k = 0..20, HPF-compensated, bins 3..20 kept -> (n, 12, 18)."""
    k = np.arange(21)
    if go in (0, 1, -1):
        Y = hpf_compensate(g512.astype(np.complex64), np.arange(42) / 2)          # 512 grid: position j / 2
        idx = {0: 2 * k, 1: 2 * k + 1, -1: np.maximum(2 * k - 1, 0)}[go]
    elif abs(go) == 3:
        Y = hpf_compensate(gq.astype(np.complex64), (2 * np.arange(42) + 1) / 4)   # odd 1024 bins: position (2q + 1) / 4
        idx = 2 * k if go > 0 else np.maximum(2 * k - 1, 0)
    else:
        Y = hpf_compensate(ge.astype(np.complex64), (2 * np.arange(84) + 1) / 8)   # odd 2048 bins: position (2e + 1) / 8
        off8 = {4: 1, -4: -1, 5: 3, -5: -3}[go]
        idx = np.clip({1: 4 * k, -1: 4 * k - 1, 3: 4 * k + 1, -3: 4 * k - 2}[off8], 0, 83)
    return Y[:, :, idx][:, :, WB]


def readings(g512, gq, ge, gos=GS9) -> dict:
    return {go: reading(g512, gq, ge, go) for go in gos}


def reading_positions(go: int) -> np.ndarray:
    """Native positions (in bins) actually read for the 18 kept bins of a reading (edge rule included)."""
    k = np.arange(21)
    p = k + DELTA[go]
    if go == -1:
        p = np.where(k == 0, 0.0, p)
    return p[WB]


# ------------------------------------------------------------------------------------------------- A.8
def window_starts(L: int, step_s: int = 10) -> list[int]:
    n = int(L * FS)
    return list(range(0, n - W10 + 1, step_s * FS))


def static_dynamic(z: np.ndarray):
    """z (2000, 12, 18) complex window -> s (static phasor, mean over time), zd = z - s (dynamic part)."""
    s = z.mean(0, keepdims=True)
    return s, z - s


# ------------------------------------------------------------------------------------------------- A.9
def cellmat(f: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """(ncell, nf) averaging matrix over |f| (positive and negative folded); an empty cell takes the nearest FFT bin."""
    fa = np.abs(f)
    M = np.zeros((len(cells) - 1, len(f)))
    for i in range(len(cells) - 1):
        m = (fa >= cells[i]) & (fa < cells[i + 1])
        if not m.any():
            m = np.zeros_like(fa, bool)
            m[np.argmin(np.abs(fa - 0.5 * (cells[i] + cells[i + 1])))] = True
        M[i] = m / m.sum()
    return M


TAPERS_DBP = sg.windows.dpss(800, 2.0, 3)      # (3, 800): NW 2, K 3, 4-s segments
TAPERS_SBP = sg.windows.dpss(2000, 3.0, 5)     # (5, 2000): NW 3, K 5, one 10-s segment
F800 = np.fft.fftfreq(800, 1 / FS)
F2000 = np.fft.fftfreq(2000, 1 / FS)
M40 = cellmat(F800, CELLS)
MHF = cellmat(F800, HF_CELLS)
M10 = cellmat(F2000, CELLS)


def segspec(x: np.ndarray, nper: int, hop: int, tapers: np.ndarray) -> np.ndarray:
    """x (T, ...) -> (K * nseg, nper, ...) FFTs of mean-removed, tapered segments, scaled 1 / sqrt(fs * sum w^2)."""
    out = []
    for w in tapers:
        sc = 1.0 / np.sqrt(FS * (w ** 2).sum())
        for a in range(0, len(x) - nper + 1, hop):
            s = x[a:a + nper]
            s = s - s.mean(0, keepdims=True)
            out.append(np.fft.fft(s * w.reshape((-1,) + (1,) * (s.ndim - 1)), axis=0) * sc)
    return np.stack(out)


def dbp_spectrum(zd: np.ndarray):
    """A.9 DBP front end: 4 segments of 800 frames (hop 400) x 3 tapers = 12 taper-segments -> P (800, 12, 18)."""
    X = segspec(zd, 800, 400, TAPERS_DBP)
    return X, (np.abs(X) ** 2).mean(0)


def m40_hf(P: np.ndarray):
    """P (800, 12, nb) -> m40 (12, nb, 40) over 0.1-50 Hz, hf (12, nb, 40) over 50-100 Hz, log10."""
    m40 = np.log10(np.einsum("cf,fib->ibc", M40, P) + 1e-12).astype(np.float32)
    hf = np.log10(np.einsum("cf,fib->ibc", MHF, P) + 1e-12).astype(np.float32)
    return m40, hf


def phase_modulation(z: np.ndarray) -> np.ndarray:
    """pm = Im[zd conj(s) / |s|]: the part of the motion that changes the phase of the static reflection (real, (2000, 12, nb))."""
    s, zd = static_dynamic(z)
    return (zd * np.conj(s) / (np.abs(s) + 1e-12)).imag


def sbp_c40(z: np.ndarray):
    """A.9 SBP front end: pm, 4-RX Hadamard beams per TX, one 10-s segment x 5 tapers -> (12, nb, 40); channel = 4 t + h."""
    pm = phase_modulation(z)
    nb = pm.shape[-1]
    p = np.einsum("hr,ntrb->nthb", HAD, pm.reshape(len(pm), 3, 4, nb)).reshape(pm.shape)
    P = (np.abs(segspec(p, 2000, 2000, TAPERS_SBP)) ** 2).mean(0)
    return np.log10(np.einsum("cf,fib->ibc", M10, P) + 1e-12).astype(np.float32), p, P


# ------------------------------------------------------------------------------------------------- A.10
_CC = np.sqrt(CELLS[:-1] * CELLS[1:])


def chest_profile(m: np.ndarray) -> np.ndarray:
    """r(b) = log10 mean over 12 channels and the 0.1-0.6 Hz cells of 10^map -> (nb,) for one window."""
    band = (_CC >= 0.1) & (_CC <= 0.6)
    return np.log10(np.mean(10.0 ** m[..., band].astype(np.float64), axis=(0, 2)) + 1e-30)


def chest(m: np.ndarray, bins=WB, gate=GATE):
    """c* = argmax r(b) over the gate 6..16, parabolic offset d clipped to +-0.5 -> (c*, c_frac, r)."""
    r = chest_profile(m)
    ok = (bins >= gate[0]) & (bins <= gate[1])
    j = int(np.argmax(np.where(ok, r, -np.inf)))
    a, b0, cc = r[max(j - 1, 0)], r[j], r[min(j + 1, len(r) - 1)]
    den = a - 2 * b0 + cc
    d = 0.5 * (a - cc) / den if abs(den) > 1e-9 else 0.0
    return int(bins[j]), float(bins[j] + np.clip(d, -0.5, 0.5)), r


def crop(c_star: int, o: int, K: int, S=SEARCH) -> np.ndarray:
    """Spec chest:o:K -> the K absolute bins start..start+K-1, start = clip(c* + o, S0, S1 - K + 1)."""
    start = int(np.clip(c_star + o, S[0], S[1] - K + 1))
    return start + np.arange(K)


def position_channels(idx: np.ndarray, c_frac: float, F: int = 40) -> np.ndarray:
    """pos_abs = (b - 14) / 5, pos_rel = (b - c_frac) / 5, constant over the F cells -> (2, K, F)."""
    P = np.stack([(idx - 14.0) / 5.0, (idx - c_frac) / 5.0]).astype(np.float32)
    return np.repeat(P[..., None], F, -1)


def window_maps(z: np.ndarray) -> dict:
    """All A.9 / A.10 products of one window (z (2000, 12, 18) complex, filled)."""
    s, zd = static_dynamic(z)
    X, P = dbp_spectrum(zd)
    m40, hf = m40_hf(P)
    sb, pmh, Psbp = sbp_c40(z)
    c_star, c_frac, r = chest(m40)
    c_sbp, cf_sbp, r_sbp = chest(sb)
    return dict(s=s[0], P=P, m40=m40, hf=hf, sbp_c40=sb, chest=c_star, c_frac=c_frac, r=r,
                chest_sbp=c_sbp, c_frac_sbp=cf_sbp, r_sbp=r_sbp, pm_had=pmh, P_sbp=Psbp)
