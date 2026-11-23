"""Stages 1-3 of the guidelines on one window x [W, 12 antennas, 16 bins] complex128 (200 Hz, reference range grid).

Stage 1  chest range bin and antenna selection (all on radar signal quality, never on BP):
    amplitude    strongest static reflection in the gate; antennas by the principal vector
    motion       largest moving power in the gate (the project's current choice); antennas by the principal vector
    snr          the single (bin, antenna) whose displacement has the highest cardiac SNR (peak in 0.8-2 Hz over the
                 0.8-8 Hz band)
    coherence    the bin whose 12 antenna displacements agree best in the cardiac band (mean pairwise correlation);
                 antennas averaged with their sign towards the first principal component
    morphology   the bin (antennas by the principal vector) with the highest periodicity x beat-to-beat consistency of
                 its cardiac waveform (autocorrelation at the beat lag x mean beat correlation with its template)
Stage 2  I/Q correction of the chosen complex signal, then phase -> displacement x = lambda / (4 pi) phase:
    atan2 (raw angle) | dc (mean removed) | circle (Taubin centre) | ellipse (dsp.slowtime.ellipse_to_circle)
Stage 3  respiratory / cardiac separation of the displacement:
    filter       respiration 0.1-0.5 Hz, cardiac 0.8-8 Hz (zero-phase Butterworth)
    vmd          5 modes; cardiac = modes centred in 0.8-8 Hz, respiration = modes below 0.6 Hz
    eemd         IMFs; cardiac = IMFs whose spectral peak lies in 0.8-8 Hz, respiration = below 0.6 Hz
    adaptive     respiratory interference suppression: the 0.1-0.5 Hz waveform, its square and cube and the first
                 4 harmonics of the breathing rate regressed out, then 0.8-8 Hz
"""
from __future__ import annotations

import numpy as np
from scipy.signal import detrend

from radarpipe.bpfeat import decomp
from radarpipe.dsp import slowtime, vitals
from radarpipe.dsp.filters import bandpass

GATE_M = (0.30, 0.70)
CARD_BAND, RESP_BAND = (0.8, 8.0), (0.1, 0.5)
SELECTIONS = ("amplitude", "motion", "snr", "coherence", "morphology")
CORRECTIONS = ("atan2", "dc", "circle", "ellipse")
SEPARATIONS = ("filter", "vmd", "eemd", "adaptive")


def gate_bins(r: np.ndarray) -> np.ndarray:
    return np.flatnonzero((r >= GATE_M[0]) & (r <= GATE_M[1]))


def _disp(z: np.ndarray, lam: float) -> np.ndarray:
    return detrend(slowtime.displacement_mm(z, lam, slowtime.circle_fit(z)[0]))


def cardiac_snr(d: np.ndarray, fs: float) -> float:
    c = bandpass(d, fs, CARD_BAND)
    f = np.fft.rfftfreq(len(c), 1 / fs)
    p = np.abs(np.fft.rfft(c * np.hanning(len(c)))) ** 2
    band = (f >= 0.8) & (f <= 2.0)
    k = int(np.argmax(np.where(band, p, 0)))
    near = np.abs(f - f[k]) <= 0.1
    rest = (f >= CARD_BAND[0]) & (f <= CARD_BAND[1]) & ~near
    return float(10 * np.log10(p[near].sum() / (p[rest].sum() + 1e-30) + 1e-30))


def periodicity(c: np.ndarray, fs: float) -> float:
    """Highest autocorrelation at a lag of 0.4-1.25 s (48-150 beats/min)."""
    return slowtime.periodicity(c, fs, (0.8, 2.5))[0]


def select(x: np.ndarray, r: np.ndarray, lam: float, fs: float, method: str) -> dict:
    """{bin, antenna (or -1 = combined), z (complex, for stage 2), d (displacement mm, circle)} of a method."""
    gate = gate_bins(r)
    if method == "amplitude":
        b = int(gate[np.argmax(np.abs(x.mean(0)[:, gate]).mean(0))])
        z = x[:, :, b] @ slowtime.principal_vector(x[:, :, b]).conj()
        return {"bin": b, "antenna": -1, "z": z, "d": _disp(z, lam)}
    if method == "motion":
        b = int(gate[np.argmax(slowtime.moving_power(x)[gate])])
        z = x[:, :, b] @ slowtime.principal_vector(x[:, :, b]).conj()
        return {"bin": b, "antenna": -1, "z": z, "d": _disp(z, lam)}
    if method == "snr":
        best = (-np.inf, None, None)
        for b in gate:
            for a in range(x.shape[1]):
                s = cardiac_snr(_disp(x[:, a, b], lam), fs)
                if s > best[0]:
                    best = (s, int(b), a)
        _, b, a = best
        return {"bin": b, "antenna": a, "z": x[:, a, b], "d": _disp(x[:, a, b], lam)}
    if method == "coherence":
        best = (-np.inf, None, None)
        for b in gate:
            D = np.array([bandpass(_disp(x[:, a, b], lam), fs, CARD_BAND) for a in range(x.shape[1])])
            C = np.corrcoef(D)
            score = np.abs(C[np.triu_indices(len(C), 1)]).mean()
            if score > best[0]:
                best = (score, int(b), D)
        _, b, D = best
        pc = np.linalg.svd(D - D.mean(1, keepdims=True), full_matrices=False)[0][:, 0]
        raw = np.array([_disp(x[:, a, b], lam) for a in range(x.shape[1])])
        d = (np.sign(pc)[:, None] * raw).mean(0)
        z = x[:, :, b] @ slowtime.principal_vector(x[:, :, b]).conj()
        return {"bin": b, "antenna": -2, "z": z, "d": d}
    if method == "morphology":
        from radarpipe.bpfeat.beats import segment
        best = (-np.inf, None, None, None)
        for b in gate:
            z = x[:, :, b] @ slowtime.principal_vector(x[:, :, b]).conj()
            d = _disp(z, lam)
            c = bandpass(d, fs, CARD_BAND)
            seg = segment(c, fs)
            score = periodicity(c, fs) * (seg["consistency"] if seg["n"] >= 5 else 0.0)
            if score > best[0]:
                best = (score, int(b), z, d)
        _, b, z, d = best
        return {"bin": b, "antenna": -1, "z": z, "d": d}
    raise ValueError(method)


def correct(z: np.ndarray, lam: float, method: str) -> dict:
    """{phase_wrapped, phase (unwrapped), d (mm, detrended), centre, jumps (unwrap corrections), arc_cv}."""
    if method == "atan2":
        w = z
    elif method == "dc":
        w = z - z.mean()
    elif method == "circle":
        w = z - slowtime.circle_fit(z)[0]
    elif method == "ellipse":
        w = slowtime.ellipse_to_circle(z)[0]
    else:
        raise ValueError(method)
    wrapped = np.angle(w)
    phase = np.unwrap(wrapped)
    jumps = int((np.abs(np.diff(wrapped)) > np.pi).sum())
    return {"phase_wrapped": wrapped, "phase": phase, "d": detrend(vitals.phase_to_displacement_mm(phase, lam)),
            "jumps": jumps, "arc_cv": float(np.std(np.abs(w)) / (np.mean(np.abs(w)) + 1e-30)), "w": w}


def separate(d: np.ndarray, fs: float, method: str) -> dict:
    """{cardiac, resp} waveforms (mm) of a displacement."""
    if method == "filter":
        return {"cardiac": bandpass(d, fs, CARD_BAND), "resp": bandpass(d, fs, RESP_BAND)}
    if method == "vmd":
        modes, om = decomp.vmd(d, k=5, alpha=2000.0)
        hz = om * fs
        card = modes[(hz >= CARD_BAND[0]) & (hz <= CARD_BAND[1])].sum(0)
        resp = modes[hz < 0.6].sum(0)
        return {"cardiac": card if np.ndim(card) else np.zeros_like(d), "resp": resp if np.ndim(resp) else np.zeros_like(d)}
    if method == "eemd":
        q = 4                                                           # sifting at 50 Hz (the 0.8-8 Hz band fits), back to 200
        imfs = decomp.eemd(d[::q], ensembles=8)
        f = np.fft.rfftfreq(imfs.shape[1], q / fs)
        peak = np.array([f[np.argmax(np.abs(np.fft.rfft(i)))] for i in imfs])
        up = lambda s: np.interp(np.arange(len(d)), np.arange(0, len(d), q)[:len(s)], s)
        card = up(imfs[(peak >= CARD_BAND[0]) & (peak <= CARD_BAND[1])].sum(0)) if ((peak >= 0.8) & (peak <= 8)).any() else np.zeros_like(d)
        resp = up(imfs[(peak > 0) & (peak < 0.6)].sum(0)) if ((peak > 0) & (peak < 0.6)).any() else np.zeros_like(d)
        return {"cardiac": card, "resp": resp}
    if method == "adaptive":
        r = bandpass(d, fs, RESP_BAND)
        br = vitals.estimate_rate(r, fs, RESP_BAND).freq_hz
        t = np.arange(len(d)) / fs
        cols = [r, r ** 2, r ** 3] + [g(2 * np.pi * h * br * t) for h in range(1, 5) for g in (np.sin, np.cos)]
        A = np.column_stack([np.ones(len(d))] + cols)
        resid = d - A @ np.linalg.lstsq(A, d, rcond=None)[0]
        return {"cardiac": bandpass(resid, fs, CARD_BAND), "resp": r}
    raise ValueError(method)
