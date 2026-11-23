"""Window maps for the study, adapted from the best40 maps (parralejo_fe/dl_rdm.py `_rec`, per antenna; best40
section 3.3) to our 200-Hz data. Same construction, wider frequency axis:

    for each window of 30 s (6000 samples at 200 Hz), step 10 s:
        x  = rF[window, :, 0:16];  frames that never came := the static phasor of the recording (mean over valid)
        Dy = (x - mean_t x) * hann;  P = |FFT_t(Dy)|^2 per antenna
        map[a, b, c] = log10( sum of P over the |f| of cell c + 1e-12 )
    cells (NF = 48):  30 cells of 1/6 Hz over 0-5 Hz   (exactly best40's 'abs' cells: breathing, heart fundamental)
                    + 18 log-spaced cells over 5-100 Hz (new: cardiac harmonics and faster chest micro-motion, which
                      the 10-Hz Parralejo data cannot hold; 100 Hz = Nyquist of 200 frames/s)
    -> [12 antennas, 16 bins, 48 cells]

Kept per window: the start / centre / end time (s from radar frame 0) and the share of frames that never came.
"""
from __future__ import annotations

import numpy as np

NB, WIN_S, STEP_S = 16, 30.0, 10.0
LOW_CELLS, LOW_HZ = 30, 5.0
HIGH_CELLS, HIGH_HZ = 18, 100.0
NF = LOW_CELLS + HIGH_CELLS


def cells(f: np.ndarray) -> np.ndarray:
    """Cell index of every |frequency| (Hz)."""
    low = np.minimum((f / (LOW_HZ / LOW_CELLS)).astype(int), LOW_CELLS - 1)
    edges = np.geomspace(LOW_HZ, HIGH_HZ, HIGH_CELLS + 1)
    high = LOW_CELLS + np.clip(np.searchsorted(edges, f, side="right") - 1, 0, HIGH_CELLS - 1)
    return np.where(f < LOW_HZ, low, high)


def windows(cube: dict) -> dict:
    """{maps [n, antennas, NB, NF] float32, start_s, centre_s, end_s, invalid_share} of a 200-Hz cube."""
    rF, valid, fs = cube["rF"][:, :, :NB], ~cube["invalid"], float(cube["fs"])
    static = rF[valid].mean(0)
    W, step = int(round(WIN_S * fs)), int(round(STEP_S * fs))
    cell = cells(np.abs(np.fft.fftfreq(W, 1 / fs)))
    groups = [np.flatnonzero(cell == j) for j in range(NF)]
    hann = np.hanning(W).astype(np.float32)[:, None, None]
    maps, starts, bad = [], [], []
    for s in range(0, len(rF) - W + 1, step):
        x = rF[s:s + W].astype(np.complex128)
        x[~valid[s:s + W]] = static                                      # dl_rdm: S_all of the recording
        P = np.abs(np.fft.fft((x - x.mean(0)) * hann, axis=0)) ** 2      # [W, antennas, NB]
        M = np.stack([P[g].sum(0) for g in groups], -1)                 # [antennas, NB, NF]
        maps.append(np.log10(M + 1e-12).astype(np.float32))
        starts.append(s)
        bad.append(float((~valid[s:s + W]).mean()))
    starts = np.array(starts)
    return {"maps": np.stack(maps), "start_s": starts / fs, "centre_s": (starts + W / 2) / fs,
            "end_s": (starts + W) / fs, "invalid_share": np.array(bad)}
