"""Pulse delay between body sites from one radar (no BP read here), on the session ensembles of run_pulse_map.py:
the heart site = reliable beam cells within +-1 bin of the session's chest bin (mode of the windows' bin); every other
reliable beam cell is a remote site. Delay of a remote cell = the lag of the largest |cross-correlation| of its odd+even
ensemble with the heart reference (lags +-120 ms, parabolic; the sign of a cell's velocity is arbitrary, so |.|),
the heart reference = heart cells sign-aligned to the strongest one and averaged. Two estimators (survey, 05/11):
    xcorr     the lag above, on the 0.8-20 Hz velocity ensembles
    harmonic  R2S-BP (Bai, Geng et al., BSPC 2025): phase difference of the 1st-3rd harmonics of the beat (f = 1 / T)
              between the cell and the reference over the AO-aligned ensemble, delay_k = dphi_k / (2 pi k f), weighted
              by the cell's harmonic amplitude, unwrapped to the +-0.5 / (k f) branch nearest the xcorr lag
Sites (relative to the chest bin b):  near = bins <= b - 2 (closer to the radar)   far = bins >= b + 2
Features: delay_near_ms, delay_far_ms (median over the site's cells, xcorr) and the harmonic versions, n_near, n_far;
the same on the halves (_h1, _h2). -> results/bpfeat/34_pulse_map/delays.csv"""
import torch  # noqa: F401  (before numpy on this PC)
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import run_pulse_map as pm  # noqa: E402

LAG_MS = 120.0


def lag_ms(ref: np.ndarray, X: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """per row of X: (lag in ms of the largest |xcorr| with ref, X late = positive; peak |r|)."""
    L = int(LAG_MS / 1e3 * fs)
    r0 = (ref - ref.mean()) / (ref.std() + 1e-30)
    Z = (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-30)
    n = X.shape[1]
    C = np.stack([(Z[:, max(0, k):n + min(0, k)] * r0[max(0, -k):n - max(0, k)]).mean(1) for k in range(-L, L + 1)], 1)
    A = np.abs(C)
    i = np.argmax(A, 1)
    out = i.astype(float)
    inner = (i > 0) & (i < A.shape[1] - 1)
    rr = np.arange(len(A))[inner]
    y0, y1, y2 = A[rr, i[inner] - 1], A[rr, i[inner]], A[rr, i[inner] + 1]
    d = y0 - 2 * y1 + y2
    out[inner] += np.where(d < 0, 0.5 * (y0 - y2) / np.where(d < 0, d, -1), 0)
    return (out - L) / fs * 1e3, A.max(1)


def harmonic_ms(ref: np.ndarray, X: np.ndarray, fs: float, T: float, guess: np.ndarray) -> np.ndarray:
    t = np.arange(X.shape[1]) / fs
    w = np.hanning(X.shape[1])
    num, den = np.zeros(len(X)), np.zeros(len(X))
    for k in (1, 2, 3):
        f = k / T
        e = np.exp(-2j * np.pi * f * t) * w
        pr, px = ref @ e, X @ e
        dphi = np.angle(px * np.conj(pr))                                   # X late -> phase lags -> dphi < 0
        d = -dphi / (2 * np.pi * f)
        period = 1 / f
        d = d + period * np.round((guess / 1e3 - d) / period)               # branch nearest the xcorr lag
        a = np.abs(px)
        num += a * d
        den += a
    return num / (den + 1e-30) * 1e3


def session_delays(name: str) -> dict:
    Z = np.load(pm.OUT / "windows" / f"{name}_ens.npz")
    W = pd.read_csv(pm.OUT / "windows" / f"{name}.csv")
    fs, nc, nb = float(Z["fs"]), int(Z["nc"]), int(Z["nb"])
    b = int(W.bin.mode().iloc[0])
    T = float(W.T_s.median())
    bins = np.repeat(list(pm.BINS), nc + nb)
    beam = np.tile(np.r_[np.zeros(nc, bool), np.ones(nb, bool)], len(pm.BINS))
    out = {"session": name, "chest_bin": b, "T_s": T}
    for part in ("", "_h1", "_h2"):
        if "odd" + part not in Z:
            continue
        So, Se = Z["odd" + part].astype(np.float64), Z["even" + part].astype(np.float64)
        C = pm.cells(So, Se, fs, nc, nb)
        E = So + Se
        rel = C.reliable.to_numpy() & beam
        heart = rel & (np.abs(bins - b) <= 1)
        if heart.sum() < 3:
            out["n_heart" + part] = int(heart.sum())
            continue
        H = E[heart]
        top = np.argmax(np.abs(H).max(1))
        sgn = np.sign((H * H[top]).sum(1))
        ref = (H * sgn[:, None]).mean(0)
        lag, peak = lag_ms(ref, E, fs)
        harm = harmonic_ms(ref, E, fs, T, lag)
        out["n_heart" + part] = int(heart.sum())
        for site, sel in (("near", rel & (bins <= b - 2)), ("far", rel & (bins >= b + 2))):
            out[f"n_{site}{part}"] = int(sel.sum())
            if sel.sum() >= 5:
                out[f"delay_{site}_ms{part}"] = float(np.median(lag[sel]))
                out[f"hdelay_{site}_ms{part}"] = float(np.median(harm[sel]))
                out[f"xc_{site}{part}"] = float(np.median(peak[sel]))
    return out


def main():
    names = sorted(p.name[:-8] for p in (pm.OUT / "windows").glob("*_ens.npz"))
    D = pd.DataFrame([session_delays(n) for n in names])
    D.to_csv(pm.OUT / "delays.csv", index=False)
    pd.set_option("display.width", 250)
    cols = ["session", "chest_bin", "n_heart", "n_near", "n_far", "delay_near_ms", "delay_near_ms_h1", "delay_near_ms_h2",
            "hdelay_near_ms", "delay_far_ms", "delay_far_ms_h1", "delay_far_ms_h2", "hdelay_far_ms"]
    print(D[[c for c in cols if c in D]].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
