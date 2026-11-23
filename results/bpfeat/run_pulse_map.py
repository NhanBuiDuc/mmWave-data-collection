"""Pulse arrival map from the radar alone (no blood pressure is read or used here): how long after aortic opening (AO,
the beat marks of run_cardiac_timing.py, 18-35 Hz SCG envelope) the pulse moves the skin in every radar cell, and
how that time grows with distance from the heart (the single-radar pulse transit idea: one MIMO radar sees the chest,
neck and abdomen in different beams and range bins).
    cells     range bins 4-15 (0.19-0.70 m) x 63 steered beams (grid63, az -40..40, el -30..30 deg) + the 12 channels
              (no direction; kept for the per-session quality only), unwrapped-phase displacement (Taubin circle)
    pulse     velocity of each cell band-passed 0.8-20 Hz, AO marks per non-overlapping 30-s window, ensemble over all
              the good beats of the session (a 30-s ensemble is too noisy: split-half r ~0.4 at the chest) from AO - 0.2 s
              to AO + 0.6 s; t_peak = largest |velocity| in AO + [0, 0.40 s] (parabolic, ms); the same on odd / even beats
    reliable  a cell whose odd and even ensembles correlate >= 0.7 and whose odd / even t_peak differ <= 20 ms
Features per session, written down before any BP is read (reliable beam cells only):
    pat_med_ms     median t_peak                      pat_p90_ms  90th percentile (latest sites)
    pat_spread_ms  p90 - p10                          pat_slope   Theil-Sen ms per cm of distance from the heart
                                                                  centre (amplitude-weighted centroid of the 10 % of
                                                                  reliable cells with the largest pulse)
    n_rel          reliable beam cells                rel_share   share of the 756 beam cells reliable
Need >= 30 reliable cells; the same features on the first / second half of the windows (_h1, _h2) for the stability.
python results/bpfeat/run_pulse_map.py [session-name-part ...] -> results/bpfeat/34_pulse_map/sessions.csv; windows/<session>.csv, _cells.csv.gz, _session.csv, _ens.npz (the odd /
   even beat ensembles [cell, sample] of the whole session and of each half; cell = bin-major, 12 channels then beams)"""
import torch  # noqa: F401  (before numpy on this PC)
import gc
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
import run_cardiac_timing as ct  # noqa: E402
from radarpipe.bpstudy import data  # noqa: E402
from radarpipe.dsp import angle  # noqa: E402
from radarpipe.dsp.filters import bandpass  # noqa: E402
from radarpipe.spbench import adc, est  # noqa: E402
from radarpipe.spbench.bench2 import BEAM_GRIDS, beam_weights  # noqa: E402

OUT = Path("results/bpfeat/34_pulse_map")
BINS = range(4, 16)
PRE, POST, SEARCH = 0.2, 0.6, (0.0, 0.40)
BAND = (0.8, 20.0)
R_MIN, SPLIT_MS, MIN_REL = 0.7, 20.0, 30


def marks(D: np.ndarray, fs: float) -> tuple[np.ndarray, float]:
    """good AO marks (frames) and beat period from chest displacements [signal, frame], as run_cardiac_timing."""
    acc = (np.gradient(np.gradient(D, axis=1), axis=1) * fs * fs).astype(np.float32)
    B = {k: ct.envelopes(acc, fs, band) for k, band in ct.BANDS.items()}
    del acc
    T = ct.beat_period(B, fs)
    if not np.isfinite(T):
        return np.zeros(0, int), np.nan
    lags = slice(int(0.9 * T * fs), int(1.1 * T * fs) + 1)
    env = {k: ct.top_mean(v, lags) for k, v in B.items()}
    e = np.mean([v[0] for v in env.values()], 0)
    raw = np.mean([v[1] for v in env.values()], 0)
    a = ct.acf(e[None])[0]
    T = (lags.start + int(np.argmax(a[lags]))) / fs
    m, good = ct.beat_marks(e, raw, fs, T)
    return m[good], T


def t_peak(E: np.ndarray, fs: float) -> np.ndarray:
    """ms after AO of the largest |velocity| in SEARCH, per row of ensembles [cell, sample] starting PRE before AO."""
    i0, i1 = int((PRE + SEARCH[0]) * fs), int((PRE + SEARCH[1]) * fs)
    A = np.abs(E[:, i0:i1 + 1])
    k = np.argmax(A, 1)
    out = k.astype(float)
    inner = (k > 0) & (k < A.shape[1] - 1)
    r = np.arange(len(A))[inner]
    y0, y1, y2 = A[r, k[inner] - 1], A[r, k[inner]], A[r, k[inner] + 1]
    d = y0 - 2 * y1 + y2
    out[inner] += np.where(d < 0, 0.5 * (y0 - y2) / np.where(d < 0, d, -1), 0)
    return (out + i0 - PRE * fs) / fs * 1e3


def window_sums(x: np.ndarray, r: np.ndarray, lam: float, fs: float, W: np.ndarray) -> tuple:
    """one 30-s window -> (row, [2 (odd, even beats), cell, sample] sums of the AO-aligned velocity, n odd, n even)
    or (row, None) with too few beats."""
    gate = np.flatnonzero((r >= ct.GATE_M[0]) & (r <= ct.GATE_M[1]))
    b = int(gate[np.argmax(((np.abs(x - x.mean(0)) ** 2).mean((0, 1)))[gate])])
    xs = x[:, :, BINS.start:BINS.stop]
    nb, nc = W.shape[1], x.shape[1]
    D = est.signals(np.concatenate([xs, np.einsum("fcb,cd->fdb", xs, W.astype(np.complex64))], axis=1), lam, "circle")
    D = D.reshape(len(BINS), nc + nb, -1).astype(np.float32)               # [bin, ch + beam, frame]
    lo, hi = max(BINS.start, b - ct.SPREAD) - BINS.start, min(BINS.stop - 1, b + ct.SPREAD) - BINS.start
    g, T = marks(D[lo:hi + 1].reshape(-1, D.shape[-1]).astype(np.float64), fs)
    pre, post = int(PRE * fs), int(POST * fs)
    g = g[(g >= pre) & (g + post <= D.shape[-1])]
    row = {"bin": b, "T_s": T, "n_good": len(g)}
    if len(g) < 6:
        return row, None
    V = bandpass(np.gradient(D.reshape(-1, D.shape[-1]), axis=1) * fs, fs, BAND).astype(np.float32)   # mm/s
    del D
    seg = np.stack([V[:, i - pre:i + post] for i in g], 1)                 # [cell, beat, sample]
    return row, np.stack([seg[:, 0::2].sum(1), seg[:, 1::2].sum(1)]), (len(g) + 1) // 2, len(g) // 2


def cells(So: np.ndarray, Se: np.ndarray, fs: float, nc: int, nb: int) -> pd.DataFrame:
    """per cell: t_peak of the whole / odd / even ensembles, amplitude, split-half r, reliable."""
    E = So + Se
    zo, ze = So - So.mean(1, keepdims=True), Se - Se.mean(1, keepdims=True)
    rh = (zo * ze).sum(1) / np.sqrt((zo ** 2).sum(1) * (ze ** 2).sum(1) + 1e-30)
    tp, to, te = t_peak(E, fs), t_peak(So, fs), t_peak(Se, fs)
    i0, i1 = int((PRE + SEARCH[0]) * fs), int((PRE + SEARCH[1]) * fs)
    return pd.DataFrame({"bin": np.repeat(list(BINS), nc + nb), "idx": np.tile(np.arange(nc + nb), len(BINS)),
                         "beam": np.tile(np.r_[np.zeros(nc, int), np.ones(nb, int)], len(BINS)), "t_peak_ms": tp,
                         "amp": np.abs(E[:, i0:i1 + 1]).max(1), "r_half": rh, "split_ms": np.abs(to - te),
                         "reliable": (rh >= R_MIN) & (np.abs(to - te) <= SPLIT_MS)})


def features(C: pd.DataFrame, xyz: np.ndarray, nc: int, nb: int) -> dict:
    Bm = C[(C.beam == 1) & C.reliable]
    row = {"n_rel": len(Bm), "rel_share": len(Bm) / (nb * len(BINS)), "rel_share_ch": float(C[C.beam == 0].reliable.mean())}
    if len(Bm) < MIN_REL:
        return row
    P = xyz[(Bm.bin.values - BINS.start) * nb + (Bm.idx.values - nc)]
    top = Bm.amp.values >= np.quantile(Bm.amp.values, 0.9)
    c = np.average(P[top], axis=0, weights=Bm.amp.values[top])
    dist = np.linalg.norm(P - c, axis=1) * 100                            # cm
    p10, p50, p90 = np.percentile(Bm.t_peak_ms, [10, 50, 90])
    return row | {"pat_med_ms": p50, "pat_p90_ms": p90, "pat_spread_ms": p90 - p10,
                  "pat_slope": stats.theilslopes(Bm.t_peak_ms.values, dist)[0] if np.ptp(dist) > 0 else np.nan,
                  "centre_range_m": float(np.linalg.norm(c)), "centre_z_m": float(c[2])}


def run_session(folder: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict, dict]:
    """non-overlapping 30-s windows of the seated steps; ensembles summed over the whole session (and per half)."""
    data.CHUNK = min(data.CHUNK, 250)
    c = data.cube(folder)
    rF, inv, fs, lam, r = c["rF"], c["invalid"], float(c["fs"]), float(c["lam"]), c["rBins"]
    del c
    W = beam_weights(adc.recording(folder).config, "grid63")
    nc, nb = rF.shape[1], W.shape[1]
    dirs = np.array(BEAM_GRIDS["grid63"], float)
    xyz = np.concatenate([angle.to_xyz(np.full(len(dirs), r[k]), dirs[:, 0], dirs[:, 1]) for k in BINS])
    N = int(ct.WIN_S * fs)
    starts = [(name, s0) for name, f0, f1 in ct.seated_steps(folder) for s0 in range(f0, min(f1, len(rF)) - N + 1, N)]
    rows, sums = [], []
    for name, s0 in starts:
        t = time.time()
        x = rF[s0:s0 + N].copy()
        v = ~inv[s0:s0 + N]
        if v.mean() < 0.9:
            continue
        x[~v] = x[v].mean(0)
        row, *acc = window_sums(x, r, lam, fs, W)
        rows.append({"session": folder.name, "step": name, "t0_s": s0 / fs} | row)
        if acc[0] is not None:
            sums.append(acc)
        print(f"  {folder.name} {name} t0 {s0 / fs:6.0f} good {row['n_good']:2d}  {time.time() - t:.1f}s", flush=True)
        gc.collect()
    out = {"session": folder.name}
    C, ens = pd.DataFrame(), {"fs": fs, "nc": nc, "nb": nb}
    if sums:
        h = len(sums) // 2
        for part, sel in (("", sums), ("_h1", sums[:h]), ("_h2", sums[h:])):
            if not sel:
                continue
            So = sum(s[0][0] for s in sel) / sum(s[1] for s in sel)
            Se = sum(s[0][1] for s in sel) / sum(s[2] for s in sel)
            Cp = cells(So, Se, fs, nc, nb)
            ens |= {"odd" + part: So.astype(np.float32), "even" + part: Se.astype(np.float32)}
            out |= {k + part: v for k, v in features(Cp, xyz, nc, nb).items()}
            out["beats" + part] = sum(s[1] + s[2] for s in sel)
            if part == "":
                C = Cp.assign(session=folder.name)
    return pd.DataFrame(rows), C, out, ens


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "windows").mkdir(exist_ok=True)
    for folder in ct.sessions():
        if argv and not any(a in folder.name for a in argv):
            continue
        f = OUT / "windows" / f"{folder.name}.csv"
        if f.exists() and (OUT / "windows" / f"{folder.name}_ens.npz").exists():
            continue
        print(folder.name, flush=True)
        Wd, C, S, ens = run_session(folder)
        np.savez_compressed(OUT / "windows" / f"{folder.name}_ens.npz", **ens)
        Wd.to_csv(f, index=False)
        C.to_csv(OUT / "windows" / f"{folder.name}_cells.csv.gz", index=False)
        pd.DataFrame([S]).to_csv(OUT / "windows" / f"{folder.name}_session.csv", index=False)
        del Wd, C
        gc.collect()
    parts = [pd.read_csv(p) for p in sorted((OUT / "windows").glob("*_session.csv"))]
    if parts:
        S = pd.concat(parts)
        S.to_csv(OUT / "sessions.csv", index=False)
        pd.set_option("display.width", 220)
        print(S.round(2).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
