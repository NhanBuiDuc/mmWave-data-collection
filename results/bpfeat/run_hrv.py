"""Heart-rate variability from the radar beats (survey idea: HRV / baroreflex features in cuffless BP models; no BP read
until the gates pass). Beats = the good AO marks of run_cardiac_timing.py (18-35 Hz SCG envelope) per non-overlapping
30-s window of the seated steps; intervals only between consecutive marks 0.7-1.3 x the window median apart. The radar
interval error is 5-35 ms per beat (H10 check of run_cardiac_timing), so beat-to-beat measures (RMSSD) are out; the
features smooth over beats first (3-beat moving median):
    sd_win_ms   median over windows of the SD of the smoothed intervals (short-term, mostly respiratory sinus arrhythmia)
    sd_all_ms   SD of the window mean intervals over the session (slow drift, minutes)
    cv_win      sd_win_ms / median interval
The same from the Polar H10 R-peaks inside the same windows (validation only, never a model input). Gates, set before
any BP is read: radar vs H10 Spearman over the sessions with a belt >= 0.6, and first vs second half >= 0.6.
python results/bpfeat/run_hrv.py [session-name-part ...] | bp  -> results/bpfeat/37_hrv/"""
import torch  # noqa: F401  (before numpy on this PC)
import gc
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.ndimage import median_filter

sys.path.insert(0, str(Path(__file__).parent))
import run_cardiac_timing as ct  # noqa: E402
from radarpipe.bpfeat import h10ref  # noqa: E402
from radarpipe.bpstudy import data  # noqa: E402
from radarpipe.spbench import adc, est  # noqa: E402
from radarpipe.spbench.bench2 import beam_weights  # noqa: E402

OUT = Path("results/bpfeat/37_hrv")
FEATS = ["sd_win_ms", "sd_all_ms", "cv_win"]


def beats(x: np.ndarray, r: np.ndarray, lam: float, fs: float, W: np.ndarray) -> np.ndarray:
    """good AO marks (s from the window start) of one window, as run_cardiac_timing.window_row."""
    gate = np.flatnonzero((r >= ct.GATE_M[0]) & (r <= ct.GATE_M[1]))
    b = int(gate[np.argmax(((np.abs(x - x.mean(0)) ** 2).mean((0, 1)))[gate])])
    xs = x[:, :, max(1, b - ct.SPREAD):b + ct.SPREAD + 1]
    D = est.signals(np.concatenate([xs, np.einsum("fcb,cd->fdb", xs, W.astype(np.complex64))], axis=1), lam, "circle")
    acc = (np.gradient(np.gradient(D, axis=1), axis=1) * fs * fs).astype(np.float32)
    del D
    B = {k: ct.envelopes(acc, fs, band) for k, band in ct.BANDS.items()}
    del acc
    T = ct.beat_period(B, fs)
    if not np.isfinite(T):
        return np.zeros(0)
    lags = slice(int(0.9 * T * fs), int(1.1 * T * fs) + 1)
    env = {k: ct.top_mean(v, lags) for k, v in B.items()}
    e = np.mean([v[0] for v in env.values()], 0)
    raw = np.mean([v[1] for v in env.values()], 0)
    a = ct.acf(e[None])[0]
    T = (lags.start + int(np.argmax(a[lags]))) / fs
    m, good = ct.beat_marks(e, raw, fs, T)
    return m[good] / fs


def intervals(t: np.ndarray) -> np.ndarray:
    """smoothed beat intervals (ms) between consecutive plausible beats of one window."""
    if len(t) < 6:
        return np.zeros(0)
    d = np.diff(t)
    d = d[(d >= 0.7 * np.median(d)) & (d <= 1.3 * np.median(d))] * 1e3
    return median_filter(d, 3, mode="nearest") if len(d) >= 5 else np.zeros(0)


def features(per_window: list[np.ndarray]) -> dict:
    W = [w for w in per_window if len(w) >= 5]
    if len(W) < 4:
        return {}
    sd = np.array([w.std() for w in W])
    mu = np.array([w.mean() for w in W])
    return {"sd_win_ms": float(np.median(sd)), "sd_all_ms": float(mu.std()), "cv_win": float(np.median(sd / mu)),
            "windows": len(W)}


def run_session(folder: Path) -> dict:
    data.CHUNK = min(data.CHUNK, 250)
    c = data.cube(folder)
    rF, inv, fs, lam, r = c["rF"], c["invalid"], float(c["fs"]), float(c["lam"]), c["rBins"]
    del c
    W = beam_weights(adc.recording(folder).config, "grid63")
    H = h10ref.beat_times(folder) if (folder / "h10" / "hr.csv").exists() else None
    N = int(ct.WIN_S * fs)
    rad, h10 = [], []
    for name, f0, f1 in ct.seated_steps(folder):
        for s0 in range(f0, min(f1, len(rF)) - N + 1, N):
            t = time.time()
            x = rF[s0:s0 + N].copy()
            v = ~inv[s0:s0 + N]
            if v.mean() < 0.9:
                continue
            x[~v] = x[v].mean(0)
            rad.append(intervals(beats(x, r, lam, fs, W)))
            if H is not None:
                h10.append(intervals(H[(H >= s0 / fs) & (H < (s0 + N) / fs)]))
            print(f"  {folder.name} {name} t0 {s0 / fs:6.0f} radar {len(rad[-1]):2d}  {time.time() - t:.1f}s", flush=True)
            gc.collect()
    out = {"session": folder.name}
    h = len(rad) // 2
    for part, sel in (("", slice(None)), ("_h1", slice(0, h)), ("_h2", slice(h, None))):
        out |= {k + part: v for k, v in features(rad[sel]).items()}
        if h10:
            out |= {f"h10_{k}{part}": v for k, v in features(h10[sel]).items()}
    return out


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv == ["bp"]:
        S = pd.read_csv(OUT / "sessions.csv")
        for f in FEATS:
            ok = S[[f, "h10_" + f]].dropna()
            print(f, "radar vs H10 rho", round(stats.spearmanr(ok[f], ok["h10_" + f])[0], 2), "n", len(ok))
        valid = [f for f in FEATS if (lambda ok: len(ok) > 4 and stats.spearmanr(ok[f], ok["h10_" + f])[0] >= 0.6)(S[[f, "h10_" + f]].dropna())]
        print("valid vs H10:", valid)
        if valid:
            from run_pulse_bp import gate_and_test
            gate_and_test(S, valid, OUT)
        return 0
    (OUT / "sessions").mkdir(parents=True, exist_ok=True)
    for folder in ct.sessions():
        if argv and not any(a in folder.name for a in argv):
            continue
        f = OUT / "sessions" / f"{folder.name}.csv"
        if f.exists():
            continue
        print(folder.name, flush=True)
        pd.DataFrame([run_session(folder)]).to_csv(f, index=False)
        gc.collect()
    parts = [pd.read_csv(p) for p in sorted((OUT / "sessions").glob("*.csv"))]
    if parts:
        S = pd.concat(parts)
        S.to_csv(OUT / "sessions.csv", index=False)
        print(S[["session"] + [c for c in S.columns if c in FEATS or c[4:] in FEATS]].round(1).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
