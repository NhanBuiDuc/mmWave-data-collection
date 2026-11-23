"""Per-beat refinement of the radar AO marks, judged against the Polar H10 only (no BP anywhere). The AO marks of
run_cardiac_timing.py jitter against the H10 R-peaks by 32 ms (median window; 5 ms at Tin / Ha, the floor of the
physiological R -> AO variation), and every radar timing (HR, Td, the SCG ensembles) inherits that jitter.
Candidates per beat, each shifting the mark by the lag (+-25 ms, 2 passes) of best match with the window template:
    raw       the marks as they are
    env       on the mean z envelope of the 2 bands (what the marks were found on)
    wave      on the 10-40 Hz acceleration of the 20 most periodic chest signals, sign-aligned and averaged
              (run_scg_wave.py --align)
Scored per window with the H10 R-peaks (offset fitted per window as bpfeat.h10ref.align): jitter = SD of (mark - R)
over matched beats, and the beat-interval error |radar IBI - H10 IBI| of consecutive matched pairs. Rule set before the
run: the candidate with the lowest median jitter over the windows of the H10 sessions is adopted.
python results/bpfeat/run_beat_refine.py [session-name-part ...] -> results/bpfeat/40_beat_refine/"""
import torch  # noqa: F401  (before numpy on this PC)
import gc
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import run_cardiac_timing as ct  # noqa: E402
from radarpipe.bpfeat import h10ref  # noqa: E402
from radarpipe.bpstudy import data  # noqa: E402
from radarpipe.dsp.filters import bandpass  # noqa: E402
from radarpipe.spbench import adc, est  # noqa: E402
from radarpipe.spbench.bench2 import beam_weights  # noqa: E402

OUT = Path("results/bpfeat/40_beat_refine")
PRE, POST, PAD_S, BAND = 0.15, 0.35, 0.025, (10.0, 40.0)


def shifts(B: np.ndarray, pad: int) -> np.ndarray:
    """per-beat lag (samples, event later = positive) of best match with the template, 2 passes; B [beat, sample]."""
    total = np.zeros(len(B), int)
    for _ in range(2):
        tpl = B.mean(0)[pad:-pad]
        k = np.array([int(np.argmax([np.dot(tpl, b[pad + d:len(b) - pad + d]) for d in range(-pad, pad + 1)])) - pad for b in B])
        B = np.stack([np.roll(b, -d) for b, d in zip(B, k)])
        total += k
    return total


def window(x: np.ndarray, r: np.ndarray, lam: float, fs: float, W: np.ndarray) -> dict:
    gate = np.flatnonzero((r >= ct.GATE_M[0]) & (r <= ct.GATE_M[1]))
    b = int(gate[np.argmax(((np.abs(x - x.mean(0)) ** 2).mean((0, 1)))[gate])])
    xs = x[:, :, max(1, b - ct.SPREAD):b + ct.SPREAD + 1]
    D = est.signals(np.concatenate([xs, np.einsum("fcb,cd->fdb", xs, W.astype(np.complex64))], axis=1), lam, "circle")
    acc = (np.gradient(np.gradient(D, axis=1), axis=1) * fs * fs).astype(np.float32)
    del D
    Bd = {k: ct.envelopes(acc, fs, band) for k, band in ct.BANDS.items()}
    T = ct.beat_period(Bd, fs)
    if not np.isfinite(T):
        return {}
    lags = slice(int(0.9 * T * fs), int(1.1 * T * fs) + 1)
    env = {k: ct.top_mean(v, lags) for k, v in Bd.items()}
    e = np.mean([v[0] for v in env.values()], 0)
    raw = np.mean([v[1] for v in env.values()], 0)
    a = ct.acf(e[None])[0]
    T = (lags.start + int(np.argmax(a[lags]))) / fs
    m, good = ct.beat_marks(e, raw, fs, T)
    pre, post, pad = int(PRE * fs), int(POST * fs), int(PAD_S * fs)
    g = m[good & (m >= pre + pad) & (m + post + pad <= len(e))]
    if len(g) < 6:
        return {}
    top = np.argsort(Bd["hf"][2][:, lags].max(1))[::-1][:ct.TOP]
    del Bd
    S = bandpass(acc[top].astype(np.float64), fs, BAND)
    seg = np.stack([S[:, i - pre - pad:i + post + pad] for i in g], 1)
    E = seg.mean(1)
    sgn = np.sign((E * E[0]).sum(1))
    sgn[sgn == 0] = 1
    wave = (seg * sgn[:, None, None]).mean(0)
    envb = np.stack([e[i - pre - pad:i + post + pad] for i in g])
    return {"T": T, "raw": g / fs, "env": (g + shifts(envb, pad)) / fs, "wave": (g + shifts(wave, pad)) / fs}


def score(t: np.ndarray, H: np.ndarray, t0: float, t1: float) -> dict:
    a = h10ref.align(t, H, t0, t1)
    if "delta_s" not in a:
        return {}
    Hh = H[(H >= t0 + 1) & (H < t1 - 1)] + a["delta_s"]
    j = np.abs(Hh[:, None] - t[None]).argmin(1)
    ok = np.abs(t[j] - Hh) <= h10ref.TOL_S
    d = (t[j] - Hh)[ok]
    pair = ok[:-1] & ok[1:] & (np.diff(j) == 1)
    ibi = np.abs(np.diff(t[j]) - np.diff(Hh))[pair] * 1e3
    return {"jit_ms": float(np.std(d) * 1e3) if len(d) > 4 else np.nan,
            "ibi_mae_ms": float(np.mean(ibi)) if len(ibi) else np.nan, "matched": int(ok.sum())}


def run_session(folder: Path) -> pd.DataFrame:
    data.CHUNK = min(data.CHUNK, 250)
    c = data.cube(folder)
    rF, inv, fs, lam, r = c["rF"], c["invalid"], float(c["fs"]), float(c["lam"]), c["rBins"]
    del c
    W = beam_weights(adc.recording(folder).config, "grid63")
    H = h10ref.beat_times(folder)
    N = int(ct.WIN_S * fs)
    rows = []
    for name, f0, f1 in ct.seated_steps(folder):
        for s0 in range(f0, min(f1, len(rF)) - N + 1, N):
            t = time.time()
            x = rF[s0:s0 + N].copy()
            v = ~inv[s0:s0 + N]
            if v.mean() < 0.9:
                continue
            x[~v] = x[v].mean(0)
            M = window(x, r, lam, fs, W)
            t0 = s0 / fs
            for k in ("raw", "env", "wave"):
                if k in M:
                    rows.append({"session": folder.name, "t0_s": t0, "method": k} | score(t0 + M[k], H, t0, t0 + ct.WIN_S))
            print(f"  {folder.name} t0 {t0:6.0f} " + " ".join(f"{q['method']} {q.get('jit_ms', np.nan):5.1f}" for q in rows[-3:])
                  + f"  {time.time() - t:.1f}s", flush=True)
            gc.collect()
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    (OUT / "sessions").mkdir(parents=True, exist_ok=True)
    for folder in ct.sessions():
        if not (folder / "h10" / "hr.csv").exists() or (argv and not any(a in folder.name for a in argv)):
            continue
        f = OUT / "sessions" / f"{folder.name}.csv"
        if not f.exists():
            print(folder.name, flush=True)
            run_session(folder).to_csv(f, index=False)
    D = pd.concat([pd.read_csv(p) for p in sorted((OUT / "sessions").glob("*.csv"))])
    D.to_csv(OUT / "windows.csv", index=False)
    T = D.pivot_table(index="session", columns="method", values=["jit_ms", "ibi_mae_ms"], aggfunc="median")
    pd.set_option("display.width", 220)
    print(T.round(1).to_string())
    print("median over windows:", D.groupby("method")[["jit_ms", "ibi_mae_ms"]].median().round(1).to_dict())
    return 0


if __name__ == "__main__":
    sys.exit(main())
