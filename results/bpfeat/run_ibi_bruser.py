"""Beat-to-beat intervals without beat marks, after Brueser, Winter, Leonhardt (IEEE TBME 2013, 'Robust inter-beat
interval estimation in cardiac vibration signals'): around a time point, three estimators of the local interval N on
the cardiac envelope w (the 2-band SCG envelope of run_cardiac_timing.py) are normalised and multiplied,
    S_corr(N) = mean_v w[v] w[v - N]                (autocorrelation over the overlap)
    S_amdf(N) = 1 / mean_v |w[v] - w[v - N]|        (average magnitude difference, inverted)
    S_map(N)  = max_v (w[v] + w[v - N]) / 2         (maximum amplitude pairs)
N in 0.4-1.5 s, analysis window 2 x 1.5 s centred on the point, each S mapped to [0, 1] over N, N* = argmax of the
product (parabolic). Scored against the Polar H10 only (no BP): at each H10 interval inside a 30-s window (H10 placed
on the radar clock by bpfeat.h10ref.align on the refined marks), |N* at the interval's centre - H10 interval|, against
the interval of the refined marks (run_beat_refine.py 'env') matched to the same H10 beats. Rule set before the run:
Brueser intervals replace the mark intervals if their median error over the windows is lower. Added after the first run
((38)): 'marks_fair' = the radar-only choice of the mark pair around each time point (H10 used only to score, not to
pick the pair), and 'hybrid' = that pair when its length is plausible (0.7-1.3 x the window median), else Brueser.
python results/bpfeat/run_ibi_bruser.py [session-name-part ...] -> results/bpfeat/42_ibi_bruser/"""
import torch  # noqa: F401  (before numpy on this PC)
import gc
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import run_beat_refine as rb  # noqa: E402
import run_cardiac_timing as ct  # noqa: E402
from radarpipe.bpfeat import h10ref  # noqa: E402
from radarpipe.bpstudy import data  # noqa: E402
from radarpipe.spbench import adc, est  # noqa: E402
from radarpipe.spbench.bench2 import beam_weights  # noqa: E402

OUT = Path("results/bpfeat/42_ibi_bruser")
NMIN, NMAX = 0.4, 1.5


def envelope(x, r, lam, fs, W):
    """(mean z envelope of the 2 bands, refined marks in s) of one window, as run_beat_refine.window."""
    gate = np.flatnonzero((r >= ct.GATE_M[0]) & (r <= ct.GATE_M[1]))
    b = int(gate[np.argmax(((np.abs(x - x.mean(0)) ** 2).mean((0, 1)))[gate])])
    xs = x[:, :, max(1, b - ct.SPREAD):b + ct.SPREAD + 1]
    D = est.signals(np.concatenate([xs, np.einsum("fcb,cd->fdb", xs, W.astype(np.complex64))], axis=1), lam, "circle")
    acc = (np.gradient(np.gradient(D, axis=1), axis=1) * fs * fs).astype(np.float32)
    del D
    Bd = {k: ct.envelopes(acc, fs, band) for k, band in ct.BANDS.items()}
    del acc
    T = ct.beat_period(Bd, fs)
    if not np.isfinite(T):
        return None, None
    lags = slice(int(0.9 * T * fs), int(1.1 * T * fs) + 1)
    env = {k: ct.top_mean(v, lags) for k, v in Bd.items()}
    e = np.mean([v[0] for v in env.values()], 0)
    raw = np.mean([v[1] for v in env.values()], 0)
    a = ct.acf(e[None])[0]
    T = (lags.start + int(np.argmax(a[lags]))) / fs
    m, good = ct.beat_marks(e, raw, fs, T)
    pre, post, pad = int(rb.PRE * fs), int(rb.POST * fs), int(rb.PAD_S * fs)
    g = m[good & (m >= pre + pad) & (m + post + pad <= len(e))]
    if len(g) < 6:
        return e, None
    return e, (g + rb.shifts(np.stack([e[i - pre - pad:i + post + pad] for i in g]), pad)) / fs


def bruser(w: np.ndarray, fs: float) -> float:
    n = np.arange(int(NMIN * fs), int(NMAX * fs) + 1)
    L = len(w)
    S = np.empty((3, len(n)))
    for i, k in enumerate(n):
        a, b = w[k:], w[:L - k]
        S[0, i] = np.mean(a * b)
        S[1, i] = 1.0 / (np.mean(np.abs(a - b)) + 1e-9)
        S[2, i] = np.max(a + b) / 2
    S = (S - S.min(1, keepdims=True)) / (np.ptp(S, 1, keepdims=True) + 1e-12)
    P = S.prod(0)
    j = int(np.argmax(P))
    jj = float(j)
    if 0 < j < len(P) - 1 and (d := P[j - 1] - 2 * P[j] + P[j + 1]) < 0:
        jj += 0.5 * (P[j - 1] - P[j + 1]) / d
    return (n[0] + jj) / fs


def run_session(folder: Path) -> pd.DataFrame:
    data.CHUNK = min(data.CHUNK, 250)
    c = data.cube(folder)
    rF, inv, fs, lam, r = c["rF"], c["invalid"], float(c["fs"]), float(c["lam"]), c["rBins"]
    del c
    W = beam_weights(adc.recording(folder).config, "grid63")
    H = h10ref.beat_times(folder)
    N = int(ct.WIN_S * fs)
    half = int(NMAX * fs)
    rows = []
    for name, f0, f1 in ct.seated_steps(folder):
        for s0 in range(f0, min(f1, len(rF)) - N + 1, N):
            t = time.time()
            x = rF[s0:s0 + N].copy()
            v = ~inv[s0:s0 + N]
            if v.mean() < 0.9:
                continue
            x[~v] = x[v].mean(0)
            e, mk = envelope(x, r, lam, fs, W)
            if mk is None:
                continue
            t0 = s0 / fs
            al = h10ref.align(t0 + mk, H, t0, t0 + ct.WIN_S)
            if "delta_s" not in al:
                continue
            Hh = H[(H >= t0) & (H < t0 + ct.WIN_S)] + al["delta_s"] - t0          # window time
            eb, em, ef, eh = [], [], [], []
            dm = np.diff(mk)
            med = float(np.median(dm))
            for k in range(1, len(Hh)):
                ibi, mid = Hh[k] - Hh[k - 1], 0.5 * (Hh[k] + Hh[k - 1])
                i = int(mid * fs)
                if i - half < 0 or i + half > len(e) or not 0.3 < ibi < 2.0:
                    continue
                nb = bruser(e[i - half:i + half], fs)
                eb.append(abs(nb - ibi) * 1e3)
                j = int(np.searchsorted(mk, mid))                          # radar-only choice: the mark pair around
                d = mk[j] - mk[j - 1] if 0 < j < len(mk) else np.nan       # the time point, if plausible, else Brueser
                ok = np.isfinite(d) and 0.7 * med <= d <= 1.3 * med
                if ok:
                    ef.append(abs(d - ibi) * 1e3)
                eh.append(abs((d if ok else nb) - ibi) * 1e3)
                j0, j1 = np.abs(mk - Hh[k - 1]).argmin(), np.abs(mk - Hh[k]).argmin()
                if j1 == j0 + 1 and abs(mk[j0] - Hh[k - 1]) <= h10ref.TOL_S and abs(mk[j1] - Hh[k]) <= h10ref.TOL_S:
                    em.append(abs((mk[j1] - mk[j0]) - ibi) * 1e3)
            rows.append({"session": folder.name, "t0_s": t0, "bruser_ms": np.median(eb) if eb else np.nan,
                         "marks_ms": np.median(em) if em else np.nan, "n_bruser": len(eb), "n_marks": len(em),
                         "marks_fair_ms": np.median(ef) if ef else np.nan, "n_marks_fair": len(ef),
                         "hybrid_ms": np.median(eh) if eh else np.nan})
            print(f"  {folder.name} t0 {t0:6.0f} bruser {rows[-1]['bruser_ms']:5.1f} ({len(eb)}) marks {rows[-1]['marks_ms']:5.1f}"
                  f" ({len(em)})  {time.time() - t:.1f}s", flush=True)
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
    D = pd.concat([pd.read_csv(p) for p in sorted((OUT / "sessions").glob("*.csv")) if p.stat().st_size > 2])   # empty: no window
    D.to_csv(OUT / "windows.csv", index=False)
    pd.set_option("display.width", 200)
    cols = [c for c in ("bruser_ms", "marks_ms", "marks_fair_ms", "hybrid_ms") if c in D]
    print(D.groupby("session")[cols].median().round(1).to_string())
    print("median over windows:", D[cols].median().round(1).to_dict(), "| coverage: bruser / hybrid", int(D.n_bruser.sum()),
          "marks (H10-matched)", int(D.n_marks.sum()), "marks (radar-only pair)", int(D.get("n_marks_fair", D.n_marks).sum()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
