"""Coherent radar SCG waveform per session and the isovolumic contraction time (RF-SCG, Ha et al. MobiCom 2020: radar
SCG fiducials MC / IM / AO / AC; survey 05/11). run_scg_morph.py averaged the 18-35 Hz ENVELOPE, low-passed at 15 Hz,
which merges the first heart sound into one blob (IVCT unmeasurable). Here the band-passed acceleration itself is
averaged, so its 20-40 Hz oscillations must stay in phase:
    window    AO marks of run_cardiac_timing (good beats); the 20 chest signals (bin +-3 x 12 channels + 63 beams) most
              periodic at the beat period (hf envelope autocorrelation); their acceleration band-passed 10-40 Hz,
              averaged over the beats from AO - 0.2 s to AO + 0.5 s, sign-aligned to the most periodic one, averaged
    session   window waveforms aligned (lag of the largest |xcorr| within +-20 ms, and sign) to the window with the
              most good beats, averaged; also per half (_h1, _h2)
Features on the session waveform, written before any BP is read (hypothesis: isovolumic contraction has to raise the
ventricle to the diastolic pressure, so IVCT grows with DBP for a given contractility; Weissler / Lewis):
    env       |Hilbert| of the waveform smoothed 10 ms; AO = its largest peak within AO mark +-40 ms
    ivct_ms   AO - the largest local maximum of env in AO - [20, 120] ms (MC / IM), NaN without one
    s1_ms     width of env above 50 % of the AO peak around AO (duration of the first heart sound complex)
    lvet_ms   largest env peak in AO + [180, min(450, 0.55 RR)] ms (AC) - AO
Gates as run_pulse_bp.gate_and_test (halves rho >= 0.6), then BP.
--align (second run, after the first failed the gate: IVCT halves rho -0.14): each beat's waveform is shifted to its
best match with the window template within +-25 ms (2 passes) before averaging -> results/bpfeat/38_scg_wave_aligned/
python results/bpfeat/run_scg_wave.py [--align] [session-name-part ...] | bp  -> results/bpfeat/38_scg_wave/"""
import torch  # noqa: F401  (before numpy on this PC)
import gc
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks, hilbert

sys.path.insert(0, str(Path(__file__).parent))
import run_cardiac_timing as ct  # noqa: E402
from radarpipe.bpstudy import data  # noqa: E402
from radarpipe.dsp.filters import bandpass  # noqa: E402
from radarpipe.spbench import adc, est  # noqa: E402
from radarpipe.spbench.bench2 import beam_weights  # noqa: E402

OUT = Path("results/bpfeat/38_scg_wave")
FEATS = ["ivct_ms", "s1_ms", "lvet_ms"]
PRE, POST, BAND = 0.2, 0.5, (10.0, 40.0)
ALIGN_MS = 0.0                                                             # --align: per-beat alignment +-25 ms


def window_wave(x: np.ndarray, r: np.ndarray, lam: float, fs: float, W: np.ndarray) -> tuple[dict, np.ndarray | None]:
    gate = np.flatnonzero((r >= ct.GATE_M[0]) & (r <= ct.GATE_M[1]))
    b = int(gate[np.argmax(((np.abs(x - x.mean(0)) ** 2).mean((0, 1)))[gate])])
    xs = x[:, :, max(1, b - ct.SPREAD):b + ct.SPREAD + 1]
    D = est.signals(np.concatenate([xs, np.einsum("fcb,cd->fdb", xs, W.astype(np.complex64))], axis=1), lam, "circle")
    acc = (np.gradient(np.gradient(D, axis=1), axis=1) * fs * fs).astype(np.float32)
    del D
    B = {k: ct.envelopes(acc, fs, band) for k, band in ct.BANDS.items()}
    T = ct.beat_period(B, fs)
    row = {"bin": b, "T_s": T}
    if not np.isfinite(T):
        return row, None
    lags = slice(int(0.9 * T * fs), int(1.1 * T * fs) + 1)
    env = {k: ct.top_mean(v, lags) for k, v in B.items()}
    e = np.mean([v[0] for v in env.values()], 0)
    raw = np.mean([v[1] for v in env.values()], 0)
    a = ct.acf(e[None])[0]
    T = (lags.start + int(np.argmax(a[lags]))) / fs
    m, good = ct.beat_marks(e, raw, fs, T)
    pre, post = int(PRE * fs), int(POST * fs)
    g = m[good & (m >= pre) & (m + post <= len(e))]
    row |= {"T_s": T, "n_good": len(g)}
    if len(g) < 6:
        return row, None
    per = B["hf"][2][:, lags].max(1)
    top = np.argsort(per)[::-1][:ct.TOP]
    del B
    S = bandpass(acc[top].astype(np.float64), fs, BAND)
    pad = int(ALIGN_MS / 1e3 * fs)
    g = g[(g >= pre + pad) & (g + post + pad <= S.shape[1])]
    if len(g) < 6:
        return row | {"n_good": len(g)}, None
    seg = np.stack([S[:, i - pre - pad:i + post + pad] for i in g], 1)     # [signal, beat, sample]
    E = seg.mean(1)
    sgn = np.sign((E * E[0]).sum(1))
    sgn[sgn == 0] = 1
    beat = (seg * sgn[:, None, None]).mean(0)                              # [beat, sample]
    if pad:                                                                # per-beat alignment to the template:
        for _ in range(2):                                                 # the AO marks jitter 5-45 ms (H10 check),
            tpl = beat.mean(0)                                             # more than a 25-Hz cycle
            k = [int(np.argmax([np.dot(tpl[pad:-pad], b[pad + d:len(b) - pad + d]) for d in range(-pad, pad + 1)])) - pad
                 for b in beat]
            beat = np.stack([np.roll(b, -d) for b, d in zip(beat, k)])
        row["shift_sd_ms"] = float(np.std(k) / fs * 1e3)
    w = beat.mean(0)[pad:len(beat[0]) - pad] if pad else beat.mean(0)
    return row, w * len(g)                                                 # weighted by the beats


def align(ref: np.ndarray, w: np.ndarray, fs: float) -> np.ndarray:
    L = int(0.020 * fs)
    c = [np.dot(ref[max(0, k):len(ref) + min(0, k)], w[max(0, -k):len(w) - max(0, k)]) for k in range(-L, L + 1)]
    k = int(np.argmax(np.abs(c))) - L
    return np.sign(c[k + L]) * np.roll(w, k)


def shape(wave: np.ndarray, fs: float, T: float) -> dict:
    p0 = int(PRE * fs)
    env = uniform_filter1d(np.abs(hilbert(wave)), max(1, int(0.010 * fs)))
    h = int(0.040 * fs)
    ao = p0 - h + int(np.argmax(env[p0 - h:p0 + h + 1]))
    out = {}
    j0, j1 = ao - int(0.120 * fs), ao - int(0.020 * fs)
    pk, _ = find_peaks(env[j0:j1 + 1])
    out["ivct_ms"] = float((ao - (j0 + pk[np.argmax(env[j0 + pk])])) / fs * 1e3) if len(pk) else np.nan
    lvl = 0.5 * env[ao]
    i0 = ao
    while i0 > 0 and env[i0 - 1] >= lvl:
        i0 -= 1
    i1 = ao
    while i1 < len(env) - 1 and env[i1 + 1] >= lvl:
        i1 += 1
    out["s1_ms"] = (i1 - i0 + 1) / fs * 1e3
    k0, k1 = ao + int(0.180 * fs), min(len(env) - 1, ao + int(min(0.450, 0.55 * T) * fs))
    out["lvet_ms"] = float((k0 + int(np.argmax(env[k0:k1 + 1])) - ao) / fs * 1e3) if k1 > k0 else np.nan
    return out


def run_session(folder: Path) -> tuple[dict, dict]:
    data.CHUNK = min(data.CHUNK, 250)
    c = data.cube(folder)
    rF, inv, fs, lam, r = c["rF"], c["invalid"], float(c["fs"]), float(c["lam"]), c["rBins"]
    del c
    W = beam_weights(adc.recording(folder).config, "grid63")
    N = int(ct.WIN_S * fs)
    rows, waves = [], []
    for name, f0, f1 in ct.seated_steps(folder):
        for s0 in range(f0, min(f1, len(rF)) - N + 1, N):
            t = time.time()
            x = rF[s0:s0 + N].copy()
            v = ~inv[s0:s0 + N]
            if v.mean() < 0.9:
                continue
            x[~v] = x[v].mean(0)
            row, w = window_wave(x, r, lam, fs, W)
            rows.append(row)
            if w is not None:
                waves.append((row["n_good"], w))
            print(f"  {folder.name} {name} t0 {s0 / fs:6.0f} good {row.get('n_good', 0):2d}  {time.time() - t:.1f}s", flush=True)
            gc.collect()
    out, ens = {"session": folder.name}, {}
    if len(waves) >= 2:
        T = float(np.nanmedian([q["T_s"] for q in rows]))
        ref = max(waves, key=lambda q: q[0])[1]
        A = [(n, align(ref, w, fs)) for n, w in waves]
        h = len(A) // 2
        for part, sel in (("", A), ("_h1", A[:h]), ("_h2", A[h:])):
            n = sum(q[0] for q in sel)
            wave = sum(q[1] for q in sel) / n
            ens["wave" + part] = wave.astype(np.float32)
            out |= {k + part: v for k, v in shape(wave, fs, T).items()}
            out["beats" + part] = n
    return out, ens


def main(argv=None) -> int:
    global OUT, ALIGN_MS
    argv = sys.argv[1:] if argv is None else argv
    if "--align" in argv:
        argv = [a for a in argv if a != "--align"]
        OUT, ALIGN_MS = Path("results/bpfeat/38_scg_wave_aligned"), 25.0
    if argv == ["bp"]:
        from run_pulse_bp import gate_and_test
        gate_and_test(pd.read_csv(OUT / "sessions.csv"), FEATS, OUT)
        return 0
    (OUT / "sessions").mkdir(parents=True, exist_ok=True)
    for folder in ct.sessions():
        if argv and not any(a in folder.name for a in argv):
            continue
        f = OUT / "sessions" / f"{folder.name}.csv"
        if f.exists():
            continue
        print(folder.name, flush=True)
        S, ens = run_session(folder)
        np.savez_compressed(OUT / "sessions" / f"{folder.name}_wave.npz", **ens)
        pd.DataFrame([S]).to_csv(f, index=False)
        gc.collect()
    parts = [pd.read_csv(p) for p in sorted((OUT / "sessions").glob("*.csv"))]
    if parts:
        S = pd.concat(parts)
        S.to_csv(OUT / "sessions.csv", index=False)
        print(S[["session"] + [c for c in S.columns if any(c.startswith(f) for f in FEATS)]].round(1).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
