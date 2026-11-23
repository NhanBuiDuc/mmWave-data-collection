"""Shape of the radar SCG beat over a whole session (no BP read until the stability gate of run_pulse_bp passes):
the 18-35 Hz (hf) and 7-35 Hz (lf) acceleration envelopes of run_cardiac_timing.py (chest bin +-3, 12 channels + 63
beams, the 20 most periodic signals per band), AO-aligned over the good beats of non-overlapping 30-s windows and
summed over the session (a 30-s ensemble is too noisy) and over each half. Features (survey 05/11: RF-SCG isovolumic
times, Wang 2025 pulse width at 25 %, BCG amplitude ratios), per band, written before any BP is read:
    ivct_ms   AO minus the largest peak in AO - [20, 120] ms (mitral closure / isovolumic moment proxy); NaN without a
              local maximum there
    w50_ms, w25_ms   width of the AO complex at 50 % / 25 % of its height above the ensemble median
    ac_ao     AC height / AO height above the ensemble median (AC = largest peak in AO + [180, min(420, 0.55 RR)] ms)
    lvet_ms   AC - AO on the session ensemble
python results/bpfeat/run_scg_morph.py [session-name-part ...] -> results/bpfeat/35_scg_morph/
python results/bpfeat/run_scg_morph.py bp   (the stability gate, then BP, as run_pulse_bp.py)"""
import torch  # noqa: F401  (before numpy on this PC)
import gc
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

sys.path.insert(0, str(Path(__file__).parent))
import run_cardiac_timing as ct  # noqa: E402
from radarpipe.bpstudy import data  # noqa: E402
from radarpipe.spbench import adc, est  # noqa: E402
from radarpipe.spbench.bench2 import beam_weights  # noqa: E402

OUT = Path("results/bpfeat/35_scg_morph")
FEATS = [f"{k}_{b}" for b in ("hf", "lf") for k in ("ivct_ms", "w50_ms", "w25_ms", "ac_ao", "lvet_ms")]


def window_sums(x: np.ndarray, r: np.ndarray, lam: float, fs: float, W: np.ndarray) -> tuple[dict, dict | None]:
    gate = np.flatnonzero((r >= ct.GATE_M[0]) & (r <= ct.GATE_M[1]))
    b = int(gate[np.argmax(((np.abs(x - x.mean(0)) ** 2).mean((0, 1)))[gate])])
    xs = x[:, :, max(1, b - ct.SPREAD):b + ct.SPREAD + 1]
    D = est.signals(np.concatenate([xs, np.einsum("fcb,cd->fdb", xs, W.astype(np.complex64))], axis=1), lam, "circle")
    acc = (np.gradient(np.gradient(D, axis=1), axis=1) * fs * fs).astype(np.float32)
    del D
    B = {k: ct.envelopes(acc, fs, band) for k, band in ct.BANDS.items()}
    del acc
    T = ct.beat_period(B, fs)
    row = {"bin": b, "T_s": T}
    if not np.isfinite(T):
        return row, None
    lags = slice(int(0.9 * T * fs), int(1.1 * T * fs) + 1)
    env = {k: ct.top_mean(v, lags) for k, v in B.items()}
    del B
    e = np.mean([v[0] for v in env.values()], 0)
    raw = np.mean([v[1] for v in env.values()], 0)
    a = ct.acf(e[None])[0]
    T = (lags.start + int(np.argmax(a[lags]))) / fs
    m, good = ct.beat_marks(e, raw, fs, T)
    pre, post = int(ct.PRE_S * fs), int(ct.POST_S * fs)
    g = m[good & (m >= pre) & (m + post <= len(e))]
    row |= {"T_s": T, "n_good": len(g)}
    if len(g) < 6:
        return row, None
    return row, {k: (np.stack([z[i - pre:i + post] for i in g]).sum(0), len(g)) for k, (z, _, _) in env.items()}


def shape(ens: np.ndarray, fs: float, T: float) -> dict:
    p0 = int(ct.PRE_S * fs)
    ao, ac, prom, h = ct.ao_ac(ens, fs, T)
    base = float(np.median(ens))
    iao = p0 + int(round(ao * fs))
    top = ens[iao] - base
    out = {"lvet_ms": (ac - ao) * 1e3 if np.isfinite(ac) else np.nan}
    for q, name in ((0.5, "w50_ms"), (0.25, "w25_ms")):
        lvl = base + q * top
        i0 = iao
        while i0 > 0 and ens[i0 - 1] >= lvl:
            i0 -= 1
        i1 = iao
        while i1 < len(ens) - 1 and ens[i1 + 1] >= lvl:
            i1 += 1
        out[name] = (i1 - i0 + 1) / fs * 1e3
    if np.isfinite(ac):
        out["ac_ao"] = float((ens[p0 + int(round(ac * fs))] - base) / (top + 1e-30))
    j0, j1 = iao - int(0.120 * fs), iao - int(0.020 * fs)
    pk, _ = find_peaks(ens[j0:j1 + 1])
    out["ivct_ms"] = float((iao - (j0 + pk[np.argmax(ens[j0 + pk])])) / fs * 1e3) if len(pk) else np.nan
    return out


def run_session(folder: Path) -> tuple[pd.DataFrame, dict, dict]:
    data.CHUNK = min(data.CHUNK, 250)
    c = data.cube(folder)
    rF, inv, fs, lam, r = c["rF"], c["invalid"], float(c["fs"]), float(c["lam"]), c["rBins"]
    del c
    W = beam_weights(adc.recording(folder).config, "grid63")
    N = int(ct.WIN_S * fs)
    rows, sums = [], []
    for name, f0, f1 in ct.seated_steps(folder):
        for s0 in range(f0, min(f1, len(rF)) - N + 1, N):
            t = time.time()
            x = rF[s0:s0 + N].copy()
            v = ~inv[s0:s0 + N]
            if v.mean() < 0.9:
                continue
            x[~v] = x[v].mean(0)
            row, acc = window_sums(x, r, lam, fs, W)
            rows.append({"session": folder.name, "step": name, "t0_s": s0 / fs} | row)
            if acc is not None:
                sums.append(acc)
            print(f"  {folder.name} {name} t0 {s0 / fs:6.0f} good {row.get('n_good', 0):2d}  {time.time() - t:.1f}s", flush=True)
            gc.collect()
    Wd = pd.DataFrame(rows)
    out, ens = {"session": folder.name}, {}
    if sums:
        T = float(Wd.T_s.median())
        h = len(sums) // 2
        for part, sel in (("", sums), ("_h1", sums[:h]), ("_h2", sums[h:])):
            for k in ct.BANDS:
                n = sum(s[k][1] for s in sel)
                if not n:
                    continue
                E = sum(s[k][0] for s in sel) / n
                ens[f"{k}{part}"] = E.astype(np.float32)
                out |= {f"{f}_{k}{part}": v for f, v in shape(E, fs, T).items()}
            out["beats" + part] = sum(s["hf"][1] for s in sel)
    return Wd, out, ens


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv == ["bp"]:                                                     # stability gate, then BP (run_pulse_bp)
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
        Wd, S, ens = run_session(folder)
        Wd.to_csv(OUT / "sessions" / f"{folder.name}_windows.csv", index=False)
        np.savez_compressed(OUT / "sessions" / f"{folder.name}_ens.npz", **ens)
        pd.DataFrame([S]).to_csv(f, index=False)
        gc.collect()
    parts = [pd.read_csv(p) for p in sorted((OUT / "sessions").glob("*_lan1.csv"))]
    if parts:
        S = pd.concat(parts)
        S.to_csv(OUT / "sessions.csv", index=False)
        pd.set_option("display.width", 250)
        print(S[["session", "beats"] + FEATS].round(1).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
