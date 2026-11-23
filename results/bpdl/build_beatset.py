"""Window / beat dataset for deep and semi-supervised learning (no blood pressure is read here). Every radar session
with a 200-Hz cube: the labelled sessions (results/bpfeat/labelled.py) AND the unlabelled ones (Data Recorder 15/10,
recordings/sessions/* other than Manh 05/10; their BP tables are fake and never opened). Per 30-s window (step 15 s)
of the seated steps (whole recording when there is no steps.csv), the signal chain of run_cardiac_timing.py with the
per-beat refined marks (run_beat_refine.py, adopted there):
    env_hf, env_lf  mean z envelope of the 20 most periodic chest signals per band, 100 Hz
    acc             the 8 most periodic signals (hf ranking at the beat period), acceleration band-passed 10-40 Hz,
                    sign-aligned to the first, / their common RMS, 200 Hz, float16
    disp            the same 4 first signals' displacement band-passed 0.7-12 Hz, sign-aligned, mm, 100 Hz, float16
    marks, good     refined beat marks (samples at 200 Hz), good flags; T (beat period, s), periodicity
    h10             Polar H10 R-peak times in the window (s from window start; reference for pretraining targets only,
                    never a model input), aligned per window as bpfeat.h10ref.align when the session has one
python results/bpdl/build_beatset.py [name-part ...] [--redo] -> results/bpdl/beatset/<session>.npz + sessions.csv"""
import torch  # noqa: F401  (before numpy on this PC)
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "bpfeat"))
import run_cardiac_timing as ct  # noqa: E402
from labelled import sessions as labelled  # noqa: E402
from run_beat_refine import shifts  # noqa: E402
from radarpipe.bpfeat import h10ref  # noqa: E402
from radarpipe.bpstudy import data  # noqa: E402
from radarpipe.dsp.filters import bandpass  # noqa: E402
from radarpipe.spbench import adc, est  # noqa: E402
from radarpipe.spbench.bench2 import beam_weights  # noqa: E402

OUT = Path("results/bpdl/beatset")
UNLABELLED = sorted(p for p in Path("recordings/datarec/BP_RawADC_v2_candidate").iterdir() if p.is_dir()) + [
    Path("recordings/sessions") / n for n in ("20261005_Nhan_lan1", "20261005_Nhan_lan2", "20261102_5min_lan1",
                                              "20261102_Nhan_lan1", "20261102_S001_lan1")]
N_ACC, N_DISP = 8, 4


def subject(folder: Path) -> str:
    """subject name from the folder (Data Recorder: Name_date_..., sessions: date_Name_lanN); lower-cased aliases
    of the labelled people kept apart by the caller."""
    p = folder.name.split("_")
    return p[0] if "datarec" in folder.as_posix() else "_".join(p[1:-1])


def align(a: np.ndarray, ref: np.ndarray) -> np.ndarray:
    return a if np.dot(a, ref) >= 0 else -a


def window(x: np.ndarray, r: np.ndarray, lam: float, fs: float, W: np.ndarray) -> dict:
    gate = np.flatnonzero((r >= ct.GATE_M[0]) & (r <= ct.GATE_M[1]))
    b = int(gate[np.argmax(((np.abs(x - x.mean(0)) ** 2).mean((0, 1)))[gate])])
    xs = x[:, :, max(1, b - ct.SPREAD):b + ct.SPREAD + 1]
    D = est.signals(np.concatenate([xs, np.einsum("fcb,cd->fdb", xs, W.astype(np.complex64))], axis=1), lam, "circle")
    acc = (np.gradient(np.gradient(D, axis=1), axis=1) * fs * fs).astype(np.float32)
    Bd = {k: ct.envelopes(acc, fs, band) for k, band in ct.BANDS.items()}
    T = ct.beat_period(Bd, fs)
    if not np.isfinite(T):
        return {}
    lags = slice(int(0.9 * T * fs), int(1.1 * T * fs) + 1)
    env = {k: ct.top_mean(v, lags) for k, v in Bd.items()}
    order = np.argsort(Bd["hf"][2][:, lags].max(1))[::-1]
    del Bd
    e = np.mean([v[0] for v in env.values()], 0)
    raw = np.mean([v[1] for v in env.values()], 0)
    a = ct.acf(e[None])[0]
    T = (lags.start + int(np.argmax(a[lags]))) / fs
    marks, good = ct.beat_marks(e, raw, fs, T)
    pad, a0, a1 = int(0.025 * fs), int(0.15 * fs), int(0.35 * fs)
    idx = np.flatnonzero(good & (marks >= a0 + pad) & (marks + a1 + pad <= len(e)))
    if len(idx) >= 6:
        marks = marks.copy()
        marks[idx] += shifts(np.stack([e[i - a0 - pad:i + a1 + pad] for i in marks[idx]]), pad)
    A = bandpass(acc[order[:N_ACC]], fs, (10.0, 40.0))
    A = np.stack([align(v, A[0]) for v in A])
    A /= np.sqrt((A ** 2).mean()) + 1e-30
    P = bandpass(D[order[:N_DISP]], fs, (0.7, 12.0))
    P = np.stack([align(v, P[0]) for v in P])
    return {"env_hf": env["hf"][0][::2].astype(np.float32), "env_lf": env["lf"][0][::2].astype(np.float32),
            "acc": A.astype(np.float16), "disp": P[:, ::2].astype(np.float16), "marks": marks.astype(np.int32),
            "good": good, "T": T, "periodicity": float(a[lags].max()), "per_hf": env["hf"][2], "bin": b}


def steps(folder: Path, n: int) -> list:
    return ct.seated_steps(folder) if (folder / "steps.csv").exists() else [("all", 0, n)]


def run(folder: Path, label: bool) -> dict:
    data.CHUNK = min(data.CHUNK, 250)
    c = data.cube(folder)
    rF, inv, fs, lam, r = c["rF"], c["invalid"], float(c["fs"]), float(c["lam"]), c["rBins"]
    del c
    W = beam_weights(adc.recording(folder).config, "grid63")
    H = h10ref.beat_times(folder) if (folder / "h10" / "hr.csv").exists() else None
    N, S = int(ct.WIN_S * fs), int(ct.STEP_S * fs)
    keep = {k: [] for k in ("env_hf", "env_lf", "acc", "disp", "T", "periodicity", "per_hf", "bin", "t0", "step")}
    marks, good, h10 = [], [], []
    for name, f0, f1 in steps(folder, len(rF)):
        for s0 in range(f0, min(f1, len(rF)) - N + 1, S):
            x = rF[s0:s0 + N].copy()
            v = ~inv[s0:s0 + N]
            if v.mean() < 0.9:
                continue
            x[~v] = x[v].mean(0)
            w = window(x, r, lam, fs, W)
            if not w:
                continue
            for k in ("env_hf", "env_lf", "acc", "disp", "T", "periodicity", "per_hf", "bin"):
                keep[k].append(w[k])
            keep["t0"].append(s0 / fs)
            keep["step"].append(name)
            marks.append(w["marks"])
            good.append(w["good"])
            if H is not None:
                t0 = s0 / fs
                h = H[(H >= t0 - 1) & (H <= t0 + ct.WIN_S + 1)] - t0
                h10.append(h.astype(np.float32))
            else:
                h10.append(np.zeros(0, np.float32))
    off = lambda L: np.cumsum([0] + [len(m) for m in L])
    out = {k: np.stack(v) for k, v in keep.items() if k not in ("step",)} | {
        "step": np.array(keep["step"]), "marks": np.concatenate(marks), "good": np.concatenate(good),
        "marks_off": off(marks), "h10": np.concatenate(h10), "h10_off": off(h10), "fs": fs, "has_h10": H is not None}
    np.savez_compressed(OUT / f"{folder.name}.npz", **out)
    return {"session": folder.name, "subject": subject(folder), "labelled": label, "windows": len(keep["t0"]),
            "beats_good": int(np.concatenate(good).sum()), "has_h10": H is not None, "fs": fs}


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    redo = "--redo" in argv
    parts = [a for a in argv if not a.startswith("--")]
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [(p, True) for p in labelled()] + [(p, False) for p in UNLABELLED]
    todo = [(p, l) for p, l in todo if not parts or any(s in p.name for s in parts)]
    rows = []
    for folder, label in todo:
        t = time.time()
        f = OUT / f"{folder.name}.npz"
        if f.exists() and not redo:
            z = np.load(f)
            rows.append({"session": folder.name, "subject": subject(folder), "labelled": label, "windows": len(z["t0"]),
                         "beats_good": int(z["good"].sum()), "has_h10": bool(z["has_h10"]), "fs": float(z["fs"])})
            continue
        try:
            rows.append(run(folder, label))
        except Exception as e:                                             # noqa: BLE001  (a broken cube: report, go on)
            print("FAILED", folder.name, repr(e), flush=True)
            continue
        print(rows[-1], f"{time.time() - t:.0f}s", flush=True)
        gc.collect()
    S = pd.DataFrame(rows)
    old = OUT / "sessions.csv"
    if old.exists() and parts:
        S = pd.concat([pd.read_csv(old)[lambda d: ~d.session.isin(S.session)], S], ignore_index=True)
    S.to_csv(old, index=False)
    print(S.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
