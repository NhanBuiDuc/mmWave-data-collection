"""Erlangen phase 1 (Schellenberger 2020: 30 people, 24-GHz CW six-port radar at the chest, supine) through this
project's cardiac-timing chain (ERLANGEN_PLAN.md section 1).
    radar   I/Q of the whole record -> slowtime.ellipse_to_circle -> displacement (mm, lambda = c / 24 GHz) ->
            2000 -> 200 Hz; per 30-s window (step 15 s) the run_cardiac_timing / build_beatset chain on that one signal:
            acceleration, hf / lf envelopes, period, beat marks + refinement, 200-Hz ensembles -> AO / AC, LVET,
            odd / even, AC contrast, the a-priori ok gate, Td = RR - LVET; plus the beat-set arrays (100-Hz envelopes,
            0.7-12 Hz displacement, marks) for the CNN. No blood pressure is opened in this step.
    ref     (run after radar) per radar window: BP from the tfm_bp waveform (valid: finite, 30-230 mmHg, range >= 15,
            no CNAP recalibration plateau >= 0.5 s; SBP / DBP = median beat maxima / minima) and the medians of the
            Task Force Monitor beat parameters (sBP, dBP, mBP, LVET from the ICG, RRI) when the record has them.
python results/bpdl/erlangen_beatset.py radar|ref [GDN-part ...]
-> results/bpdl/erlangen/beatset/<record>.npz, radar_windows.csv; ref_windows.csv"""
import torch  # noqa: F401  (before numpy on this PC)
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).parents[1] / "bpfeat"))
import run_cardiac_timing as ct  # noqa: E402
from run_beat_refine import shifts  # noqa: E402
from radarpipe.bp.wavebp_inputs import beat_values  # noqa: E402
from radarpipe.dsp.filters import bandpass  # noqa: E402
from radarpipe.dsp.slowtime import displacement_mm, ellipse_to_circle  # noqa: E402

ROOT = Path("D:/mmwave_blood_pressure/datasets/erlangen_phase1/extracted")
OUT = Path("results/bpdl/erlangen")
FS = 200.0
LAM = 299_792_458.0 / 24.0e9
FLAT_S = 0.5


def records(parts=()) -> list[Path]:
    R = sorted(ROOT.glob("GDN*/GDN*_*.mat"))
    return [p for p in R if not parts or any(s in p.stem for s in parts)]


def displacement(path: Path) -> np.ndarray:
    m = sio.loadmat(path, variable_names=["radar_i", "radar_q", "fs_radar"], squeeze_me=True)
    z = np.asarray(m["radar_i"], float) + 1j * np.asarray(m["radar_q"], float)
    w, _, _ = ellipse_to_circle(z)
    d = displacement_mm(w, LAM)
    return resample_poly(d - d.mean(), 1, int(round(float(m["fs_radar"]) / FS)))


def window(D: np.ndarray) -> tuple[dict, dict]:
    """one 30-s window of the 200-Hz displacement -> (timing row as run_cardiac_timing.window_row, beat-set arrays)."""
    fs = FS
    acc = (np.gradient(np.gradient(D)) * fs * fs)[None].astype(np.float32)
    B = {k: ct.envelopes(acc, fs, band) for k, band in ct.BANDS.items()}
    T = ct.beat_period(B, fs)
    if not np.isfinite(T):
        return {}, {}
    lags = slice(int(0.9 * T * fs), int(1.1 * T * fs) + 1)
    env = {k: ct.top_mean(v, lags) for k, v in B.items()}
    e = np.mean([v[0] for v in env.values()], 0)
    raw = np.mean([v[1] for v in env.values()], 0)
    a = ct.acf(e[None])[0]
    T = (lags.start + int(np.argmax(a[lags]))) / fs
    row = {"T_env_s": T, "periodicity": float(a[lags].max())}
    marks, good = ct.beat_marks(e, raw, fs, T)
    pad, a0, a1 = int(0.025 * fs), int(0.15 * fs), int(0.35 * fs)
    idx = np.flatnonzero(good & (marks >= a0 + pad) & (marks + a1 + pad <= len(e)))
    if len(idx) >= 6:
        marks = marks.copy()
        marks[idx] += shifts(np.stack([e[i - a0 - pad:i + a1 + pad] for i in marks[idx]]), pad)
    pre, post = int(ct.PRE_S * fs), int(ct.POST_S * fs)
    g = marks[good & (marks >= pre) & (marks + post <= len(e))]
    ibi = np.diff(marks)[good[:-1] & good[1:]] / fs if len(marks) > 1 else np.zeros(0)
    row |= {"n_beats": len(marks), "n_good": len(g), "hr": 60 / np.median(ibi) if len(ibi) else np.nan,
            "rr_ms": 1e3 * np.median(ibi) if len(ibi) else np.nan}
    for k, (z, _, per) in env.items():
        row[f"per_{k}"] = per
        if len(g) < 5:
            continue
        S = np.array([z[i - pre:i + post] for i in g])
        ao, ac, prom, h = ct.ao_ac(S.mean(0), fs, T)
        lv = lambda E: (lambda o, c: (c - o) * 1e3)(*ct.ao_ac(E, fs, T)[:2])
        row |= {f"lvet_{k}": (ac - ao) * 1e3, f"lvet_odd_{k}": lv(S[0::2].mean(0)), f"lvet_even_{k}": lv(S[1::2].mean(0)),
                f"ac_contrast_{k}": prom / (h - np.median(S.mean(0)) + 1e-30)}
    P = bandpass(D[None], fs, (0.7, 12.0))
    arr = {"env_hf": env["hf"][0][::2].astype(np.float32), "env_lf": env["lf"][0][::2].astype(np.float32),
           "disp": P[:, ::2].astype(np.float16), "marks": marks.astype(np.int32), "good": good, "T": T,
           "periodicity": row["periodicity"]}
    return row, arr


def radar(parts=()) -> pd.DataFrame:
    (OUT / "beatset").mkdir(parents=True, exist_ok=True)
    rows = []
    for path in records(parts):
        subject, scenario = path.parent.name, path.stem.split("_")[-1]
        d = displacement(path)
        N, S = int(ct.WIN_S * FS), int(ct.STEP_S * FS)
        keep = {k: [] for k in ("env_hf", "env_lf", "disp", "T", "periodicity", "t0")}
        marks, good = [], []
        for s0 in range(0, len(d) - N + 1, S):
            x = d[s0:s0 + N]
            if not np.all(np.isfinite(x)):
                continue
            row, arr = window(x - x.mean())
            base = {"record": path.stem, "subject": subject, "scenario": scenario, "t0_s": s0 / FS}
            rows.append(base | row)
            if not arr:
                continue
            for k in ("env_hf", "env_lf", "disp", "T", "periodicity"):
                keep[k].append(arr[k])
            keep["t0"].append(s0 / FS)
            marks.append(arr["marks"])
            good.append(arr["good"])
        off = lambda L: np.cumsum([0] + [len(m) for m in L])
        np.savez_compressed(OUT / "beatset" / f"{path.stem}.npz", **{k: np.stack(v) for k, v in keep.items()},
                            marks=np.concatenate(marks), good=np.concatenate(good), marks_off=off(marks), fs=FS,
                            step=np.array([scenario] * len(keep["t0"])))
        Wd = ct.derive(pd.DataFrame([r for r in rows if r["record"] == path.stem]))
        print(f"{path.stem:22s} {len(d) / FS / 60:5.1f} min  windows {len(Wd):3d}  ok {int(Wd.ok.sum()):3d}"
              f"  hr {Wd.hr.median():5.1f}  lvet {Wd[Wd.ok].lvet_ms.median():5.0f}", flush=True)
    W = ct.derive(pd.DataFrame(rows))
    f = OUT / "radar_windows.csv"
    if parts and f.exists():
        W = pd.concat([pd.read_csv(f)[lambda q: ~q.record.isin(W.record)], W], ignore_index=True)
    W.to_csv(f, index=False)
    return W


def valid(abp: np.ndarray, fs: float) -> bool:
    """datasets.valid_window at fs: finite, 30-230 mmHg, range >= 15, no plateau >= FLAT_S, >= 4 beats."""
    if not np.all(np.isfinite(abp)) or abp.min() < 30 or abp.max() > 230 or np.ptp(abp) < 15:
        return False
    flat = np.r_[False, np.abs(np.diff(abp)) < 1e-3, False].astype(int)
    edges = np.flatnonzero(np.diff(flat))
    if len(edges) and np.max(edges[1::2] - edges[::2]) >= FLAT_S * fs:
        return False
    s, d = beat_values(abp, fs)
    return len(s) >= 4 and len(d) >= 4


def ref(parts=()) -> pd.DataFrame:
    W = pd.read_csv(OUT / "radar_windows.csv")
    rows = []
    for path in records(parts):
        m = sio.loadmat(path, variable_names=["tfm_bp", "fs_bp", "tfm_param", "tfm_param_time"], squeeze_me=True,
                        struct_as_record=False)
        bp, fs = np.asarray(m["tfm_bp"], float), float(m["fs_bp"])
        P, tp = m.get("tfm_param"), np.atleast_1d(np.asarray(m.get("tfm_param_time", []), float))
        has = P is not None and hasattr(P, "_fieldnames") and len(tp) > 10
        for t0 in W[W.record == path.stem].t0_s:
            x = bp[int(t0 * fs):int((t0 + ct.WIN_S) * fs)]
            r = {"record": path.stem, "t0_s": t0, "bp_valid": valid(x, fs)}
            if r["bp_valid"]:
                s, d = beat_values(x, fs)
                r |= {"sbp": float(np.median(s)), "dbp": float(np.median(d))}
            if has:
                k = (tp >= t0) & (tp < t0 + ct.WIN_S)
                for f in ("sBP", "dBP", "mBP", "LVET", "RRI", "HR", "SV"):         # SV: ERLANGEN_PLAN 2f (E8)
                    v = np.atleast_1d(np.asarray(getattr(P, f), float))[k] if k.sum() >= 5 else np.zeros(0)
                    r[f"tfm_{f}"] = float(np.nanmedian(v)) if len(v) else np.nan
            rows.append(r)
        print(path.stem, "param" if has else "no param", flush=True)
    Rf = pd.DataFrame(rows)
    f = OUT / "ref_windows.csv"
    if parts and f.exists():
        Rf = pd.concat([pd.read_csv(f)[lambda q: ~q.record.isin(Rf.record)], Rf], ignore_index=True)
    Rf.to_csv(f, index=False)
    return Rf


if __name__ == "__main__":
    a = sys.argv[1:]
    {"radar": radar, "ref": ref}[a[0]](tuple(a[1:]))
