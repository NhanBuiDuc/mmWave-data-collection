"""Beat-to-beat HRV from the per-beat refined radar marks (run_beat_refine.py 'env'; interval error 11 ms vs 21 ms raw).
run_hrv.py had to leave RMSSD out because of the raw marks' error; with the refined ones it is tried here (no BP read
until the gates pass; hypothesis from the HRV / baroreflex literature: lower vagal HRV with higher BP).
    rmssd_ms   per 30-s window, RMSSD of consecutive plausible intervals (0.7-1.3 x the window median), median over windows
    pnn20      share of successive differences > 20 ms, median over windows
The same from the H10 R-peaks inside the same windows (validation only). Gates set before: radar vs H10 Spearman >= 0.6
over the H10 sessions, first vs second half >= 0.6; then run_pulse_bp.gate_and_test.
python results/bpfeat/run_hrv_refined.py [session-name-part ...] | bp  -> results/bpfeat/41_hrv_refined/"""
import torch  # noqa: F401  (before numpy on this PC)
import gc
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
import run_beat_refine as rb  # noqa: E402
import run_cardiac_timing as ct  # noqa: E402
from radarpipe.bpfeat import h10ref  # noqa: E402
from radarpipe.bpstudy import data  # noqa: E402
from radarpipe.spbench import adc  # noqa: E402
from radarpipe.spbench.bench2 import beam_weights  # noqa: E402

OUT = Path("results/bpfeat/41_hrv_refined")
FEATS = ["rmssd_ms", "pnn20"]


def succ(t: np.ndarray) -> np.ndarray:
    """successive differences (ms) of plausible consecutive intervals."""
    if len(t) < 6:
        return np.zeros(0)
    d = np.diff(np.sort(t))
    ok = (d >= 0.7 * np.median(d)) & (d <= 1.3 * np.median(d))
    both = ok[:-1] & ok[1:]
    return (np.diff(d) * 1e3)[both]


def feats(per_window: list[np.ndarray]) -> dict:
    W = [w for w in per_window if len(w) >= 8]
    if len(W) < 4:
        return {}
    return {"rmssd_ms": float(np.median([np.sqrt(np.mean(w ** 2)) for w in W])),
            "pnn20": float(np.median([np.mean(np.abs(w) > 20) for w in W])), "windows": len(W)}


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
            M = rb.window(x, r, lam, fs, W)
            rad.append(succ(M["env"]) if "env" in M else np.zeros(0))
            if H is not None:
                h10.append(succ(H[(H >= s0 / fs) & (H < (s0 + N) / fs)]))
            print(f"  {folder.name} t0 {s0 / fs:6.0f} radar {len(rad[-1]):2d}  {time.time() - t:.1f}s", flush=True)
            gc.collect()
    out = {"session": folder.name}
    h = len(rad) // 2
    for part, sel in (("", slice(None)), ("_h1", slice(0, h)), ("_h2", slice(h, None))):
        out |= {k + part: v for k, v in feats(rad[sel]).items()}
        if h10:
            out |= {f"h10_{k}{part}": v for k, v in feats(h10[sel]).items()}
    return out


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv == ["bp"]:
        S = pd.read_csv(OUT / "sessions.csv")
        valid = []
        for f in FEATS:
            ok = S[[f, "h10_" + f]].dropna()
            rho = stats.spearmanr(ok[f], ok["h10_" + f])[0]
            print(f, "radar vs H10 rho", round(rho, 2), "n", len(ok))
            if rho >= 0.6:
                valid.append(f)
        if valid:
            from run_pulse_bp import gate_and_test
            gate_and_test(S, valid, OUT)
        return 0
    (OUT / "sessions").mkdir(parents=True, exist_ok=True)
    for folder in ct.sessions():
        if argv and not any(a in folder.name for a in argv):
            continue
        f = OUT / "sessions" / f"{folder.name}.csv"
        if not f.exists():
            print(folder.name, flush=True)
            pd.DataFrame([run_session(folder)]).to_csv(f, index=False)
    S = pd.concat([pd.read_csv(p) for p in sorted((OUT / "sessions").glob("*.csv"))])
    S.to_csv(OUT / "sessions.csv", index=False)
    print(S[["session"] + [c for c in S.columns if c in FEATS or c[4:] in FEATS]].round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
