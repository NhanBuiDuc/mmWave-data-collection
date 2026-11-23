"""Shape of the low-frequency chest pulse (written before any BP is read, 05/11 evening). Buxi 2017 measured the aortic
pulse with radar at the sternum; in the central pressure wave, stiffer arteries bring the reflected wave back into
systole and move the systolic peak later (augmented 'type A' wave), so the time from aortic opening to the peak of the
chest pulse should grow with SBP / pulse pressure. Data: the session ensembles of run_pulse_map.py (velocity 0.8-20 Hz,
AO-aligned, odd / even beats, whole session and halves). Heart reference = reliable beam cells within +-1 bin of the
chest bin, sign-aligned to the strongest and averaged (as run_pulse_delay.py), integrated to displacement, low-passed
10 Hz, the sign chosen so that the largest deflection in AO + [0, 400] ms is positive.
    tpk_ms    AO to that peak
    rise_ms   10 % -> 90 % of the peak on the upstroke before it (from the last minimum before the peak)
    width_ms  time above 50 % of the peak around it
Gates (run_pulse_bp.gate_and_test): halves rho >= 0.6, then BP. Hypothesis: rho(tpk_ms, SBP) > 0.
-> results/bpfeat/39_chest_pulse/"""
import torch  # noqa: F401  (before numpy on this PC)
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import run_pulse_map as pm  # noqa: E402
from radarpipe.dsp.filters import lowpass  # noqa: E402

OUT = Path("results/bpfeat/39_chest_pulse")
FEATS = ["tpk_ms", "rise_ms", "width_ms"]


def shape(E: np.ndarray, fs: float) -> dict:
    d = lowpass(np.cumsum(E) / fs, fs, 10.0)
    d = d - np.linspace(d[0], d[-1], len(d))                              # integration drift
    p0 = int(pm.PRE * fs)
    seg = d[p0:p0 + int(0.400 * fs)]
    if abs(seg.min()) > abs(seg.max()):
        d, seg = -d, -seg
    k = p0 + int(np.argmax(seg))
    j = k
    while j > 1 and d[j - 1] <= d[j]:
        j -= 1
    lo, top = d[j], d[k]
    up = d[j:k + 1]
    t10 = j + int(np.argmax(up >= lo + 0.1 * (top - lo)))
    t90 = j + int(np.argmax(up >= lo + 0.9 * (top - lo)))
    i0, i1 = k, k
    half = lo + 0.5 * (top - lo)
    while i0 > 0 and d[i0 - 1] >= half:
        i0 -= 1
    while i1 < len(d) - 1 and d[i1 + 1] >= half:
        i1 += 1
    return {"tpk_ms": (k - p0) / fs * 1e3, "rise_ms": (t90 - t10) / fs * 1e3, "width_ms": (i1 - i0 + 1) / fs * 1e3}


def session(name: str) -> dict:
    Z = np.load(pm.OUT / "windows" / f"{name}_ens.npz")
    W = pd.read_csv(pm.OUT / "windows" / f"{name}.csv")
    fs, nc, nb = float(Z["fs"]), int(Z["nc"]), int(Z["nb"])
    b = int(W.bin.mode().iloc[0])
    bins = np.repeat(list(pm.BINS), nc + nb)
    beam = np.tile(np.r_[np.zeros(nc, bool), np.ones(nb, bool)], len(pm.BINS))
    out = {"session": name}
    ref = None
    for part in ("", "_h1", "_h2"):
        So, Se = Z["odd" + part].astype(np.float64), Z["even" + part].astype(np.float64)
        C = pm.cells(So, Se, fs, nc, nb)
        heart = C.reliable.to_numpy() & beam & (np.abs(bins - b) <= 1)
        if heart.sum() < 3:
            continue
        H = (So + Se)[heart]
        top = H[np.argmax(np.abs(H).max(1))] if ref is None else ref
        sgn = np.sign((H * top).sum(1))
        E = (H * sgn[:, None]).mean(0)
        if ref is None:
            ref = E                                                        # halves aligned to the whole session
        out |= {k + part: v for k, v in shape(E, fs).items()}
        out["n_heart" + part] = int(heart.sum())
    return out


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    OUT.mkdir(parents=True, exist_ok=True)
    names = sorted(p.name[:-8] for p in (pm.OUT / "windows").glob("*_ens.npz"))
    S = pd.DataFrame([session(n) for n in names])
    S.to_csv(OUT / "sessions.csv", index=False)
    pd.set_option("display.width", 220)
    print(S.round(1).to_string(index=False))
    if argv == ["bp"]:
        from run_pulse_bp import gate_and_test
        gate_and_test(S, FEATS, OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
