"""Radar-only body and physiology features per labelled session (no BP read), for the subject-level BP search on the
pooled 13 subjects. Over the radar step (end of the first cuff + 5 s .. start of the last cuff, from the session's
cuff events), in 30-s windows, median over windows:
    chest_range_m     range of the chest bin (largest moving power in 0.30-0.70 m)
    rcs_db            mean power of the chest bin, + 40 log10(range): the radar equation's distance term removed
    range_extent_m    contiguous bins around the chest within 10 dB of its moving power
    beam_extent       share of the 63 steered beams (grid63) within 3 dB of the strongest, at the chest bin (body width)
    breath_rate       0.1-0.5 Hz spectral peak of the chest displacement, /min
    breath_depth_mm   peak-to-peak of the 0.05-0.7 Hz displacement; breath_cv: its CV over windows
    heart_amp_um      RMS of the 0.8-3 Hz displacement (cardiac + breathing harmonics), micrometres
    hr_sp5, hr_sp5_iqr  bpfeat.session_hr(chain SP5)
-> results/bpfeat/30_body/body_feats.csv"""
import torch  # noqa: F401  (before numpy on this PC)
import gc
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal

from radarpipe.bpfeat.session_hr import session_hr
from radarpipe.bpstudy import data
from radarpipe.dsp import slowtime
from radarpipe.dsp.filters import bandpass
from radarpipe.recorder.store import load_session
from radarpipe.spbench import adc
from radarpipe.spbench.bench2 import beam_weights

OUT = Path("results/bpfeat/30_body")
WIN_S = 30.0


def step(session, fs):
    ev = sorted((e["frame"] / fs, e["type"]) for e in session.events if e["type"] in ("cuff_start", "cuff_end"))
    starts = [t for t, k in ev if k == "cuff_start"]
    ends = [t for t, k in ev if k == "cuff_end"]
    a = (min(ends) if ends else 0.0) + 5.0
    b = max(starts) if len(starts) > 1 else session.num_frames / fs
    return a, b


def features(folder: Path) -> dict:
    s = load_session(folder)
    c = data.cube(folder)
    fs, lam, r = float(c["fs"]), float(c["lam"]), c["rBins"]
    a, b = step(s, fs)
    W = beam_weights(adc.recording(folder).config, "grid63").astype(np.complex64)
    gate = np.flatnonzero((r >= 0.30) & (r <= 0.70))
    rows = []
    for t0 in np.arange(a, b - WIN_S + 1e-9, WIN_S):
        sl = slice(int(t0 * fs), int((t0 + WIN_S) * fs))
        if c["invalid"][sl].mean() > 0.05:
            continue
        x = c["rF"][sl]
        mp = slowtime.moving_power(x)
        k = int(gate[np.argmax(mp[gate])])
        lo = k
        while lo > 0 and mp[lo - 1] >= mp[k] / 10:
            lo -= 1
        hi = k
        while hi < len(mp) - 1 and mp[hi + 1] >= mp[k] / 10:
            hi += 1
        bp = np.mean(np.abs(x[:, :, k] @ W) ** 2, axis=0)                  # [beam] power at the chest bin
        d = slowtime.site_signal(x[:, :, k].astype(np.complex128), lam)[3]
        br = bandpass(d[None], fs, (0.05, 0.7))[0]
        f, P = signal.welch(bandpass(d[None], fs, (0.1, 0.5))[0], fs, nperseg=int(min(len(d), 20 * fs)))
        band = (f >= 0.1) & (f <= 0.5)
        rows.append({"chest_range_m": r[k], "rcs_db": 10 * np.log10(np.mean(np.abs(x[:, :, k]) ** 2)) + 40 * np.log10(r[k]),
                     "range_extent_m": (hi - lo + 1) * (r[1] - r[0]), "beam_extent": float((bp >= bp.max() / 2).mean()),
                     "breath_rate": 60 * f[band][np.argmax(P[band])], "breath_depth_mm": float(np.ptp(br)),
                     "heart_amp_um": 1e3 * float(np.std(bandpass(d[None], fs, (0.8, 3.0))[0]))})
    D = pd.DataFrame(rows)
    out = D.median().to_dict() | {"breath_cv": float(D.breath_depth_mm.std() / D.breath_depth_mm.mean()), "windows": len(D)}
    h = session_hr(folder, "SP5")
    out |= {"hr_sp5": h["bpm"], "hr_sp5_iqr": h["bpm_iqr"]}
    del c
    gc.collect()
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "body_feats.csv"
    done = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["session"])
    rows = done.to_dict("records")
    sys.path.insert(0, str(Path(__file__).parent))
    from labelled import sessions                                          # the labelled sessions (same 15 + new)
    for f in sessions():
        if f.name in set(done.session):
            continue
        rows.append({"session": f.name, "subject": load_session(f).info.get("subject", f.name), **features(f)})
        pd.DataFrame(rows).to_csv(path, index=False)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)


if __name__ == "__main__":
    main()
