"""Session-level radar heart rate and its confidence (radar only): the multi-signal Viterbi estimator
(dsp.heart_rate.estimate, SP_FINDINGS.md) on 60-s windows every 30 s of the radar step, chest bin = largest moving
power in the gate; per session the median rate and the median confidence (score on the path / mean score, 1 = no peak).
Cached in <session>/derived/bpfeat/session_hr.json."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from radarpipe.bpstudy import data
from radarpipe.dsp import heart_rate, slowtime

WIN_S, STEP_S = 60.0, 30.0
GATE_M = (0.30, 0.70)


SP1 = {"spread_m": 0.141, "stft_s": 4.0}          # results/spbench/FINDINGS.md: +-14 cm of bins, 4-s STFT, 0.8-2.0 Hz


def session_hr(folder: Path, chain: str = "E0") -> dict:  # quality-ok: called from results/bpfeat/run_round5_hr.py
    """chain 'E0': dsp.heart_rate as in the live view (0.8-3.0 Hz); 'SP1' / 'SP4' / 'SP5': the spbench chains
    (spbench.est; SP5 = SP4 + |s''| of every signal, spbench round 21)."""
    folder = Path(folder)
    cache = folder / "derived" / "bpfeat" / ("session_hr.json" if chain == "E0" else f"session_hr_{chain}.json")
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    c = data.cube(folder)
    rF, valid, fs, lam, r = c["rF"], ~c["invalid"], float(c["fs"]), float(c["lam"]), c["rBins"]
    x = rF.astype(np.complex128)
    x[~valid] = x[valid].mean(0)
    gate = np.flatnonzero((r >= GATE_M[0]) & (r <= GATE_M[1]))
    bpm, conf = [], []
    for s0 in range(0, len(x) - int(WIN_S * fs) + 1, int(STEP_S * fs)):
        seg = x[s0:s0 + int(WIN_S * fs)]
        if chain in ("SP1", "SP4", "SP5"):
            from radarpipe.spbench import est
            kw = dict(SP1)
            if chain in ("SP4", "SP5"):        # + 63 steered beams (spbench round 14)
                from radarpipe.spbench import adc
                from radarpipe.spbench.bench2 import beam_weights
                kw |= {"beams": beam_weights(adc.recording(folder).config, "grid63"), "with_channels": True,
                       "add_s2mag": chain == "SP5"}
            v, q = est.estimate(seg, r, lam, fs, **kw)
            if np.isfinite(v):
                bpm.append(v)
                conf.append(q)
            continue
        b = int(gate[np.argmax(slowtime.moving_power(seg)[gate])])
        lo, hi = heart_rate.body_bins(b, seg.shape[2])
        e = heart_rate.estimate(seg[:, :, lo:hi], fs, lam, band=heart_rate.WIDE_BAND_HZ)
        if e:
            bpm.append(e.bpm)
            conf.append(e.confidence)
    out = {"bpm": float(np.median(bpm)), "confidence": float(np.median(conf)), "windows": len(bpm),
           "bpm_iqr": float(np.subtract(*np.percentile(bpm, [75, 25])))}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out
