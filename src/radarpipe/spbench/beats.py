"""Round 5: the cardiac WAVEFORM (beat by beat), not only the rate, against the Polar H10 beat times (bpfeat.h10ref:
cumulative RR, per-window offset fitted, tolerance +-150 ms). D0 range cube, 30-s windows, step 10 s.

    single     the bpfeat chain of EXP-01 (bin by morphology, principal-vector combination, Taubin, 0.8-8 Hz)
    single_f0  'single' segmented with the SP1 rate as the beat spacing
    pc1        every channel x bin within +-14 cm (SP1 span) demodulated on its own, 0.8-8 Hz, first principal
               component of the standardised signals
    fused      the same signals sign-aligned to pc1 and averaged with weights = their cardiac SNR at the SP1 rate
    fused_f0   'fused' segmented with the SP1 rate as the beat spacing (instead of the waveform's own spectral peak)
Beats: bpfeat.beats.segment (peaks, onsets, QC). Metrics per window: F1 / sensitivity / PPV, jitter (ms, SD of the radar
beat - R-peak after the offset), usable share and beat-to-beat consistency.

python -m radarpipe.spbench.beats -> results/spbench/beats.csv, beats_summary.csv
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from radarpipe.bpfeat import beats as B, features as F, h10ref
from radarpipe.dsp.filters import bandpass
from radarpipe.spbench import adc, est
from radarpipe.spbench.bench import CONFIRM, FS, OUT, SELECT, STEP_S, WIN_S

CARD = (0.8, 8.0)
SINGLE = {"select": "morphology", "correct": "circle", "separate": "filter"}


def matched(c, f0):
    """round 6: the waveform correlated with its own median beat (template from a first segmentation at spacing f0),
    so beat-shaped energy is enhanced before the peaks are picked."""
    seg = B.segment(c, FS, f0)
    if seg["template"] is None or seg["n"] < 3:
        return c
    L = int(0.8 / f0 * FS)
    peaks = [b["peak"] for b in seg["beats"]]
    snips = [c[p - L // 2:p + L // 2] for p in peaks if p - L // 2 >= 0 and p + L // 2 <= len(c)]
    if len(snips) < 3:
        return c
    tpl = np.median(snips, 0)
    tpl = (tpl - tpl.mean()) / (np.linalg.norm(tpl - tpl.mean()) + 1e-12)
    out = np.correlate(c - c.mean(), tpl, mode="same")
    return out / (out.std() + 1e-12)


def waveforms(x, r, lam, hr_bpm, top: int | None = None, beams: np.ndarray | None = None):
    """`beams` [ch, beam]: steered beams (spbench.bench2.beam_weights) added to the channels (round 7, SP3 space)."""
    b = est.chest_bin(x, r, "motion")
    sp = max(1, int(round(0.141 / (r[1] - r[0]))))
    xs = x[:, :, max(0, b - sp):b + sp + 1]
    if beams is not None:
        xs = np.concatenate([xs, np.einsum("fcb,cd->fdb", xs, beams)], axis=1)
    D = est.signals(xs, lam, "circle")
    C = bandpass(D, FS, CARD)
    Z = (C - C.mean(1, keepdims=True)) / (C.std(1, keepdims=True) + 1e-12)
    pc = np.linalg.svd(Z, full_matrices=False)[2][0]
    sign = np.sign(Z @ pc)
    f = np.fft.rfftfreq(C.shape[1], 1 / FS)
    P = np.abs(np.fft.rfft(C * np.hanning(C.shape[1]), axis=1)) ** 2
    near = np.abs(f - hr_bpm / 60) <= 0.1
    band = (f >= CARD[0]) & (f <= 3.0)
    snr = P[:, near].sum(1) / (P[:, band & ~near].sum(1) + 1e-30)
    if top:                                                                # round 6: only the best `top` signals
        snr = np.where(snr >= np.sort(snr)[-min(top, len(snr))], snr, 0.0)
    w = snr / snr.sum()
    fused = (w[:, None] * sign[:, None] * Z).sum(0)
    if np.corrcoef(fused, pc)[0, 1] < 0:
        fused = -fused
    return {"pc1": pc * np.sqrt(len(pc)), "fused": fused}


def score(c, t0, H, f0=None):
    seg = B.segment(c, FS, f0)
    pk = np.array([t0 + b["peak"] / FS for b in seg["beats"]])
    a = h10ref.align(pk, H, t0, t0 + WIN_S)
    s, p = a.get("sensitivity", np.nan), a.get("ppv", np.nan)
    return {"f1": 2 * s * p / (s + p) if s + p > 0 else np.nan, "sensitivity": s, "ppv": p,
            "jitter_ms": a.get("jitter_ms", np.nan), "usable": seg["usable"], "consistency": seg["consistency"]}


def run_recording6(folder: Path, role: str) -> pd.DataFrame:
    """round 6: single_f0 (the adopted base), fused_f0, top-8 fusion, matched filter on both."""
    H = h10ref.beat_times(folder)
    c = adc.range_variants(folder, names=("D0",))["D0"]
    rows = []
    W, step = int(WIN_S * FS), int(STEP_S * FS)
    for s in range(0, len(c["rF"]) - W + 1, step):
        t0 = s / FS
        if ((H >= t0) & (H < t0 + WIN_S)).sum() < 10:
            continue
        x = c["rF"][s:s + W].astype(np.complex128)
        try:
            hr, _ = est.estimate(x, c["r"], c["lam"], FS, spread_m=0.141, stft_s=4.0)
            f0 = hr / 60
            card = F.run_chain(x, c["r"], c["lam"], FS, SINGLE)["sep"]["cardiac"]
            wv, w8 = waveforms(x, c["r"], c["lam"], hr), waveforms(x, c["r"], c["lam"], hr, top=8)
        except (ValueError, np.linalg.LinAlgError):
            continue
        res = {"single_f0": score(card, t0, H, f0), "fused_f0": score(wv["fused"], t0, H, f0),
               "top8_f0": score(w8["fused"], t0, H, f0), "single_mf": score(matched(card, f0), t0, H, f0),
               "fused_mf": score(matched(wv["fused"], f0), t0, H, f0)}
        for k, v in res.items():
            rows.append({"recording": folder.name, "role": role, "t0": t0, "method": k, "sp1_hr": hr, **v})
    return pd.DataFrame(rows)


def run_recording7(folder: Path, role: str) -> pd.DataFrame:
    """round 7: the adopted single + matched filter against fused waveforms over channels + 35 beams (SP3 space),
    with the SP3 rate as spacing."""
    from radarpipe.spbench.bench2 import beam_weights
    H = h10ref.beat_times(folder)
    c = adc.range_variants(folder, names=("D0",))["D0"]
    Wb = beam_weights(adc.recording(folder).config, "grid35")
    rows = []
    W, step = int(WIN_S * FS), int(STEP_S * FS)
    for s in range(0, len(c["rF"]) - W + 1, step):
        t0 = s / FS
        if ((H >= t0) & (H < t0 + WIN_S)).sum() < 10:
            continue
        x = c["rF"][s:s + W].astype(np.complex128)
        try:
            hr1, _ = est.estimate(x, c["r"], c["lam"], FS, spread_m=0.141, stft_s=4.0)
            hr3, _ = est.estimate(x, c["r"], c["lam"], FS, spread_m=0.141, stft_s=4.0, beams=Wb, with_channels=True)
            card = F.run_chain(x, c["r"], c["lam"], FS, SINGLE)["sep"]["cardiac"]
            wv, wb = waveforms(x, c["r"], c["lam"], hr3), waveforms(x, c["r"], c["lam"], hr3, beams=Wb)
        except (ValueError, np.linalg.LinAlgError):
            continue
        res = {"single_mf": score(matched(card, hr1 / 60), t0, H, hr1 / 60),
               "single_mf_sp3": score(matched(card, hr3 / 60), t0, H, hr3 / 60),
               "fused_mf_sp3": score(matched(wv["fused"], hr3 / 60), t0, H, hr3 / 60),
               "beamfused_mf_sp3": score(matched(wb["fused"], hr3 / 60), t0, H, hr3 / 60),
               "beamfused_sp3": score(wb["fused"], t0, H, hr3 / 60)}
        for k, v in res.items():
            rows.append({"recording": folder.name, "role": role, "t0": t0, "method": k, "sp3_hr": hr3, **v})
    return pd.DataFrame(rows)


def run_recording(folder: Path, role: str) -> pd.DataFrame:
    H = h10ref.beat_times(folder)
    c = adc.range_variants(folder, names=("D0",))["D0"]
    rows = []
    W, step = int(WIN_S * FS), int(STEP_S * FS)
    for s in range(0, len(c["rF"]) - W + 1, step):
        t0 = s / FS
        if ((H >= t0) & (H < t0 + WIN_S)).sum() < 10:
            continue
        x = c["rF"][s:s + W].astype(np.complex128)
        try:
            hr, _ = est.estimate(x, c["r"], c["lam"], FS, spread_m=0.141, stft_s=4.0)
            card = F.run_chain(x, c["r"], c["lam"], FS, SINGLE)["sep"]["cardiac"]
            wv = waveforms(x, c["r"], c["lam"], hr)
        except (ValueError, np.linalg.LinAlgError):
            continue
        res = {"single": score(card, t0, H), "single_f0": score(card, t0, H, hr / 60)}
        res["pc1"] = score(wv["pc1"], t0, H)
        res["fused"] = score(wv["fused"], t0, H)
        res["fused_f0"] = score(wv["fused"], t0, H, hr / 60)
        for k, v in res.items():
            rows.append({"recording": folder.name, "role": role, "t0": t0, "method": k, "sp1_hr": hr, **v})
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    rnd = argv[0] if argv else "5"
    path = OUT / ("beats.csv" if rnd == "5" else f"beats{rnd}.csv")
    done = set(pd.read_csv(path).recording) if path.exists() else set()
    for folder, role in [(f, "select") for f in SELECT] + [(f, "confirm") for f in CONFIRM]:
        if folder.name in done:
            continue
        t = time.time()
        D = {"5": run_recording, "6": run_recording6, "7": run_recording7}[rnd](folder, role)
        D.to_csv(path, mode="a", header=not path.exists(), index=False)
        print(f"{folder.name} ({role}): {D.t0.nunique()} windows, {time.time() - t:.0f} s", flush=True)
    D = pd.read_csv(path)
    per = D.groupby(["method", "role", "recording"])[["f1", "jitter_ms", "usable", "consistency"]].mean().reset_index()
    S = per.groupby(["method", "role"])[["f1", "jitter_ms", "usable", "consistency"]].mean().unstack()
    S.to_csv(OUT / ("beats_summary.csv" if rnd == "5" else f"beats{rnd}_summary.csv"))
    pd.set_option("display.width", 200)
    print(S.round(3).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
