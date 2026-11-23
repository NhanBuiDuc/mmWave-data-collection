"""Radar heart rate per 60 s against the Polar H10 belt of the same Data Recorder recording.

    python scripts/hr_vs_h10.py <recording> [--band 1.5 3.0] [--band 0.8 3.0] [--window 60] [--step 60]

Radar: range FFT of every frame (loops averaged), slow time averaged down to 25 Hz, the chest bin = the bin of
largest moving power within 0.3-0.8 m in that window; its 12 channels combined by the principal vector, I/Q
circle taken off, unwrapped phase -> displacement. Two rates per window and band:
  peak    the strongest frequency of the band-passed displacement (zero-padded Hann spectrum)
  tracked dsp/heart_rate.estimate (velocity spectra of every channel of the chest bins, Viterbi), median rate
Belt: h10/hr.csv, the packets whose beats fall in the window (arrival - 2.3 s report delay), mean of h10_hr_bpm,
and the beats counted from the RR intervals (60 / mean RR).
Errors: radar - belt per window; MSE, RMSE, MAE (bpm). Writes <recording>/hr_vs_h10.json.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import signal

from radarpipe.dsp import heart_rate, slowtime
from radarpipe.dsp.filters import bandpass
from radarpipe.io.recording import ADC_FILE, Recording
from radarpipe.live.stream import Frame
from radarpipe.pose.estimate import responses

WORK_FS = 25.0
CHEST_M = (0.30, 0.80)
REPORT_DELAY_S = 2.3


def load(rec: Recording, far_m: float = 1.0) -> tuple[np.ndarray, float, int]:
    """[t, ch, bin] at WORK_FS for bins 0 .. far_m."""
    cfg = rec.config
    step = int(round(cfg.frame_rate_hz / WORK_FS))
    hi = cfg.range_bin(far_m) + 1
    out = []
    chunk = step * 250
    with (rec.path / ADC_FILE).open("rb") as f:
        for start in range(0, rec.num_frames - step + 1, chunk):
            count = min(chunk, rec.num_frames - start) // step * step
            frames = [Frame(start + k, f.read(cfg.bytes_per_frame), 0) for k in range(count)]
            x = responses(frames, cfg)[:, :, :hi]
            out.append(x.reshape(count // step, step, *x.shape[1:]).mean(1))
            f.seek((start + chunk) * cfg.bytes_per_frame)
    return np.concatenate(out), cfg.frame_rate_hz / step, step


def belt(folder: Path):
    rows = list(csv.DictReader((folder / "h10" / "hr.csv").open(encoding="utf-8")))
    t = np.array([float(r["radar_t_s"]) for r in rows]) - REPORT_DELAY_S
    hr = np.array([float(r["h10_hr_bpm"]) for r in rows])
    rr = [[float(v) for v in r["h10_rr_ms"].split()] for r in rows]
    return t, hr, rr


def peak_bpm(d: np.ndarray, fs: float, band) -> float:
    x = bandpass(signal.detrend(d), fs, band)
    n = 1 << int(np.ceil(np.log2(16 * len(x))))
    p = np.abs(np.fft.rfft(x * np.hanning(len(x)), n)) ** 2
    f = np.fft.rfftfreq(n, 1 / fs)
    inside = (f >= band[0]) & (f <= band[1])
    return float(60 * f[inside][np.argmax(p[inside])])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("recording", type=Path)
    ap.add_argument("--band", type=float, nargs=2, action="append", help="Hz; default 1.5 3.0 and 0.8 3.0")
    ap.add_argument("--window", type=float, default=60.0)
    ap.add_argument("--step", type=float, default=60.0)
    ap.add_argument("--drop-last", type=float, default=0.0, help="leave out windows reaching into the last N s")
    ap.add_argument("--min-belt-hr", type=float, default=None,
                    help="leave out windows holding a belt packet below this heart rate (bpm)")
    args = ap.parse_args()
    bands = [tuple(b) for b in (args.band or [(1.5, 3.0), (0.8, 3.0)])]
    rec = Recording.load(args.recording)
    cfg = rec.config
    x, fs, _ = load(rec)
    res = cfg.range_resolution_m
    t_belt, hr_belt, rr_belt = belt(rec.path)
    lo, hi = cfg.range_bin(CHEST_M[0]), cfg.range_bin(CHEST_M[1])
    windows = []
    n_win = int(args.window * fs)
    dropped = []
    for s0 in np.arange(0, len(x) / fs - args.window + 1e-9, args.step):
        inside = (t_belt >= s0) & (t_belt < s0 + args.window)
        if s0 + args.window > len(x) / fs - args.drop_last + 1e-9:
            dropped.append({"start_s": float(s0), "why": f"reaches into the last {args.drop_last:g} s"})
            continue
        if args.min_belt_hr is not None and inside.any() and hr_belt[inside].min() < args.min_belt_hr:
            dropped.append({"start_s": float(s0), "why": f"belt {hr_belt[inside].min():g} bpm < {args.min_belt_hr:g}"})
            continue
        a = int(s0 * fs)
        w = x[a:a + n_win]
        move = slowtime.moving_power(w[:, :, lo:hi + 1])
        b = lo + int(np.argmax(move))
        _, _, _, disp_mm, _ = slowtime.site_signal(w[:, :, b], cfg.wavelength_m)
        rr = [v for k in np.flatnonzero(inside) for v in rr_belt[k]]
        row = {"start_s": float(s0), "chest_bin": b, "chest_m": round(b * res, 3),
               "belt_hr_bpm": float(hr_belt[inside].mean()) if inside.any() else None,
               "belt_rr_bpm": float(60000 / np.mean(rr)) if rr else None, "belt_packets": int(inside.sum())}
        lo_b, hi_b = heart_rate.body_bins(b, w.shape[2])
        for band in bands:
            key = f"{band[0]:g}-{band[1]:g}Hz"
            row[f"peak_{key}"] = peak_bpm(disp_mm, fs, band)
            est = heart_rate.estimate(w[:, :, lo_b:hi_b], fs, cfg.wavelength_m, band=band)
            row[f"tracked_{key}"] = None if est is None else est.bpm
        windows.append(row)
    summary = {}
    for band in bands:
        key = f"{band[0]:g}-{band[1]:g}Hz"
        for method in ("peak", "tracked"):
            pairs = [(r[f"{method}_{key}"], r["belt_hr_bpm"]) for r in windows
                     if r[f"{method}_{key}"] is not None and r["belt_hr_bpm"] is not None]
            e = np.array([p - q for p, q in pairs])
            summary[f"{method}_{key}"] = {"windows": len(e), "mse": float(np.mean(e ** 2)), "rmse": float(np.sqrt(np.mean(e ** 2))),
                                          "mae": float(np.mean(np.abs(e))), "mean_error": float(e.mean())}
    out = {"recording": rec.path.name, "window_s": args.window, "step_s": args.step, "work_fs": fs,
           "belt": "Polar H10 h10_hr_bpm, packets shifted back 2.3 s (report delay)", "windows": windows,
           "dropped": dropped, "drop_last_s": args.drop_last, "min_belt_hr": args.min_belt_hr, "summary": summary}
    name = "hr_vs_h10_filtered.json" if dropped else "hr_vs_h10.json"
    (rec.path / name).write_text(json.dumps(out, indent=1), encoding="utf-8")
    for d in dropped:
        print(f"left out: window at {d['start_s']:.0f} s ({d['why']})")
    keys = [k for k in windows[0] if k.startswith(("peak", "tracked"))]
    print("start  chest   belt_HR belt_RR  " + "  ".join(f"{k:>18s}" for k in keys))
    for r in windows:
        print(f"{r['start_s']:5.0f}  {r['chest_m']:.3f}  {r['belt_hr_bpm'] or float('nan'):6.1f}  {r['belt_rr_bpm'] or float('nan'):6.1f}  "
              + "  ".join(f"{(r[k] if r[k] is not None else float('nan')):18.1f}" for k in keys))
    for k, v in summary.items():
        print(f"{k:22s} n={v['windows']:3d}  MSE {v['mse']:8.1f}  RMSE {v['rmse']:6.1f}  MAE {v['mae']:6.1f}  mean error {v['mean_error']:+6.1f} bpm")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
