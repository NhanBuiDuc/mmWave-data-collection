"""Heart-rate accuracy of the vital-sign code on a public 60 GHz data set with an ECG reference.

    python scripts/bench_vitals_public.py D:/mmwave_blood_pressure/datasets/zenodo_vitals/db_records.zip

Every estimator in ESTIMATORS gets the same windows; a change to the vital-sign code is kept
only when it lowers the error here. Reported per posture / state: mean absolute error (/min),
share of windows within 5 /min of the ECG, number of windows.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from radarpipe.dsp import heart_rate, slowtime, vitals
from radarpipe.io import public_data

WINDOW_S, STEP_S = 20.0, 10.0


def chest_bin(channels: np.ndarray, first: int = 1) -> int:
    """Range bin with the largest moving power (bin 0 is the radar's own leakage)."""
    return first + int(np.argmax(slowtime.moving_power(channels)[first:]))


CONTEXT_S = 40.0            # the live engine's history


def single_spectrum(channels: np.ndarray, start: int, stop: int, b: int, fs: float, wavelength_m: float) -> float:
    """Until 0.3.5: eigen-combining, circle fit, band-pass, largest peak of one spectrum."""
    disp = slowtime.site_signal(channels[start:stop, :, b], wavelength_m)[3]
    return vitals.breathing_and_heart(disp, fs).heart.bpm


def tracked(channels: np.ndarray, start: int, stop: int, b: int, fs: float, wavelength_m: float) -> float:
    """radarpipe.dsp.heart_rate on the same 20 s window."""
    lo, hi = heart_rate.body_bins(b, channels.shape[2])
    return heart_rate.estimate(channels[start:stop, :, lo:hi], fs, wavelength_m).bpm


def tracked_with_history(channels: np.ndarray, start: int, stop: int, b: int, fs: float, wavelength_m: float) -> float:
    """As the live view runs it: tracked over up to CONTEXT_S of past data (nothing after
    `stop`), reported for the same 20 s window."""
    first = max(0, stop - int(CONTEXT_S * fs))
    lo, hi = heart_rate.body_bins(b, channels.shape[2])
    return heart_rate.estimate(channels[first:stop, :, lo:hi], fs, wavelength_m, report_s=(stop - start) / fs).bpm


def tracked_resting_band(channels: np.ndarray, start: int, stop: int, b: int, fs: float, wavelength_m: float) -> float:
    """What the live view runs: 40 s history and the resting band (48-120 /min). After exercise
    the true rate can lie above that band."""
    first = max(0, stop - int(CONTEXT_S * fs))
    lo, hi = heart_rate.body_bins(b, channels.shape[2])
    return heart_rate.estimate(channels[first:stop, :, lo:hi], fs, wavelength_m, report_s=(stop - start) / fs,
                               band=heart_rate.RESTING_BAND_HZ).bpm


ESTIMATORS = {"single spectrum": single_spectrum, "tracked": tracked, "tracked, 40 s history": tracked_with_history,
              "live (history, 48-120)": tracked_resting_band}


def run(archive: Path, subjects: int | None, estimators: dict, skip: int = 0) -> dict:
    rows = []
    for rec in public_data.zenodo_vitals(archive, subjects, skip):
        beats = public_data.ecg_beats_s(rec.ecg_mv, rec.ecg_fs) + rec.ecg_offset_s
        b = chest_bin(rec.channels)
        n, step = int(WINDOW_S * rec.fs), int(STEP_S * rec.fs)
        for start in range(0, len(rec.channels) - n + 1, step):
            truth = public_data.heart_rate_bpm(beats, start / rec.fs, (start + n) / rec.fs)
            if not np.isfinite(truth):
                continue
            rows.append({"subject": rec.subject, "group": f"{rec.posture} / {rec.state}", "truth": truth,
                         **{name: float(fn(rec.channels, start, start + n, b, rec.fs, rec.wavelength_m))
                            for name, fn in estimators.items()}})
    out = {}
    for group in sorted({r["group"] for r in rows}) + ["all"]:
        part = [r for r in rows if group in ("all", r["group"])]
        truth = np.array([r["truth"] for r in part])
        out[group] = {"windows": len(part), "subjects": len({r["subject"] for r in part}),
                      "truth_bpm_median": float(np.median(truth))}
        for name in estimators:
            err = np.abs(np.array([r[name] for r in part]) - truth)
            out[group][name] = {"mae_bpm": float(err.mean()), "median_bpm": float(np.median(err)),
                                "within_5_bpm": float((err <= 5).mean())}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("archive", type=Path)
    ap.add_argument("--subjects", type=int, help="N participants only")
    ap.add_argument("--skip", type=int, default=0, help="leave out the first N participants "
                                                        "(the first 55 were used to choose the method)")
    ap.add_argument("--out", type=Path, help="write the table as JSON")
    args = ap.parse_args()
    result = run(args.archive, args.subjects, ESTIMATORS, args.skip)
    for group, r in result.items():
        print(f"{group:<24} {r['windows']:>5} windows, {r['subjects']:>3} subjects, ECG median {r['truth_bpm_median']:.0f} /min")
        for name in ESTIMATORS:
            print(f"    {name:<22} MAE {r[name]['mae_bpm']:5.1f} /min   median error {r[name]['median_bpm']:4.1f}"
                  f"   within 5 /min: {r[name]['within_5_bpm']:.0%}")
    if args.out:
        args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
