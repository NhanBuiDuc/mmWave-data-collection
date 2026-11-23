"""Checks behind the radar-vs-Polar-H10 heart-rate tables, one recording at a time (facts, no tuning).

    python scripts/verify_hr.py <recording>     -> prints, and writes <recording>/verify_hr.json

1 ADC / IQ:      file size against the cfg's frame size; range profile: chest peak and its mirror bin (N - k);
                 a wrong I/Q order moves the energy to the mirror (seen 2026-09-28: ~25 dB).
2 frame rate:    frame period on the PC clock (h10/sync.json, frame_clock.csv) against the cfg; HR scales with it.
3 lost data:     bytes missing (meta.json), frames without a clock stamp, longest gap between stamps.
4 range bin:     chest bin per window and how often it changes (hr_vs_h10*.json).
5 channels:      peak method, band 0.8-2 Hz, 60 s windows every 60 s: each of the 12 virtual channels alone
                 against the principal-vector combination.
9 window length: tracked, band 0.8-2 Hz, windows of 20 / 30 / 60 s every 10 s.
10 tracker:      the windows off by more than 5 bpm (band 0.8-2 Hz): radar / belt ratio (1/2, 2/3, 3/2, 2 = harmonics).
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import hr_vs_h10 as H  # noqa: E402
from radarpipe.dsp import heart_rate, slowtime  # noqa: E402
from radarpipe.io.recording import ADC_FILE, Recording  # noqa: E402
from radarpipe.live.stream import Frame  # noqa: E402
from radarpipe.pose.estimate import responses  # noqa: E402

BAND = (0.8, 2.0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("recording", type=Path)
    ap.add_argument("--drop-last", type=float, default=0.0)
    args = ap.parse_args()
    rec = Recording.load(args.recording)
    cfg, folder = rec.config, rec.path
    out = {"recording": folder.name}

    # 1 ADC / IQ
    size = (folder / ADC_FILE).stat().st_size
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    with (folder / ADC_FILE).open("rb") as f:
        frames = [Frame(k, f.read(cfg.bytes_per_frame), 0) for k in range(400)]
    full = responses(frames, cfg)                                         # all range bins
    profile = (np.abs(full) ** 2).mean((0, 1))
    lo, hi = cfg.range_bin(0.3), cfg.range_bin(0.8)
    k = lo + int(np.argmax(profile[lo:hi + 1]))
    n = cfg.num_range_bins
    out["adc"] = {"file_bytes": size, "bytes_per_frame": cfg.bytes_per_frame, "whole_frames": size % cfg.bytes_per_frame == 0,
                  "frames_in_file": size // cfg.bytes_per_frame, "frames_meta": meta.get("frames_complete", meta.get("frames")),
                  "chest_peak_m": round(k * cfg.range_resolution_m, 3),
                  "peak_over_mirror_db": round(float(10 * np.log10(profile[k] / profile[n - k])), 1)}

    # 2 frame rate, 3 lost data
    clock = meta.get("frame_clock", {})
    period = clock.get("period_on_pc_clock_s")
    rows = [r for r in csv.reader((folder / "frame_clock.csv").open()) if r and r[0].isdigit()]
    frame_no = np.array([int(r[0]) for r in rows])
    missing = np.array([int(r[2]) for r in rows])
    out["timing"] = {"period_cfg_s": 1 / cfg.frame_rate_hz, "period_pc_s": period,
                     "rate_error_ppm": None if period is None else round((period * cfg.frame_rate_hz - 1) * 1e6, 1),
                     "hr_error_at_75_bpm": None if period is None else round(75 * (period * cfg.frame_rate_hz - 1), 5),
                     "arrival_delay_us": clock.get("delay_above_smallest_us"),
                     "frames_stamped": int(len(rows)), "frame_number_jumps": int(np.sum(np.diff(frame_no) != 1))}
    out["lost"] = {**{k: meta.get(k) for k in ("bytes_missing", "loss_percent", "frames_damaged", "frames_skipped")},
                   "frames_with_missing_bytes": int(np.sum(missing > 0))}

    # 4 range bin and 10 tracker failures, from the tables' files
    f = folder / "hr_vs_h10_filtered.json"
    j = json.loads((f if f.exists() else folder / "hr_vs_h10.json").read_text(encoding="utf-8"))
    ws = j["windows"]
    bins = [w["chest_bin"] for w in ws]
    out["range_bin"] = {"bins_used": sorted(set(bins)), "changes_between_windows": int(np.sum(np.diff(bins) != 0))}
    bad = [(w["start_s"], w["tracked_0.8-2Hz"], w["belt_hr_bpm"]) for w in ws if abs(w["tracked_0.8-2Hz"] - w["belt_hr_bpm"]) > 5]
    out["tracker_failures"] = [{"start_s": s, "radar": r, "belt": round(b, 1), "ratio": round(r / b, 2)} for s, r, b in bad]

    # 5 channels and 9 window length
    x, fs, _ = H.load(rec)
    t_belt, hr_belt, _ = H.belt(folder)
    end = len(x) / fs - args.drop_last
    blo, bhi = cfg.range_bin(H.CHEST_M[0]), cfg.range_bin(H.CHEST_M[1])
    single, combined = [[] for _ in range(x.shape[1])], []
    for s0 in np.arange(0, end - 60 + 1e-9, 60.0):
        w = x[int(s0 * fs):int((s0 + 60) * fs)]
        b = blo + int(np.argmax(slowtime.moving_power(w[:, :, blo:bhi + 1])))
        belt = hr_belt[(t_belt >= s0) & (t_belt < s0 + 60)].mean()
        _, _, _, d, _ = slowtime.site_signal(w[:, :, b], cfg.wavelength_m)
        combined.append(abs(H.peak_bpm(d, fs, BAND) - belt))
        for c in range(x.shape[1]):
            z = w[:, c, b]
            centre, _ = slowtime.circle_fit(z)
            single[c].append(abs(H.peak_bpm(slowtime.displacement_mm(z, cfg.wavelength_m, centre), fs, BAND) - belt))
    out["channels_peak_0.8-2Hz_mae"] = {"combined": round(float(np.mean(combined)), 1),
                                         "single": [round(float(np.mean(e)), 1) for e in single]}
    lengths = {}
    for win in (20.0, 30.0, 60.0):
        e = []
        for s0 in np.arange(0, end - win + 1e-9, 10.0):
            w = x[int(s0 * fs):int((s0 + win) * fs)]
            b = blo + int(np.argmax(slowtime.moving_power(w[:, :, blo:bhi + 1])))
            l0, l1 = heart_rate.body_bins(b, w.shape[2])
            est = heart_rate.estimate(w[:, :, l0:l1], fs, cfg.wavelength_m, band=BAND)
            inside = (t_belt >= s0) & (t_belt < s0 + win)
            if est is not None and inside.any():
                e.append(est.bpm - hr_belt[inside].mean())
        e = np.array(e)
        lengths[f"{win:g}s"] = {"windows": len(e), "mae": round(float(np.mean(np.abs(e))), 1),
                                "rmse": round(float(np.sqrt(np.mean(e ** 2))), 1), "within_5": int(np.sum(np.abs(e) <= 5))}
    out["window_length_tracked_0.8-2Hz"] = lengths
    (folder / "verify_hr.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
