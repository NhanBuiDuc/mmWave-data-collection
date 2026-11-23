"""How stable the chest signal is, per channel, in the stretches taken as sitting still.

    python scripts/chest_stability.py [results/verify_capture]

Uses <person>_slow.npz (25 Hz, 12 channels, range bins) and <person>.json (chest bin per 10 s) of verify_capture.py.

Definitions
- Still: whole recording; Minh 0-240 s (his last 60 s were noted as moving). Nothing chosen with the Polar H10.
- Bin: the chest bin of each 10 s block (verify_capture, largest moving power within 0.3-0.8 m). Everything is
  measured inside a block, so a change of bin between blocks is never counted as a jump.
- Per block and channel the I/Q circle is fitted (slowtime.circle_fit) and taken off: z' = z - centre.
- Phase step: |angle(z'[n] conj(z'[n-1]))|, the wrapped difference between neighbouring 40 ms samples, so a 2 pi
  wrap never counts; anomalous when > P.
- Amplitude drop: |z'[n]| < A x median |z'| of the block (the phase is ill-defined near the centre).
- A sample of a channel is bad if it has an amplitude drop or a phase step on either side; stable otherwise.
- An event: consecutive bad samples of one channel (gaps of 1 sample joined). Simultaneity: per sample, how many of
  the 12 channels are bad.
Survey thresholds (no external source): A = 0.1 (-20 dB), P = pi/2 per 40 ms (a 15 mm/s radial speed); the grid
A in {0.05, 0.1, 0.2} x P in {pi/4, pi/2, 3 pi/4} shows how much the answers depend on them.
"""
import json
import sys
from pathlib import Path

import numpy as np

from radarpipe.dsp import slowtime

STILL_UNTIL = {"Minh": 240.0}
BLOCK_S = 10.0


def bad_mask(x, fs, bins, a_thr, p_thr):
    """[t, ch] bool, per 10 s block at that block's chest bin."""
    n, ch = x.shape[0], x.shape[1]
    block = int(BLOCK_S * fs)
    bad = np.zeros((n, ch), bool)
    for k, b in enumerate(bins):
        s = slice(k * block, min((k + 1) * block, n))
        for c in range(ch):
            z = x[s, c, b].astype(np.complex128)
            centre, _ = slowtime.circle_fit(z)
            zc = z - centre
            r = np.abs(zc)
            low = r < a_thr * np.median(r)
            step = np.abs(np.angle(zc[1:] * np.conj(zc[:-1]))) > p_thr
            jump = np.zeros(len(z), bool)
            jump[1:] |= step
            jump[:-1] |= step
            bad[s, c] = low | jump
    return bad


def events(col):
    """(start, length) of runs of True, gaps of one sample joined."""
    v = col.copy()
    v[1:-1] |= col[:-2] & col[2:]
    d = np.diff(np.r_[0, v.astype(int), 0])
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return list(zip(starts, ends - starts))


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results/verify_capture")
    out = {}
    for f in sorted(root.glob("*_slow.npz")):
        person = f.name.removesuffix("_slow.npz")
        d = np.load(f)
        x, fs = d["x"], float(d["fs"])
        bins = json.loads((root / f"{person}.json").read_text(encoding="utf-8"))["q2"]["chest_bin_per_10s"]
        n_still = int(STILL_UNTIL.get(person, x.shape[0] / fs) * fs)
        n_blocks = min(len(bins), int(np.ceil(n_still / (BLOCK_S * fs))))
        x = x[:min(n_still, n_blocks * int(BLOCK_S * fs))]
        grid = {}
        for a in (0.05, 0.1, 0.2):
            for p in (np.pi / 4, np.pi / 2, 3 * np.pi / 4):
                bad = bad_mask(x, fs, bins[:n_blocks], a, p)
                nbad = bad.sum(1)
                grid[f"A{a:g}_P{p / np.pi:.2f}pi"] = {
                    "stable_percent_per_channel_median": round(float(100 * np.median(1 - bad.mean(0))), 1),
                    "stable_percent_per_channel_min_max": [round(float(100 * (1 - bad.mean(0)).max()), 1) if False else
                                                           round(float(100 * (1 - bad.mean(0)).min()), 1),
                                                           round(float(100 * (1 - bad.mean(0)).max()), 1)],
                    "time_all_12_stable_percent": round(float(100 * np.mean(nbad == 0)), 1),
                    "time_all_12_bad_percent": round(float(100 * np.mean(nbad == 12)), 2),
                    "time_at_least_6_stable_percent": round(float(100 * np.mean(nbad <= 6)), 1),
                    "bad_samples_with_another_channel_stable_percent":
                        round(float(100 * (bad & (nbad < 12)[:, None]).sum() / max(bad.sum(), 1)), 1)}
                if abs(a - 0.1) < 1e-9 and abs(p - np.pi / 2) < 1e-9:
                    lengths, widths = [], []
                    for c in range(x.shape[1]):
                        for s0, ln in events(bad[:, c]):
                            lengths.append(ln / fs)
                            widths.append(int(nbad[s0:s0 + ln].max()))
                    lengths, widths = np.array(lengths), np.array(widths)
                    union = events(nbad > 0)
                    grid["events"] = {
                        "per_channel_events": int(len(lengths)),
                        "duration_s_median_p90_max": [round(float(np.median(lengths)), 2), round(float(np.percentile(lengths, 90)), 2),
                                                      round(float(lengths.max()), 2)],
                        "channels_bad_at_once_during_an_event_median_p90": [int(np.median(widths)), int(np.percentile(widths, 90))],
                        "events_reaching_all_12": int(np.sum(widths == 12)),
                        "any_channel_bad_stretches": len(union),
                        "longest_any_channel_bad_s": round(float(max(ln for _, ln in union) / fs), 2) if union else 0.0,
                        "longest_all_12_bad_s": round(float(max((ln for _, ln in events(nbad == 12)), default=0) / fs), 2)}
        out[person] = {"still_s": round(x.shape[0] / fs, 1), **grid}
        g = grid["A0.1_P0.50pi"]
        e = grid["events"]
        print(f"{person:6s} still {x.shape[0] / fs:5.0f} s | stable per channel median {g['stable_percent_per_channel_median']} % "
              f"(min-max {g['stable_percent_per_channel_min_max']}) | all 12 stable {g['time_all_12_stable_percent']} % | "
              f">=6 stable {g['time_at_least_6_stable_percent']} % | all 12 bad {g['time_all_12_bad_percent']} % | "
              f"bad with another stable {g['bad_samples_with_another_channel_stable_percent']} %")
        print(f"        events {e['per_channel_events']}, duration s median/p90/max {e['duration_s_median_p90_max']}, "
              f"channels bad at once median/p90 {e['channels_bad_at_once_during_an_event_median_p90']}, reaching 12: "
              f"{e['events_reaching_all_12']}, longest all-12 bad {e['longest_all_12_bad_s']} s")
        rng = [v["stable_percent_per_channel_median"] for k, v in grid.items() if k != "events"]
        rng12 = [v["time_all_12_bad_percent"] for k, v in grid.items() if k != "events"]
        rngo = [v["bad_samples_with_another_channel_stable_percent"] for k, v in grid.items() if k != "events"]
        print(f"        over the 9 thresholds: stable per channel {min(rng)}-{max(rng)} %, all 12 bad {min(rng12)}-{max(rng12)} %, "
              f"bad with another stable {min(rngo)}-{max(rngo)} %")
    (root / "chest_stability.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
