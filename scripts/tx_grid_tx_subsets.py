"""In the 2TX and 3TX recordings of the grid: heart metrics from all channels against the channels of one TX, same recording.

    python scripts/tx_grid_tx_subsets.py [recordings/datarec] [--out results/tx_grid]

The loops are averaged on the raw ADC before the range FFT (the FFT is linear), so a recording takes seconds. Frames with
lost packets are bridged as in tx_grid_analysis.py. For `all`, and for each TX alone: heart rate, confidence and spread
of the project's tracker, correlation of each beat with the mean beat (beats placed with the rate of `all`), the
autocorrelation peak of the heart band.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from radarpipe.dsp import heart_rate, slowtime  # noqa: E402
from radarpipe.dsp.spectral import range_fft  # noqa: E402
from radarpipe.io.recording import ADC_FILE, Recording, decode_complex_2lane  # noqa: E402
from tx_grid_analysis import ZERO_RUN, bridge, wanted  # noqa: E402
from tx_test_extra import beats  # noqa: E402


def analyse(folder: Path) -> dict:
    rec = Recording.load(folder)
    cfg = rec.config
    fs, lam = cfg.frame_rate_hz, cfg.wavelength_m
    L, T, R = cfg.num_loops, len(cfg.tx_order), cfg.num_rx
    lo, hi = cfg.bin_gate(0.30, 0.70)
    keep = hi + 4
    per_frame = cfg.bytes_per_frame // 2
    chunk = max(20, 6000 // cfg.chirps_per_frame)
    M, bad = [], []
    with (folder / ADC_FILE).open("rb") as fh:
        for first in range(int(2 * fs), rec.num_frames, chunk):
            fh.seek(first * cfg.bytes_per_frame)
            raw = np.fromfile(fh, dtype="<i2", count=min(chunk, rec.num_frames - first) * per_frame)
            n = len(raw) // per_frame
            if not n:
                break
            raw = raw[:n * per_frame]
            bad.append((raw.reshape(n, -1, ZERO_RUN) == 0).all(-1).any(-1))
            cube = decode_complex_2lane(raw, cfg.sample_swap == 1).reshape(n, L, T, R, cfg.num_samples).mean(1)
            M.append(range_fft(cube, keep).astype(np.complex64).reshape(n, T * R, keep))
    M, bad = np.concatenate(M), np.concatenate(bad)
    move = (np.abs(M[~bad] - M[~bad].mean(0)) ** 2).mean((0, 1))
    k = lo + int(np.argmax(move[lo:hi + 1]))
    b0, b1 = heart_rate.body_bins(k, keep)
    body = bridge(M[:, :, b0:b1], bad)
    out = {"folder": folder.name, "tx": T, "loops": L, "sets": {}}
    sets = {"all": slice(0, T * R)}
    sets.update({f"TX{tx}": slice(t * R, (t + 1) * R) for t, tx in enumerate(cfg.tx_order)})
    bpm_all = None
    for name, sl in sets.items():
        est = heart_rate.estimate(body[:, sl], fs, lam, band=heart_rate.RESTING_BAND_HZ)
        bpm_all = bpm_all or est.bpm
        d = slowtime.site_signal(body[:, sl, k - b0], lam)[3] * 1e3
        b = beats(d, fs, bpm_all)
        out["sets"][name] = {"bpm": est.bpm, "confidence": est.confidence, "path_sd_bpm": float(np.std(est.path_bpm)),
                             "r_median": b["r_median"], "share_r_gt_0.7": b["share_r_gt_0.7"], "acf_peak": b["acf_peak"]}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", nargs="?", default=str(ROOT / "recordings" / "datarec"))
    ap.add_argument("--out", default=str(ROOT / "results" / "tx_grid"))
    a = ap.parse_args()
    results = []
    for folder in sorted(Path(a.root).glob("**/*2026[0-9][0-9][0-9][0-9]_[0-9][0-9][0-9][0-9][0-9][0-9]*")):
        if not wanted(folder) or "1TX" in folder.name:
            continue
        print("analysing", folder.name, flush=True)
        results.append(analyse(folder))
    (Path(a.out) / "tx_subsets.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(len(results), "recordings")


if __name__ == "__main__":
    main()
