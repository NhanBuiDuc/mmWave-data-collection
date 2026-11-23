"""Do the channels of one array see the same chest motion? Single-channel displacement against single-channel displacement.

    python scripts/tx_test_channels.py [recordings/datarec] [--out results/tx_test]

For every recording of tx_test_analysis.py: the displacement of each TX x RX channel alone (loop mean, chest bin), then the rms
of the difference of two channels in the heart band (0.8-3 Hz) and in the breathing band (0.1-0.5 Hz), for channels that
differ in RX only (same TX) and for channels that differ in TX (3TX only), against the heart-band rms of the displacement
of all channels together. Also: per-channel rms in the heart band, and how much of it is breathing leaking into the band
(rms of the breathing band).
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from radarpipe.dsp import slowtime  # noqa: E402
from radarpipe.dsp.filters import bandpass  # noqa: E402
from radarpipe.dsp.spectral import range_fft, split_tx  # noqa: E402
from radarpipe.io.recording import Recording  # noqa: E402


def analyse(folder: Path) -> dict:
    rec = Recording.load(folder)
    cfg = rec.config
    fs, T, R = cfg.frame_rate_hz, len(cfg.tx_order), cfg.num_rx
    nb = int(cfg.range_bin(0.8)) + 1
    lo, hi = cfg.bin_gate(0.3, 0.7)
    M = []
    for first in range(int(2 * fs), rec.num_frames, 250):
        x = range_fft(split_tx(rec.cube(slice(first, min(first + 250, rec.num_frames))), cfg.chirps_per_loop), nb).astype(np.complex64)
        M.append(x.mean(1).reshape(x.shape[0], -1, nb))
    M = np.concatenate(M)
    mv = (np.abs(M - M.mean(0)) ** 2).mean((0, 1))
    k = lo + int(np.argmax(mv[lo:hi + 1]))
    Mk = M[:, :, k]
    d_full = slowtime.site_signal(Mk, cfg.wavelength_m)[3] * 1e3
    rms = lambda y, b: float(np.sqrt(np.mean(bandpass(y, fs, b) ** 2)))
    hb, br = (0.8, 3.0), (0.1, 0.5)
    ds = [slowtime.site_signal(Mk[:, [c]], cfg.wavelength_m)[3] * 1e3 for c in range(T * R)]
    same, cross = [], []
    for i in range(T * R):
        for j in range(i + 1, T * R):
            (same if i // R == j // R else cross).append((rms(ds[i] - ds[j], hb), rms(ds[i] - ds[j], br)))
    out = {"folder": folder.name, "config": f"{T}TX", "full_hb_um": rms(d_full, hb), "full_breath_um": rms(d_full, br),
           "channel_hb_um": [rms(d, hb) for d in ds], "same_tx_pair_hb_um": float(np.mean([a for a, _ in same])),
           "same_tx_pair_breath_um": float(np.mean([b for _, b in same]))}
    if cross:
        out["cross_tx_pair_hb_um"] = float(np.mean([a for a, _ in cross]))
        out["cross_tx_pair_breath_um"] = float(np.mean([b for _, b in cross]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", nargs="?", default=str(ROOT / "recordings" / "datarec"))
    ap.add_argument("--out", default=str(ROOT / "results" / "tx_test"))
    a = ap.parse_args()
    out = Path(a.out)
    results = []
    for folder in sorted(Path(a.root).glob("**/*2026[0-9][0-9][0-9][0-9]_[0-9][0-9][0-9][0-9][0-9][0-9]*")):
        if not (folder / "meta.json").exists() or folder.name < "20261009_160000":
            continue
        if not (folder.name.endswith("_base_line") or "TX_test_1TX" in folder.name):
            continue
        print("analysing", folder.name, flush=True)
        results.append(analyse(folder))
    (out / "channels.json").write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
