"""3TX x 4RX x 4 loops (base_line) against 1TX x 4RX x 12 loops (TX_test_1TX_12loops), from Data Recorder folders.

    python scripts/tx_test_analysis.py [recordings/datarec] [--out results/tx_test]

Same profile, 12 chirps and 48 KB per frame in both, so what differs is which TX fires, the time between chirps of
one TX (210 us against 70 us) and the number of virtual antennas (12 against 4). Per recording:
  chest         bin of largest moving power inside 0.30-0.70 m; range, IF, SNR per chirp (receiver noise = loop differences)
  per TX        the same SNR for each TX alone (TX1 of the 3TX recordings is the like-for-like partner of the 1TX one)
  displacement  chest displacement (all channels combined by site_signal), rms in 0.8-10 Hz, breathing and heart peaks
  fixed object  the strongest fixed reflector at 2.00-2.14 m (the object at 207 cm), through the same processing: nothing moves there, so its
                displacement is what the radar itself adds (noise, phase noise, vibration of the board)
  direction     azimuth / elevation of the chest every 2 s (dsp/angle, calibration of recordings/datarec/angle_zero.json)
                and their spread over the recording
  loss          bytes missing from meta.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy import signal as sps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from radarpipe import calibration  # noqa: E402
from radarpipe.datarec.process import Analyzer  # noqa: E402
from radarpipe.dsp import slowtime  # noqa: E402
from radarpipe.dsp.filters import bandpass  # noqa: E402
from radarpipe.dsp.spectral import interpolate_peak, range_fft, split_tx  # noqa: E402
from radarpipe.io.recording import Recording  # noqa: E402
from radarpipe.live.stream import Frame  # noqa: E402

GATE_M, FIXED_M, MAX_M, SKIP_S, CHUNK = (0.30, 0.70), (2.00, 2.14), 2.4, 2.0, 250
BAND_HZ = (0.8, 10.0)


def db(x):
    return 10 * np.log10(np.maximum(x, 1e-30))


def analyse(folder: Path) -> dict:
    rec = Recording.load(folder)
    cfg = rec.config
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    fs = cfg.frame_rate_hz
    nb = int(cfg.range_bin(MAX_M)) + 1
    lo, hi = cfg.bin_gate(*GATE_M)
    f_lo, f_hi = cfg.bin_gate(*FIXED_M)
    txs = list(cfg.tx_order)
    pw = np.zeros((len(txs), nb)); n_pw = 0
    ns = np.zeros((len(txs), nb)); n_ns = 0
    chan = []
    for first in range(int(SKIP_S * fs), rec.num_frames, CHUNK):
        x = range_fft(split_tx(rec.cube(slice(first, min(first + CHUNK, rec.num_frames))), cfg.chirps_per_loop), nb)
        x = x.astype(np.complex64)                                       # [frame, loop, tx, rx, bin]
        p = np.abs(x) ** 2
        pw += p.sum((0, 1, 3)); n_pw += x.shape[0] * x.shape[1] * x.shape[3]
        d = np.abs(x[:, 1:] - x[:, :-1]) ** 2 / 2
        ns += d.sum((0, 1, 3)); n_ns += d.shape[0] * d.shape[1] * d.shape[3]
        chan.append(x.mean(1).reshape(x.shape[0], -1, nb))
    pw /= n_pw; ns /= n_ns
    chan = np.concatenate(chan)                                          # [frame, tx*rx, bin]
    move = (np.abs(chan - chan.mean(0)) ** 2).mean((0, 1))
    k = lo + int(np.argmax(move[lo:hi + 1]))
    fine = interpolate_peak(np.log(move + 1e-30), k)
    pw_all, ns_all = pw.mean(0), ns.mean(0)
    snr_chirp = (pw_all[k] - ns_all[k]) / ns_all[k]
    per_tx = {str(t): float(db((pw[i, k] - ns[i, k]) / ns[i, k])) for i, t in enumerate(txs)}
    snr_frame = snr_chirp * cfg.num_loops * chan.shape[1]
    lam = cfg.wavelength_m

    def displacement(b):
        _, _, radius, disp, _ = slowtime.site_signal(chan[:, :, b], lam)
        return disp * 1e3, radius                                         # um

    um, radius = displacement(k)
    freq, psd = sps.welch(um, fs=fs, nperseg=4096)
    df = freq[1] - freq[0]
    hb = (freq >= 0.9) & (freq <= 2.2)
    bb = (freq >= 0.1) & (freq <= 0.5)
    heart_f = float(freq[hb][np.argmax(psd[hb])])
    pk = (freq >= heart_f - 0.1) & (freq <= heart_f + 0.1)
    floor = float(np.median(psd[(freq >= 3) & (freq <= 8)]))
    band_rms = lambda y: float(np.sqrt(np.mean(bandpass(y, fs, BAND_HZ) ** 2)))
    # the fixed object: strongest static power at 2.00-2.14 m
    static = (np.abs(chan.mean(0)) ** 2).mean(0)
    kf = f_lo + int(np.argmax(static[f_lo:f_hi + 1]))
    um_fixed, _ = displacement(kf)
    snr_fixed = (pw_all[kf] - ns_all[kf]) / ns_all[kf]
    sd_frame_fixed = 1e6 * lam / (4 * np.pi) / np.sqrt(2 * snr_fixed * cfg.num_loops * chan.shape[1])
    fixed_theory = float(sd_frame_fixed * np.sqrt((BAND_HZ[1] - BAND_HZ[0]) / (fs / 2)))
    # direction every 2 s
    an = Analyzer(cfg)
    az, el, kind = [], [], []
    raw = (folder / "adc_data.bin").open("rb")
    bpf = cfg.bytes_per_frame
    for first in range(0, rec.num_frames, 100):
        raw.seek(first * bpf)
        blob = raw.read(100 * bpf)
        if len(blob) < 100 * bpf:
            break
        an.push([Frame(first + j, blob[j * bpf:(j + 1) * bpf], 0) for j in range(100)])
        if (first + 100) % 400 == 0:
            an.slow()
            if an.place and an.place["found"] and first >= 1200:
                az.append(an.place["az_deg"]); el.append(an.place["el_deg"]); kind.append(an.place["kind"])
    return {
        "folder": folder.name, "config": "3TX" if len(txs) == 3 else "1TX", "frames": int(rec.num_frames),
        "bytes_missing": int(meta["bytes_missing"]), "missing_stretches": meta["missing_stretches"][:5],
        "damaged_stretches": meta["damaged_stretches"][:5], "range_cm": float((k + 0 if False else fine) * cfg.range_resolution_m * 100),
        "if_kHz": float(fine * cfg.sample_rate_hz / cfg.num_samples / 1e3),
        "snr_chirp_db": float(db(snr_chirp)), "snr_frame_db": float(db(snr_frame)), "snr_per_tx_db": per_tx,
        "signal_db": float(db(pw_all[k])), "noise_db": float(db(ns_all[k])), "radius": float(radius),
        "chest_rms_0.8_10Hz_um": band_rms(um), "breath_Hz": float(freq[bb][np.argmax(psd[bb])]),
        "heart_bpm": heart_f * 60, "heart_peak_over_floor_db": float(db(psd[pk].max() / floor)),
        "fixed_range_cm": float(kf * cfg.range_resolution_m * 100), "fixed_snr_chirp_db": float(db(snr_fixed)),
        "fixed_rms_0.8_10Hz_um": band_rms(um_fixed), "fixed_rms_from_snr_um": fixed_theory,
        "angle_n": len(az), "az_mean": float(np.mean(az)) if az else None, "az_sd": float(np.std(az, ddof=1)) if len(az) > 1 else None,
        "el_mean": float(np.mean(el)) if el else None, "el_sd": float(np.std(el, ddof=1)) if len(el) > 1 else None,
        "angle_moving": int(sum(1 for t in kind if t == "moving")),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", nargs="?", default=str(ROOT / "recordings" / "datarec"))
    ap.add_argument("--out", default=str(ROOT / "results" / "tx_test"))
    ap.add_argument("--zero", default=str(ROOT / "recordings" / "datarec" / "angle_zero.json"))
    a = ap.parse_args()
    out = Path(a.out)
    (out / "cache2").mkdir(parents=True, exist_ok=True)
    if Path(a.zero).exists():
        calibration.use(calibration.Calibration.load(Path(a.zero)))
        print("angle zero:", a.zero)
    results = []
    for folder in sorted(Path(a.root).glob("**/*2026[0-9][0-9][0-9][0-9]_[0-9][0-9][0-9][0-9][0-9][0-9]*")):
        if not (folder / "meta.json").exists() or not (folder.name.endswith("_base_line") or "TX_test_1TX" in folder.name):
            continue
        if folder.name < "20261009_160000":
            continue
        cache = out / "cache2" / f"{folder.name}.json"
        if cache.exists():
            r = json.loads(cache.read_text(encoding="utf-8"))
        else:
            print("analysing", folder.name, flush=True)
            r = analyse(folder)
            cache.write_text(json.dumps(r, indent=1), encoding="utf-8")
        results.append(r)
    (out / "per_recording.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(len(results), "recordings ->", out / "per_recording.json")


if __name__ == "__main__":
    main()
