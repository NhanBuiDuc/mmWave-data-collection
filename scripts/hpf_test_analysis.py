"""HPF test A / B / C: what the receiver high-pass filters do to the chest signal, from the Data Recorder folders.

    python scripts/hpf_test_analysis.py [recordings/datarec] [--out results/hpf_test]

Per recording (whole 60 s, first 2 s skipped), numbers measured exactly as scripts/hpf_check.py does:
  chest bin     largest moving power inside 0.30-0.70 m; range and IF from the parabola through three bins
  SNR / chirp   (mean |X|^2 - N) / N at that bin, N = mean |X[l+1]-X[l]|^2 / 2 over loops of one TX and RX (receiver noise)
  noise floor   N(f) over all bins, relative to the median at 1-2 MHz, against the first-order two-HPF model
  displacement  site_signal() of the chest bin; PSD with Welch (4096 samples); breathing peak, heart peak (0.9-2.2 Hz),
                the rms in 6-10 Hz (what is left when neither breathing nor heart is there) and the rms the SNR predicts
  fixed objects power of the time-mean (static) range profile at the bins of objects seen in every config
Per config: mean and spread over its recordings. Results go to <out>/summary.json, per_recording.csv and figures.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy import signal as sps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from radarpipe.dsp import slowtime  # noqa: E402
from radarpipe.dsp.spectral import interpolate_peak, range_fft, split_tx  # noqa: E402
from radarpipe.io.recording import Recording  # noqa: E402

C = 299_792_458.0
HPF1_HZ = (175e3, 235e3, 350e3, 700e3)
HPF2_HZ = (350e3, 700e3, 1400e3, 2800e3)
CHUNK, SKIP_S, GATE_M, MAX_M = 250, 2.0, (0.30, 0.70), 2.6
HEART_HZ, BREATH_HZ, NOISE_HZ = (0.9, 2.2), (0.1, 0.5), (6.0, 10.0)


def db(x):
    return 10 * np.log10(np.maximum(x, 1e-30))


def hpf_db(f, f1, f2):
    f = np.maximum(np.asarray(f, float), 1.0)
    return 10 * np.log10(f ** 2 / (f ** 2 + f1 ** 2)) + 10 * np.log10(f ** 2 / (f ** 2 + f2 ** 2))


def analyse(folder: Path) -> dict:
    rec = Recording.load(folder)
    cfg = rec.config
    prof = next(c.split() for c in cfg.commands if c.startswith("profileCfg"))
    f1, f2 = HPF1_HZ[int(prof[12])], HPF2_HZ[int(prof[13])]
    fs_frames, fs_adc, ns = cfg.frame_rate_hz, cfg.sample_rate_hz, cfg.num_samples
    nb = int(cfg.range_bin(MAX_M)) + 1
    f_if = np.arange(nb) * fs_adc / ns
    rng = np.asarray(cfg.range_axis_m)[:nb]
    lo, hi = cfg.bin_gate(*GATE_M)
    keep = hi + 4
    pw = np.zeros(nb); n_pw = 0
    ns_ = np.zeros(nb); n_ns = 0
    csum = None; n_c = 0
    chan = []
    start = int(SKIP_S * fs_frames)
    for first in range(start, rec.num_frames, CHUNK):
        x = range_fft(split_tx(rec.cube(slice(first, min(first + CHUNK, rec.num_frames))), cfg.chirps_per_loop), nb)
        x = x.astype(np.complex64)                                       # [frame, loop, tx, rx, bin]
        p = np.abs(x) ** 2
        pw += p.sum((0, 1, 2, 3)); n_pw += p[..., 0].size
        d = np.abs(x[:, 1:] - x[:, :-1]) ** 2 / 2
        ns_ += d.sum((0, 1, 2, 3)); n_ns += d[..., 0].size
        s = x.sum((0, 1))                                                # [tx, rx, bin]
        csum = s if csum is None else csum + s
        n_c += x.shape[0] * x.shape[1]
        chan.append(x.mean(1).reshape(x.shape[0], -1, nb)[:, :, :keep])
    pw, ns_ = pw / n_pw, ns_ / n_ns
    static = (np.abs(csum / n_c) ** 2).mean((0, 1))
    chan = np.concatenate(chan)                                          # [frame, tx*rx, bin]
    move = (np.abs(chan - chan.mean(0)) ** 2).mean((0, 1))
    k = lo + int(np.argmax(move[lo:hi + 1]))
    fine = interpolate_peak(np.log(move + 1e-30), k)
    range_m = fine * cfg.range_resolution_m
    if_hz = fine * fs_adc / ns
    snr_chirp = (pw[k] - ns_[k]) / ns_[k]
    snr_frame = snr_chirp * cfg.num_loops * chan.shape[1]
    lam = cfg.wavelength_m
    z, _, _, disp, _ = slowtime.site_signal(chan[:, :, k], lam)         # mm
    um = disp * 1e3
    freq, psd = sps.welch(um, fs=fs_frames, nperseg=4096)                # um^2 / Hz
    df = freq[1] - freq[0]

    def band(a, b):
        return (freq >= a) & (freq <= b)

    hb, bb = band(*HEART_HZ), band(*BREATH_HZ)
    heart_f = float(freq[hb][np.argmax(psd[hb])])
    heart_peak = band(heart_f - 0.1, heart_f + 0.1)
    heart_rms = float(np.sqrt(psd[heart_peak].sum() * df))
    floor_psd = float(np.median(psd[band(3.0, 8.0)]))
    nb_rms = float(np.sqrt(psd[band(*NOISE_HZ)].sum() * df))
    sd_frame = 1e6 * lam / (4 * np.pi) / np.sqrt(2 * snr_frame)
    nb_theory = float(sd_frame * np.sqrt((NOISE_HZ[1] - NOISE_HZ[0]) / (fs_frames / 2)))
    ref = (f_if >= 1e6) & (f_if <= 2e6)
    return {
        "folder": folder.name, "frames": int(rec.num_frames), "slope_MHz_us": cfg.slope_hz_per_s / 1e12,
        "rate_Msps": fs_adc / 1e6, "hpf_kHz": [f1 / 1e3, f2 / 1e3], "bin": int(k), "range_cm": float(range_m * 100),
        "if_kHz": float(if_hz / 1e3), "hpf_db": float(hpf_db(if_hz, f1, f2)), "snr_chirp_db": float(db(snr_chirp)),
        "snr_frame_db": float(db(snr_frame)), "signal_db": float(db(pw[k])), "noise_db": float(db(ns_[k])),
        "adc_peak": float(np.abs(chan).max()), "breath_Hz": float(freq[bb][np.argmax(psd[bb])]),
        "breath_rms_um": float(np.sqrt(psd[bb].sum() * df)), "heart_Hz": heart_f, "heart_bpm": heart_f * 60,
        "heart_peak_rms_um": heart_rms, "heart_peak_over_floor_db": float(db(psd[heart_peak].max() / floor_psd)),
        "noise_6_10Hz_um_measured": nb_rms, "noise_6_10Hz_um_from_snr": nb_theory,
        "range_axis_cm": (rng * 100).tolist(), "if_Hz": f_if.tolist(), "noise_floor_db": db(ns_).tolist(),
        "noise_floor_rel_db": (db(ns_) - np.median(db(ns_[ref]))).tolist(), "signal_db_profile": db(pw).tolist(),
        "static_db_profile": db(static).tolist(), "move_db_profile": db(move).tolist() + [],
    }


def summarise(results: list[dict]) -> dict:
    out = {}
    for tag in "ABC":
        rs = [r for r in results if r["config"] == tag]
        def stat(k):
            v = np.array([r[k] for r in rs], float)
            return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "min": float(v.min()),
                    "max": float(v.max()), "median": float(np.median(v))}
        out[tag] = {"n": len(rs), "slope_MHz_us": rs[0]["slope_MHz_us"], "rate_Msps": rs[0]["rate_Msps"],
                    **{k: stat(k) for k in ("range_cm", "if_kHz", "hpf_db", "snr_chirp_db", "signal_db", "noise_db",
                                            "noise_6_10Hz_um_measured", "noise_6_10Hz_um_from_snr", "heart_peak_over_floor_db")}}
    return out


def figures(results: list[dict], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colour = {"A": "#2a78d6", "B": "#eb6834", "C": "#1baf7a"}
    fig, ax = plt.subplots(2, 2, figsize=(14, 9))
    f = np.linspace(40e3, 1000e3, 400)
    ax[0, 0].plot(f / 1e3, hpf_db(f, 175e3, 350e3), "k", label="two first-order HPFs, 175 / 350 kHz (model)")
    for tag in "ABC":
        rs = [r for r in results if r["config"] == tag]
        slope = rs[0]["slope_MHz_us"] * 1e12
        lo, hi = (2 * slope * c / C / 1e3 for c in (0.40, 0.50))
        ax[0, 0].axvspan(lo, hi, color=colour[tag], alpha=0.25, label=f"{tag}: chest at 40-50 cm")
        ax[0, 0].plot([np.mean([r["if_kHz"] for r in rs])], [np.mean([r["hpf_db"] for r in rs])], "o", color=colour[tag], ms=8)
    ax[0, 0].set(xlabel="IF frequency (kHz)", ylabel="power response (dB)", title="Where the chest sits on the HPF curve")
    ax[0, 0].legend(fontsize=8)
    for tag in "ABC":
        rs = [r for r in results if r["config"] == tag]
        fi = np.array(rs[0]["if_Hz"]) / 1e3
        rel = np.mean([r["noise_floor_rel_db"] for r in rs], axis=0)
        m = (fi > 20) & (fi < 1000)
        ax[0, 1].plot(fi[m], rel[m], "o-", ms=3, color=colour[tag], label=f"{tag} measured noise floor")
    ax[0, 1].plot(f / 1e3, hpf_db(f, 175e3, 350e3) - float(np.median(hpf_db(np.linspace(1e6, 2e6, 50), 175e3, 350e3))), "k--",
                  label="if the noise entered before the HPF")
    ax[0, 1].set(xlabel="IF frequency (kHz)", ylabel="dB re median at 1-2 MHz", ylim=(-20, 8),
                 title="Noise floor against IF (loop differences, mean of recordings)")
    ax[0, 1].legend(fontsize=8)
    for i, tag in enumerate("ABC"):
        rs = [r for r in results if r["config"] == tag]
        v = np.array([r["snr_chirp_db"] for r in rs])
        ax[1, 0].plot(np.full(len(v), i) + np.linspace(-0.12, 0.12, len(v)), v, "o", color=colour[tag])
        ax[1, 0].errorbar([i + 0.3], [v.mean()], [v.std(ddof=1)], fmt="s", color="k", capsize=4)
    ax[1, 0].set(xticks=range(3), xticklabels=["A  65 MHz/us, 5 Msps", "B  100 MHz/us, 8 Msps", "C  120 MHz/us, 10 Msps"],
                 ylabel="SNR per chirp at the chest bin (dB)", title="Chest SNR per recording (square = mean +- sd)")
    for i, tag in enumerate("ABC"):
        rs = [r for r in results if r["config"] == tag]
        ax[1, 1].semilogy(np.full(len(rs), i) + np.linspace(-0.12, 0.12, len(rs)), [r["noise_6_10Hz_um_measured"] for r in rs], "o",
                          color=colour[tag])
        ax[1, 1].semilogy(np.full(len(rs), i) + 0.3, [r["noise_6_10Hz_um_from_snr"] for r in rs], "x", color="k")
    ax[1, 1].set(xticks=range(3), xticklabels=["A", "B", "C"], ylabel="displacement rms in 6-10 Hz (um)",
                 title="Measured (dots) against what receiver noise alone gives (x)")
    for a in ax.ravel():
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "hpf_test_summary.png", dpi=130)


def tag_of(folder: Path) -> str:
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    return Path(meta["cfg_file"]).stem[-1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", nargs="?", default=str(ROOT / "recordings" / "datarec"))
    ap.add_argument("--out", default=str(ROOT / "results" / "hpf_test"))
    a = ap.parse_args()
    out = Path(a.out)
    (out / "cache").mkdir(parents=True, exist_ok=True)
    results = []
    for folder in sorted(Path(a.root).glob("**/*2026[0-9][0-9][0-9][0-9]_[0-9][0-9][0-9][0-9][0-9][0-9]*")):
        if not (folder / "meta.json").exists() or "HPF_test" not in folder.name:
            continue
        cache = out / "cache" / f"{folder.name}.json"
        if cache.exists():
            r = json.loads(cache.read_text(encoding="utf-8"))
        else:
            print("analysing", folder.name, flush=True)
            r = analyse(folder)
            r["config"] = tag_of(folder)
            cache.write_text(json.dumps(r), encoding="utf-8")
        results.append(r)
    keys = ["config", "folder", "range_cm", "if_kHz", "hpf_db", "snr_chirp_db", "signal_db", "noise_db", "adc_peak", "breath_Hz",
            "breath_rms_um", "heart_bpm", "heart_peak_rms_um", "heart_peak_over_floor_db", "noise_6_10Hz_um_measured",
            "noise_6_10Hz_um_from_snr"]
    with (out / "per_recording.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(keys)
        for r in results:
            w.writerow([round(r[k], 3) if isinstance(r[k], float) else r[k] for k in keys])
    summary = summarise(results)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    figures(results, out)
    print(f"{len(results)} recordings -> {out / 'per_recording.csv'}, summary.json, hpf_test_summary.png")


if __name__ == "__main__":
    main()
