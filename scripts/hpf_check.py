"""Does the receiver high-pass filter (HPF) cost SNR at the chest? Measured from one raw recording.

    python scripts/hpf_check.py recordings/sessions/<session> --start <frame> [--frames 2000]

For every range bin, i.e. every IF frequency f = 2 * slope * range / c:
  signal  S(f) = mean |X|^2 over all chirps (Hann-windowed range FFT, as in radarpipe);
  noise   N(f) = mean |X[l+1] - X[l]|^2 / 2 over consecutive loops of the same TX and RX. They are one
          loop apart (93 us in bp_3tx_200fps, 210 us in base_line). The chest cannot move in that time,
          so the difference is receiver noise only, in the chest bin as well.
How to read the noise floor against IF:
  - it dips at low IF like the HPF curve: the noise enters before the HPF, which then scales signal
    and noise together and costs no SNR;
  - it stays flat at low IF: the noise enters after the HPF (IF stages, ADC), so every dB the HPF
    takes from the chest is a dB of SNR lost.
The chest bin is the bin of largest moving power inside --gate (RF-BP's rule). Printed: chest SNR, the
displacement noise it implies, the measured gain of averaging loops, and the SNR change expected if the
same chest sat at the IF of another chirp slope (--compare-slope, default 65 MHz/us = base_line.cfg).

Definitive test: record a still corner reflector at 0.45 m, changing only the two HPF numbers of
profileCfg (the 12th and 13th: 0 0, 2 0, 3 0, 3 1; at 195 kHz the model gives -8.8, -12.5, -17.7, -22.9 dB),
and run this script on each recording with --target-m 0.45. The reflector's power should fall as the
model says. If its SNR falls with it, the noise enters after the HPF and the HPF loss is an SNR loss;
if the SNR stays put, the HPF does not matter.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from radarpipe.dsp.spectral import range_fft, split_tx  # noqa: E402
from radarpipe.io.recording import Recording  # noqa: E402

C = 299_792_458.0
HPF1_HZ = (175e3, 235e3, 350e3, 700e3)       # 12th number of profileCfg (IWR6843 datasheet: first order)
HPF2_HZ = (350e3, 700e3, 1400e3, 2800e3)     # 13th number
CHUNK = 250                                  # frames read at a time


def hpf_db(f, f1, f2):
    """Power response of the two first-order high-pass filters, dB."""
    f = np.maximum(np.asarray(f, float), 1.0)
    return 10 * np.log10(f ** 2 / (f ** 2 + f1 ** 2)) + 10 * np.log10(f ** 2 / (f ** 2 + f2 ** 2))


def db(x):
    return 10 * np.log10(np.maximum(x, 1e-30))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session")
    ap.add_argument("--start", type=int, help="first frame (default: middle of the recording)")
    ap.add_argument("--frames", type=int, default=2000, help="frames used (2000 = 10 s at 200 fps)")
    ap.add_argument("--gate", type=float, nargs=2, default=(0.30, 0.70), help="chest range gate, m")
    ap.add_argument("--target-m", type=float, help="use the bin at this range (a still reflector) instead of "
                                                   "the bin of largest moving power")
    ap.add_argument("--compare-slope", type=float, default=65.0, help="MHz/us of the cfg to predict")
    ap.add_argument("--compare-window-us", type=float, default=51.2, help="ADC window of that cfg, us")
    ap.add_argument("--out", default=str(ROOT / "results" / "hpf_check"))
    a = ap.parse_args()

    rec = Recording.load(Path(a.session))
    cfg = rec.config
    prof = next(c.split() for c in cfg.commands if c.startswith("profileCfg"))
    f1, f2, gain_db = HPF1_HZ[int(prof[12])], HPF2_HZ[int(prof[13])], int(prof[14]) & 0x3F
    start = rec.num_frames // 2 if a.start is None else a.start
    stop = min(start + a.frames, rec.num_frames)
    nb, fs, ns = cfg.num_range_bins, cfg.sample_rate_hz, cfg.num_samples
    f_if = np.arange(nb) * fs / ns                                  # IF of each bin, Hz
    rng = np.asarray(cfg.range_axis_m)[:nb]

    sig = np.zeros(nb); n_sig = 0
    nse1 = np.zeros(nb); n1 = 0                                     # single chirps, loop to loop
    nse2 = np.zeros(nb); n2 = 0                                     # means of 2 loops: (l0+l1)/2 - (l2+l3)/2
    avg = []                                                        # mean of the loops, every frame
    for first in range(start, stop, CHUNK):
        x = range_fft(split_tx(rec.cube(slice(first, min(first + CHUNK, stop))), cfg.chirps_per_loop), nb)
        x = x.astype(np.complex64)                                  # [frame, loop, tx, rx, bin]
        p = np.abs(x) ** 2
        sig += p.sum((0, 1, 2, 3)); n_sig += p[..., 0].size
        d = np.abs(x[:, 1:] - x[:, :-1]) ** 2 / 2
        nse1 += d.sum((0, 1, 2, 3)); n1 += d[..., 0].size
        if x.shape[1] >= 4:
            e = np.abs((x[:, 0] + x[:, 1]) / 2 - (x[:, 2] + x[:, 3]) / 2) ** 2 / 2
            nse2 += e.sum((0, 1, 2)); n2 += e[..., 0].size
        avg.append(x.mean(1))
    sig, nse1 = sig / n_sig, nse1 / n1
    avg = np.concatenate(avg)                                       # [frame, tx, rx, bin]
    loops = cfg.num_loops

    # gain of averaging loops: 2 loops from every bin; all loops from frame-to-frame differences of far bins
    # (between frames the chest moves, so the chest region is left out). Far bins can also hold moving
    # multipath or people, which only adds: the cleanest 10 % of them are used.
    far = (rng > 2.0) & (f_if < 0.8 * fs)
    gain2 = float(np.median(db(nse1 / (nse2 / max(n2, 1)))[2:])) if n2 else None
    nse_all = (np.abs(np.diff(avg, axis=0)) ** 2 / 2).mean((0, 1, 2))
    gain_all = float(np.percentile(db(nse1[far] / nse_all[far]), 90)) if far.any() else None

    # chest: largest moving power inside the gate; a still reflector: the bin at --target-m
    if a.target_m is not None:
        k = int(cfg.range_bin(a.target_m))
    else:
        lo, hi = cfg.bin_gate(*a.gate)
        move = (np.abs(avg - avg.mean(0)) ** 2).mean((0, 1, 2))
        k = lo + int(np.argmax(move[lo:hi + 1]))
    snr_chirp = (sig[k] - nse1[k]) / nse1[k]
    virtual = avg.shape[1] * avg.shape[2]
    snr_frame = snr_chirp * loops * virtual                         # ideal coherent sum of every chirp in a frame
    lam = cfg.wavelength_m
    sd_frame_um = 1e6 * lam / (4 * np.pi) / np.sqrt(2 * snr_frame)
    band = np.sqrt((10.0 - 0.8) / (cfg.frame_rate_hz / 2))          # white noise kept by a 0.8-10 Hz band
    sd_band_um = sd_frame_um * band

    # noise floor shape: relative to the median over 1-2 MHz (well above both HPF corners)
    ref = (f_if >= 1e6) & (f_if <= 2e6)
    floor_rel = db(nse1) - np.median(db(nse1[ref]))
    model_rel = hpf_db(f_if, f1, f2) - np.median(hpf_db(f_if[ref], f1, f2))

    def floor_at(f):                                                # measured floor at any IF, dB rel.
        return float(np.interp(f, f_if[2:], floor_rel[2:]))

    # prediction for the same chest at another slope
    s_new = a.compare_slope * 1e12
    f_old, f_new = 2 * cfg.slope_hz_per_s * rng[k] / C, 2 * s_new * rng[k] / C
    window = 10 * np.log10(a.compare_window_us * 1e-6 / (ns / fs))
    hpf_change = float(hpf_db(f_new, f1, f2) - hpf_db(f_old, f1, f2))
    floor_change = floor_at(f_new) - floor_at(f_old)
    pred_measured = window + hpf_change - floor_change              # noise as measured here
    pred_flat = window + hpf_change                                 # if the noise were flat (after the HPF)

    res = {
        "session": Path(a.session).name, "frames": [start, stop],
        "cfg": {"slope_MHz_per_us": cfg.slope_hz_per_s / 1e12, "samples": ns, "rate_Msps": fs / 1e6,
                "window_us": ns / fs * 1e6, "hpf_kHz": [f1 / 1e3, f2 / 1e3], "rx_gain_dB": gain_db},
        "chest": {"bin": k, "range_cm": float(rng[k] * 100), "IF_kHz": float(f_if[k] / 1e3),
                  "hpf_loss_dB": float(hpf_db(f_if[k], f1, f2)),
                  "snr_per_chirp_dB": float(db(snr_chirp)), "snr_per_frame_dB_ideal": float(db(snr_frame)),
                  "displacement_noise_um_per_frame": float(sd_frame_um),
                  "displacement_noise_um_0.8_10Hz": float(sd_band_um)},
        "loop_averaging_gain_dB": {"2_loops (3.01 expected)": gain2,
                                   f"{loops}_loops, cleanest far bins ({10 * np.log10(loops):.2f} expected)": gain_all},
        "noise_floor_vs_IF": [{"bin": b, "IF_kHz": round(float(f_if[b] / 1e3), 1),
                               "range_cm": round(float(rng[b] * 100), 1),
                               "floor_dB_measured": round(float(floor_rel[b]), 2),
                               "floor_dB_if_noise_before_hpf": round(float(model_rel[b]), 2)}
                              for b in range(1, min(nb, 25))],
        f"same_chest_at_{a.compare_slope:g}_MHz_per_us": {
            "IF_kHz": float(f_new / 1e3), "window_change_dB": float(window), "hpf_change_dB": hpf_change,
            "noise_floor_change_dB_measured": floor_change,
            "snr_change_dB_with_measured_noise": float(pred_measured),
            "snr_change_dB_if_noise_were_flat": float(pred_flat)},
    }
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{res['session']}_{start}"
    (out / f"{stem}.json").write_text(json.dumps(res, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    m = (f_if > 0) & (f_if < 0.9 * fs)
    ax[0].semilogx(f_if[m] / 1e3, floor_rel[m], "o-", ms=3, label="measured noise floor (loop differences)")
    ax[0].semilogx(f_if[m] / 1e3, model_rel[m], "--", label="if all noise entered before the HPF")
    ax[0].axhline(0, color="0.6", lw=0.8, label="if all noise entered after the HPF (flat)")
    for (s, name, col) in ((cfg.slope_hz_per_s, f"chest 40-50 cm, this cfg ({cfg.slope_hz_per_s / 1e12:g})", "C2"),
                           (s_new, f"chest 40-50 cm at {a.compare_slope:g} MHz/us", "C3")):
        ax[0].axvspan(2 * s * 0.40 / C / 1e3, 2 * s * 0.50 / C / 1e3, color=col, alpha=0.2, label=name)
    ax[0].set(xlabel="IF frequency, kHz", ylabel="dB, relative to 1-2 MHz",
              title=f"Noise floor vs IF   HPF {f1 / 1e3:g}/{f2 / 1e3:g} kHz, RX gain {gain_db} dB")
    ax[0].legend(fontsize=7); ax[0].grid(alpha=0.3, which="both")
    r = rng < 2.5
    ax[1].plot(rng[r] * 100, db(sig[r]), label="signal + noise, per chirp")
    ax[1].plot(rng[r] * 100, db(nse1[r]), label="noise, per chirp")
    ax[1].axvline(rng[k] * 100, color="C3", ls=":", label=f"chest bin {k}: SNR {db(snr_chirp):.1f} dB per chirp")
    ax[1].set(xlabel="range, cm", ylabel="dB (arbitrary reference)", title=f"{res['session']}, frames {start}-{stop}")
    ax[1].legend(fontsize=7); ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / f"{stem}.png", dpi=110)

    c = res["chest"]
    print(f"{res['session']} frames {start}-{stop}: slope {cfg.slope_hz_per_s / 1e12:g} MHz/us, "
          f"{ns} samples at {fs / 1e6:g} Msps, HPF {f1 / 1e3:g}/{f2 / 1e3:g} kHz, gain {gain_db} dB")
    print(f"chest bin {k} at {c['range_cm']:.0f} cm, IF {c['IF_kHz']:.0f} kHz, HPF model loss {c['hpf_loss_dB']:.1f} dB")
    print(f"SNR {c['snr_per_chirp_dB']:.1f} dB per chirp, {c['snr_per_frame_dB_ideal']:.1f} dB per frame (ideal sum), "
          f"displacement noise {c['displacement_noise_um_per_frame']:.2f} um per frame, "
          f"{c['displacement_noise_um_0.8_10Hz']:.2f} um in 0.8-10 Hz")
    print("loop averaging gain, dB:", {kk: (None if v is None else round(v, 2)) for kk, v in res["loop_averaging_gain_dB"].items()})
    print("noise floor vs IF (dB rel. 1-2 MHz): measured | if noise before HPF")
    for row in res["noise_floor_vs_IF"][:14]:
        print(f"   bin {row['bin']:3d}  {row['IF_kHz']:7.1f} kHz  {row['range_cm']:6.1f} cm   "
              f"{row['floor_dB_measured']:6.2f} | {row['floor_dB_if_noise_before_hpf']:6.2f}")
    p = res[f"same_chest_at_{a.compare_slope:g}_MHz_per_us"]
    print(f"same chest at {a.compare_slope:g} MHz/us: IF {p['IF_kHz']:.0f} kHz; window {p['window_change_dB']:+.1f} dB, "
          f"HPF {p['hpf_change_dB']:+.1f} dB, noise floor {p['noise_floor_change_dB_measured']:+.1f} dB -> "
          f"SNR {p['snr_change_dB_with_measured_noise']:+.1f} dB (flat-noise assumption: {p['snr_change_dB_if_noise_were_flat']:+.1f} dB)")
    print(f"wrote {out / stem}.json and .png")


if __name__ == "__main__":
    main()
