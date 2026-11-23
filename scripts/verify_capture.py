"""Capture checks of one raw-ADC recording, before any heart-rate processing (no Polar H10 used for any choice).

    python scripts/verify_capture.py <recording> --person Nhan [--moving-from 240] [--out results/verify_capture]

One pass over adc_data.bin in chunks; writes <out>/<person>.json and a few figures <out>/<person>_*.png.

Q1 (integrity, interpretation)
  structure   cfg -> samples/chirp, chirps/frame, TX order, RX, bytes/frame; file size; frames in meta and frame_clock.csv
  transfer    bytes missing per frame (frame_clock.csv, from the DCA1000 byte counter); all-zero frames / chirps;
              frames identical to the previous one; chirps identical to the previous chirp
  mapping     I/Q: power of the chest peak over its mirror bin N-k; TX order and RX signs: plane-wave fit (coherence)
              of the strongest static reflector's 12-channel response with the cfg's TX order against the other 5
  bits        share of samples whose low 4 bits are 0 (12-bit data left-aligned in 16 bits would give 100 %)
Q2 (chest signal), per TX/RX
  ADC         RMS, |value| percentiles, max, samples at the int16 limit, samples >= 30000 (survey threshold), and
              runs of equal consecutive samples >= 30000 (flat tops)
  chest       chest bin = largest moving power within 0.3-0.8 m (slow time 25 Hz); target-to-background = mean power
              of the chest bin over the median power of bins chest+-4..8 (local background, leakage of +-3 bins left out)
  IQ / phase  at the chest bin and its neighbours: amplitude fades below 0.1 x the channel's median (survey: -20 dB),
              steps of the circle-centred phase above pi/2 between 25 Hz samples (survey), chest bin per 10 s
  in-chirp    per TX/RX, over all chirps: mean |sample| and the spread across frames at each sample index; first 8
              samples against the median of the rest
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from radarpipe.dsp import angle, slowtime  # noqa: E402
from radarpipe.dsp.spectral import range_fft  # noqa: E402
from radarpipe.io.recording import ADC_FILE, Recording, decode_complex_2lane  # noqa: E402

WORK_FS = 25.0
NEAR_LIMIT = 30000          # survey threshold (~92 % of int16 full scale)
FADE = 0.1                  # survey threshold: amplitude below 0.1 x median (-20 dB)
PHASE_STEP = np.pi / 2      # survey threshold per 40 ms step
CHUNK = 800                 # frames per read (39 MB)


def channel_names(cfg) -> list[str]:
    return [f"TX{t}/RX{r}" for t in cfg.tx_order for r in cfg.rx_channels]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("recording", type=Path)
    ap.add_argument("--person", required=True)
    ap.add_argument("--moving-from", type=float, default=None, help="seconds from which the person is known to move")
    ap.add_argument("--out", type=Path, default=Path("results/verify_capture"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rec = Recording.load(args.recording)
    cfg, folder = rec.config, rec.path
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    names = channel_names(cfg)
    n_ch, n_s, cpl, loops = len(names), cfg.num_samples, cfg.chirps_per_loop, cfg.num_loops
    step = int(round(cfg.frame_rate_hz / WORK_FS))
    keep_bins = cfg.range_bin(1.5) + 1
    size = (folder / ADC_FILE).stat().st_size
    total = size // cfg.bytes_per_frame

    hist = np.zeros((n_ch, 2, 32769), np.int64)           # |value| histogram per channel, I and Q
    sumsq = np.zeros((n_ch, 2))
    count = 0
    low4_zero = 0
    at_limit = np.zeros(n_ch, np.int64)
    near = np.zeros(n_ch, np.int64)
    flat = np.zeros(n_ch, np.int64)
    zero_frames = zero_chirps = same_frame = same_chirp = 0
    zero_frame_list, same_frame_list = [], []
    prev_hash = None
    prev_last_chirp = None
    mean_cplx = np.zeros((n_ch, n_s), np.complex128)     # coherent mean over chirps per sample index
    mean_abs = np.zeros((n_ch, n_s))
    sq_abs = np.zeros((n_ch, n_s))
    n_chirps = 0
    profile = np.zeros((n_ch, cfg.num_range_bins))
    slow = []
    with (folder / ADC_FILE).open("rb") as f:
        for start in range(0, total, CHUNK):
            k = min(CHUNK, total - start)
            buf = f.read(k * cfg.bytes_per_frame)
            raw = np.frombuffer(buf, dtype="<i2")
            low4_zero += int(np.count_nonzero((raw & 0xF) == 0))
            for i in range(k):
                h = hashlib.blake2b(buf[i * cfg.bytes_per_frame:(i + 1) * cfg.bytes_per_frame], digest_size=16).digest()
                if h == prev_hash:
                    same_frame += 1
                    if len(same_frame_list) < 20:
                        same_frame_list.append(start + i)
                prev_hash = h
            adc = decode_complex_2lane(raw, cfg.sample_swap == 1).reshape(k, loops, cpl, cfg.num_rx, n_s)
            ch = adc.transpose(0, 1, 2, 3, 4).reshape(k, loops, n_ch, n_s)          # tx-major, rx-minor
            iq = np.stack([ch.real, ch.imag], axis=2).astype(np.int32)             # [k, loop, 2, ch, s]
            a = np.abs(iq)
            for c in range(n_ch):
                for p in range(2):
                    hist[c, p] += np.bincount(a[:, :, p, c].ravel(), minlength=32769)[:32769]
                at_limit[c] += int(np.count_nonzero((iq[:, :, :, c] >= 32767) | (iq[:, :, :, c] <= -32768)))
                near[c] += int(np.count_nonzero(a[:, :, :, c] >= NEAR_LIMIT))
                big = a[:, :, :, c] >= NEAR_LIMIT
                eq = np.diff(iq[:, :, :, c], axis=-1) == 0
                flat[c] += int(np.count_nonzero(eq & big[..., 1:]))
            sumsq += (iq.astype(np.float64) ** 2).sum(axis=(0, 1, 4)).T
            count += k * loops * n_s
            flat_frames = np.abs(ch).reshape(k, -1).max(1) == 0
            zero_frames += int(flat_frames.sum())
            zero_frame_list += [start + int(j) for j in np.flatnonzero(flat_frames)][:20 - len(zero_frame_list)]
            chirps = adc.reshape(k * loops * cpl, cfg.num_rx * n_s)
            zero_chirps += int(np.count_nonzero(np.abs(chirps).max(1) == 0))
            eqc = np.all(chirps[1:] == chirps[:-1], axis=1)
            same_chirp += int(eqc.sum())
            if prev_last_chirp is not None and np.array_equal(prev_last_chirp, chirps[0]):
                same_chirp += 1
            prev_last_chirp = chirps[-1].copy()
            mean_cplx += ch.sum(axis=(0, 1))
            m = np.abs(ch)
            mean_abs += m.sum(axis=(0, 1))
            sq_abs += (m ** 2).sum(axis=(0, 1))
            n_chirps += k * loops
            spec = range_fft(ch.mean(1), cfg.num_range_bins)                        # [k, ch, bin]
            profile += (np.abs(spec) ** 2).sum(0)
            kk = k // step * step
            if kk:
                slow.append(spec[:kk, :, :keep_bins].reshape(kk // step, step, n_ch, keep_bins).mean(1).astype(np.complex64))
    x = np.concatenate(slow)                                                        # [t, ch, bin] at WORK_FS
    profile /= total
    fs = cfg.frame_rate_hz / step
    t = np.arange(len(x)) / fs
    still = slice(0, len(x) if args.moving_from is None else int(args.moving_from * fs))
    res = cfg.range_resolution_m

    # ---------------- Q1
    clock_rows = np.loadtxt(folder / "frame_clock.csv", delimiter=",", skiprows=1)
    frame_no, missing = clock_rows[:, 0].astype(int), clock_rows[:, 2].astype(int)
    q1 = {"structure": {"samples_per_chirp": n_s, "complex": bool(cfg.complex_output), "bits": 16, "rx": list(cfg.rx_channels),
                        "tx_order": list(cfg.tx_order), "loops": loops, "chirps_per_frame": cfg.chirps_per_frame,
                        "bytes_per_frame": cfg.bytes_per_frame, "frame_period_ms": 1000 / cfg.frame_rate_hz,
                        "file_bytes": size, "file_frames": total, "remainder_bytes": size % cfg.bytes_per_frame,
                        "meta_frames_complete": meta.get("frames_complete"), "meta_seconds": meta.get("seconds"),
                        "meta_frames_by_pc_clock": meta.get("frames_by_pc_clock"), "clock_rows": int(len(frame_no))},
          "transfer": {"frames_with_missing_bytes": int(np.count_nonzero(missing)), "missing_bytes": int(missing.sum()),
                       "frame_numbers_consecutive": bool(np.all(np.diff(frame_no) == 1)),
                       "meta": {k: meta.get(k) for k in ("bytes_missing", "frames_damaged", "frames_skipped", "missing_stretches")},
                       "zero_frames": zero_frames, "zero_frame_examples": zero_frame_list, "zero_chirps": zero_chirps,
                       "frames_identical_to_previous": same_frame, "identical_frame_examples": same_frame_list,
                       "chirps_identical_to_previous": same_chirp},
          "timing": {k: meta.get("frame_clock", {}).get(k) for k in ("period_cfg_s", "period_on_pc_clock_s", "radar_minus_pc_ppm",
                                                                      "delay_above_smallest_us", "fit")},
          "bits": {"samples_low4_zero_percent": round(100 * low4_zero / max(1, total * cfg.bytes_per_frame // 2), 2)}}

    # I/Q: chest region peak over its mirror; TX order: plane-wave fit of the strongest static reflector
    lo, hi = cfg.range_bin(0.3), cfg.range_bin(0.8)
    pp = profile.sum(0)
    k_peak = lo + int(np.argmax(pp[lo:hi + 1]))
    q1["mapping"] = {"chest_region_peak_m": round(k_peak * res, 3),
                     "peak_over_mirror_db": round(float(10 * np.log10(pp[k_peak] / pp[cfg.num_range_bins - k_peak])), 1)}
    static = x[still].mean(0)                                                       # [ch, bin]
    far = [b for b in range(cfg.range_bin(1.0), keep_bins)]
    b_static = far[int(np.argmax((np.abs(static[:, far]) ** 2).sum(0)))]
    w = static[:, b_static]
    orders = {}
    import itertools
    for perm in itertools.permutations(range(len(cfg.tx_order))):
        ww = w.reshape(len(cfg.tx_order), -1)[list(perm)].reshape(-1)
        orders["/".join(f"slot{p}" for p in perm)] = round(angle.array_direction(ww, cfg.tx_order, cfg.rx_channels)[2], 3)
    chest_w = slowtime.principal_vector(x[still][:, :, k_peak])
    chest_orders = {}
    for perm in itertools.permutations(range(len(cfg.tx_order))):
        ww = chest_w.reshape(len(cfg.tx_order), -1)[list(perm)].reshape(-1)
        chest_orders["/".join(f"slot{p}" for p in perm)] = round(angle.array_direction(ww, cfg.tx_order, cfg.rx_channels)[2], 3)
    q1["mapping"]["static_reflector_m"] = round(b_static * res, 3)
    q1["mapping"]["coherence_by_tx_slot_order"] = orders
    q1["mapping"]["chest_coherence_by_tx_slot_order"] = chest_orders

    # ---------------- Q2: ADC levels
    adc_rows = []
    for c in range(n_ch):
        hc = hist[c].sum(0)
        cdf = np.cumsum(hc) / hc.sum()
        pct = {p: int(np.searchsorted(cdf, p / 100)) for p in (50, 99, 99.9, 99.99)}
        adc_rows.append({"channel": names[c], "rms_I": round(float(np.sqrt(sumsq[c, 0] / count)), 1),
                         "rms_Q": round(float(np.sqrt(sumsq[c, 1] / count)), 1), "p50": pct[50], "p99": pct[99],
                         "p99_9": pct[99.9], "p99_99": pct[99.99], "max_abs": int(np.flatnonzero(hc)[-1]),
                         "at_int16_limit": int(at_limit[c]), f"ge_{NEAR_LIMIT}": int(near[c]), "flat_top_pairs": int(flat[c])})

    # chest bin, target-to-background, IQ and phase
    mv = slowtime.moving_power(x[still][:, :, lo:hi + 1])
    chest = lo + int(np.argmax(mv))
    block = int(10 * fs)
    per_block = [lo + int(np.argmax(slowtime.moving_power(x[i:i + block][:, :, lo:hi + 1]))) for i in range(0, len(x) - block + 1, block)]
    bg_bins = [b for b in range(chest - 8, chest + 9) if 4 <= abs(b - chest) <= 8 and 0 < b < keep_bins]
    p_ch = (np.abs(x[still]) ** 2).mean(0)                                          # [ch, bin]
    ttb = 10 * np.log10(p_ch[:, chest] / np.median(p_ch[:, bg_bins], axis=1))
    ttb_time = []
    for i in range(0, len(x) - block + 1, block):
        pb = (np.abs(x[i:i + block]) ** 2).mean(0).sum(0)
        ttb_time.append(round(float(10 * np.log10(pb[chest] / np.median(pb[bg_bins]))), 1))
    iq_rows = []
    for c in range(n_ch):
        for b in (chest - 1, chest, chest + 1):
            z = x[:, c, b]
            amp = np.abs(z)
            med = np.median(amp[still])
            fades = np.flatnonzero(amp[still] < FADE * med)
            centre, radius = slowtime.circle_fit(z[still])
            ph = np.unwrap(np.angle(z - centre))
            steps = np.flatnonzero(np.abs(np.diff(ph[still])) > PHASE_STEP)
            row = {"channel": names[c], "bin_offset": b - chest, "median_amp": round(float(med), 1),
                   "fades": int(len(fades)), "fade_times_s": [round(float(v / fs), 1) for v in fades[:10]],
                   "phase_steps": int(len(steps)), "phase_step_times_s": [round(float(v / fs), 1) for v in steps[:10]],
                   "circle_radius_over_median_amp": round(float(radius / med), 3)}
            if args.moving_from is not None:
                mv_part = slice(int(args.moving_from * fs), len(x))
                row["phase_steps_while_moving"] = int(np.count_nonzero(np.abs(np.diff(ph[mv_part])) > PHASE_STEP))
            iq_rows.append(row)

    # still references: does the chain itself jump? A capture fault would hit every range bin at once, a still
    # reflector included; a moving body does not move a wall. Raw phase (no centring): a still target's phase
    # should stay put. And: how many chest-bin phase steps fall within +-2 samples (80 ms) of a fade there.
    refs = {"leakage_bin": 1, "static_reflector_bin": b_static}
    ref_rows = {}
    for name_, b in refs.items():
        z = x[:, :, b]
        amp = np.abs(z)
        dph = np.abs(np.angle(z[1:] * np.conj(z[:-1])))
        ref_rows[name_] = {"bin": int(b), "range_m": round(b * res, 3),
                           "amp_cv_percent_per_channel": [round(float(100 * amp[:, c].std() / amp[:, c].mean()), 2) for c in range(n_ch)],
                           "max_phase_step_rad": round(float(dph.max()), 3),
                           "phase_steps_over_threshold": int(np.count_nonzero(dph > PHASE_STEP)),
                           "phase_drift_rad_whole_recording": [round(float(np.unwrap(np.angle(z[:, c]))[-1] - np.unwrap(np.angle(z[:, c]))[0]), 2)
                                                               for c in range(n_ch)]}
    near_fade = total_steps = 0
    for c in range(n_ch):
        z = x[still, c, chest]
        amp = np.abs(z)
        fade = amp < FADE * np.median(amp)
        centre, _ = slowtime.circle_fit(z)
        steps = np.flatnonzero(np.abs(np.diff(np.unwrap(np.angle(z - centre)))) > PHASE_STEP)
        fade_near = np.convolve(fade.astype(int), np.ones(5, int), mode="same") > 0
        near_fade += int(np.count_nonzero(fade_near[steps] | fade_near[np.minimum(steps + 1, len(fade) - 1)]))
        total_steps += len(steps)
    ref_rows["chest_steps_within_80ms_of_a_fade"] = {"steps": total_steps, "near_fade": near_fade}
    np.savez_compressed(args.out / f"{args.person}_slow.npz", x=x, fs=fs, res=res, chest=chest)

    # in-chirp
    mean_mag = mean_abs / n_chirps
    spread = np.sqrt(np.maximum(sq_abs / n_chirps - mean_mag ** 2, 0))
    coherent = np.abs(mean_cplx / n_chirps)
    chirp_rows = []
    for c in range(n_ch):
        rest = slice(8, n_s)
        chirp_rows.append({"channel": names[c],
                           "first8_mean_abs_over_rest": [round(float(v), 2) for v in mean_mag[c, :8] / np.median(mean_mag[c, rest])],
                           "first8_spread_over_rest": [round(float(v), 2) for v in spread[c, :8] / np.median(spread[c, rest])],
                           "first8_coherent_over_rest": [round(float(v), 2) for v in coherent[c, :8] / np.median(coherent[c, rest])]})

    out = {"person": args.person, "recording": folder.name, "moving_from_s": args.moving_from, "work_fs": fs,
           "q1": q1, "q2": {"adc": adc_rows, "chest_bin": chest, "chest_m": round(chest * res, 3),
                            "chest_bin_per_10s": per_block, "background_bins": bg_bins,
                            "target_to_background_db_per_channel": dict(zip(names, [round(float(v), 1) for v in ttb])),
                            "target_to_background_db_per_10s_all_channels": ttb_time,
                            "iq": iq_rows, "still_references": ref_rows, "in_chirp": chirp_rows}}
    (args.out / f"{args.person}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

    # ---------------- figures
    r_axis = np.arange(cfg.num_range_bins) * res
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
    for c in range(n_ch):
        ax[0].plot(r_axis[:keep_bins + 20], 10 * np.log10(profile[c, :keep_bins + 20]), lw=0.8, label=names[c])
    ax[0].axvline(chest * res, color="k", ls="--", lw=0.8)
    ax[0].set(xlabel="range (m)", ylabel="power (dB, arbitrary)", title=f"{args.person}: range profile per TX/RX, whole recording")
    ax[0].legend(fontsize=6, ncol=2)
    rt = 10 * np.log10((np.abs(x) ** 2).sum(1).T + 1e-9)
    ax[1].imshow(rt, aspect="auto", origin="lower", extent=[0, t[-1], 0, keep_bins * res], cmap="viridis",
                 vmin=np.percentile(rt, 5), vmax=np.percentile(rt, 99.5))
    ax[1].set(xlabel="time (s)", ylabel="range (m)", title=f"{args.person}: range-time, sum of 12 channels (25 Hz)")
    if args.moving_from is not None:
        ax[1].axvline(args.moving_from, color="w", ls="--")
    fig.tight_layout()
    fig.savefig(args.out / f"{args.person}_range.png", dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(2, 1, figsize=(13, 5.5), sharex=True)
    for c in (0, 5, 10):
        z = x[:, c, chest]
        centre, _ = slowtime.circle_fit(z[still])
        ax[0].plot(t, np.abs(z), lw=0.6, label=names[c])
        ax[1].plot(t, np.unwrap(np.angle(z - centre)), lw=0.6, label=names[c])
    ax[0].set(ylabel="|amplitude|", title=f"{args.person}: chest bin {chest} ({chest * res:.3f} m), three TX/RX")
    ax[1].set(ylabel="phase, circle centred (rad)", xlabel="time (s)")
    for a in ax:
        a.legend(fontsize=7)
        if args.moving_from is not None:
            a.axvline(args.moving_from, color="r", ls="--")
    fig.tight_layout()
    fig.savefig(args.out / f"{args.person}_chest.png", dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    for c in range(n_ch):
        ax[0].plot(mean_mag[c] / np.median(mean_mag[c, 8:]), lw=0.7)
        ax[1].plot(spread[c] / np.median(spread[c, 8:]), lw=0.7)
    ax[0].set(xlabel="sample in chirp", ylabel="mean |sample| / median", title=f"{args.person}: mean |ADC| per sample index, 12 TX/RX")
    ax[1].set(xlabel="sample in chirp", ylabel="spread across chirps / median", title="spread across all chirps")
    fig.tight_layout()
    fig.savefig(args.out / f"{args.person}_inchirp.png", dpi=110)
    plt.close(fig)
    print(json.dumps({"person": args.person, "q1": q1, "chest_m": out["q2"]["chest_m"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
