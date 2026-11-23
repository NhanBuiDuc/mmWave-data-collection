"""Quick check of the recordings FR_L1_* (round 1 of part B): is a second round needed?

    python scripts/frame_rate_quickcheck.py [--root recordings/datarec] [--match FR_L1_] [--out results/frame_rate]

A = cfg FR_1TX_4loops_400fps (400 frames/s), B = TX_test_1TX_4loops (200 frames/s); the frame rate is read from each recording's
own config_used.cfg. Front end of scripts/frame_rate_analysis.py (one set of weights for the whole recording, lost frames bridged,
Welch windows of 8 s). Only clean stretches count: lost frames +-0.25 s, phase jumps +-0.5 s; a jump is a step of the displacement
between two frames above the one a speed of 0.1 m/s makes (500 um at 200 frames/s, 250 um at 400 frames/s).
  a  per recording: frames, bytes missing, frames by the PC clock, clean seconds, phase jumps
  b  A: power in 100-125, 125-150, 150-175, 175-200 Hz against the receiver noise the SNR gives (dB)
  c  A brought to 200 frames/s two ways: every second frame, and polyphase anti-alias filter (resample_poly 1/2, padtype mean)
     then every second frame. For each band of A2 (0.8-3 ... 80-100 Hz): power of the difference of the two chest displacements
     (um^2) and in dB against the signal of the filtered way in the same band; mean beat (aligned as in A3) of the two ways:
     rms difference of displacement (um) and of the 2nd derivative (um/s^2), and the shift (ms) of the peak, the steepest rise,
     the maximum and the minimum of the 2nd derivative
  d  B: power in the bands of A2 next to those of A brought to 200 frames/s (filtered way)
  e  last line "Cần lượt 2: có/không": "có" when in any A either a band of 100-200 Hz is 3 dB or more above the expected noise,
     or the difference of the two ways in a band that ends at 62.5 Hz or below is -10 dB or more against the signal of that band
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
sys.path.insert(0, str(ROOT / "scripts"))
from radarpipe.dsp import heart_rate, slowtime  # noqa: E402
from tx_grid_analysis import bridge  # noqa: E402
from frame_rate_analysis import (BANDS, JUMP_PAD_S, LOST_PAD_S, MIN_BEATS, WIN_S, align3, band_power, beat_marks, beat_matrix,  # noqa: E402
                                 compare, db, dilate, load, psd, snr_pv, starts_in)

HIGH_BANDS = ((100, 125), (125, 150), (150, 175), (175, 200))
FEAT = ("peak", "upslope", "acc_max", "acc_min")
NOISE_LIMIT_DB, FOLD_LIMIT_DB, LOW_EDGE_HZ = 3.0, -10.0, 62.5
SPEED_M_S = 0.1
WINDOW_S = WIN_S                                                        # Welch window, s (--window-s only for trying the script on a short recording)


def band_table(d: np.ndarray, valid: np.ndarray, fs: float, bands) -> list | None:
    n = int(WINDOW_S * fs)
    starts = starts_in(valid, n, n // 2)
    if len(starts) < 2:
        return None
    f, P = psd(d, starts, fs, n)
    return [band_power(f, P, lo, hi, hi >= fs / 2) for lo, hi in bands]


def one(folder: Path, cache_dir: Path) -> dict:
    rec, M, bad, k, Rn, L = load(folder, cache_dir)
    cfg = rec.config
    fs, lam = cfg.frame_rate_hz, cfg.wavelength_m
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    C = M.shape[1]
    Mk = bridge(M[:, :, k].astype(np.complex128), bad)
    pv = snr_pv(M[~bad][:, :, k].astype(np.complex128), Rn, L, slice(0, C))
    z, centre, _, d_mm, w = slowtime.site_signal(Mk, lam)
    d = d_mm * 1e3
    thr = SPEED_M_S / fs * 1e6
    jump = np.zeros(len(d), bool)
    big = np.flatnonzero(np.abs(np.diff(d)) > thr)
    jump[big] = jump[big + 1] = True
    valid = ~(dilate(bad, int(LOST_PAD_S * fs)) | dilate(jump, int(JUMP_PAD_S * fs)))
    sigma = 1e6 * lam / (4 * np.pi) / np.sqrt(2 * pv)
    out = {"folder": folder.name, "fps": fs, "frames_complete": meta.get("frames_complete", rec.num_frames), "bytes_missing": meta.get("bytes_missing"),
           "frames_by_pc_clock": meta.get("frames_by_pc_clock"), "clean_s": float(valid.sum() / fs), "jumps": int(len(big)),
           "jump_threshold_um": float(thr), "snr_combined_db": db(pv), "sigma_um": float(sigma)}
    noise = lambda lo, hi, rate: float(sigma ** 2 * (hi - lo) / (rate / 2))
    if fs >= 399:                                                          # ---- A
        high = band_table(d, valid, fs, HIGH_BANDS)
        if high:
            nz = [noise(lo, hi, fs) for lo, hi in HIGH_BANDS]
            out["high"] = {"bands_hz": HIGH_BANDS, "power_um2": high, "noise_um2": nz, "over_noise_db": [db(p / q) for p, q in zip(high, nz)]}
        z_a = z[::2]
        z_b = sps.resample_poly(z, 1, 2, padtype="mean")[:len(z_a)]
        d_a = sps.detrend(slowtime.displacement_mm(z_a, lam, centre)) * 1e3
        d_b = sps.detrend(slowtime.displacement_mm(z_b, lam, centre)) * 1e3
        v2 = valid[::2][:len(d_a)]
        e = d_a - d_b
        pe, pb = band_table(e, v2, 200.0, BANDS), band_table(d_b, v2, 200.0, BANDS)
        if pe and pb:
            out["fold"] = {"bands_hz": BANDS, "difference_um2": pe, "signal_um2": pb, "difference_over_signal_db": [db(a / b) for a, b in zip(pe, pb)]}
            out["to200_filtered"] = {"power_um2": pb, "noise_um2": [noise(lo, hi, fs) for lo, hi in BANDS]}
        b0, b1 = heart_rate.body_bins(k, M.shape[2])
        try:
            bpm = heart_rate.estimate(bridge(M[:, :, b0:b1].astype(np.complex128), bad), fs, lam, band=heart_rate.RESTING_BAND_HZ).bpm
        except Exception:
            bpm = 70.0
        marks = beat_marks(d_b, 200.0, bpm, v2)
        if len(marks) >= MIN_BEATS:
            marks, jitter = align3(d_b, marks, 200.0)
            msec = marks / 200.0
            out["beats"] = {"K": int(len(marks)), "jitter_rms_ms": jitter, **compare(beat_matrix(d_b, 200.0, msec).mean(0), beat_matrix(d_a, 200.0, msec).mean(0))}
    else:                                                                  # ---- B
        pb = band_table(d, valid, fs, BANDS)
        if pb:
            out["bands"] = {"power_um2": pb, "noise_um2": [noise(lo, hi, fs) for lo, hi in BANDS]}
    return out


def f(x, d=1):
    return "–" if x is None else f"{x:.{d}f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(ROOT / "recordings" / "datarec"))
    ap.add_argument("--match", default="FR_L1_")
    ap.add_argument("--out", default=str(ROOT / "results" / "frame_rate"))
    ap.add_argument("--name", default="FR_quickcheck")
    ap.add_argument("--window-s", type=float, default=WIN_S, help="Welch window in seconds (the check asks for 8)")
    a = ap.parse_args()
    global WINDOW_S
    WINDOW_S = a.window_s
    out = Path(a.out)
    folders = [p for p in sorted(Path(a.root).glob("**/*2026[0-9][0-9][0-9][0-9]_[0-9][0-9][0-9][0-9][0-9][0-9]*")) if a.match in p.name and (p / "meta.json").exists()]
    if not folders:
        raise SystemExit(f"no recording with '{a.match}' in its name under {a.root}")
    res = [one(p, out / "quick_cache") for p in folders]
    A = [r for r in res if r["fps"] >= 399]
    B = [r for r in res if r["fps"] < 399]
    names = [f"{lo:g}–{hi:g}" for lo, hi in BANDS]
    L = ["# Kiểm tra nhanh FR_L1_*: có cần lượt 2 không", "",
         f"Ngày chạy: các bản trong `{a.root}` có `{a.match}` trong tên: {len(A)} bản A (400 khung/s), {len(B)} bản B (200 khung/s). Cửa sổ Welch {WINDOW_S:g} s. Chỉ số liệu.", "",
         "## a. Từng bản", "",
         "| Bản | Khung/s | Số khung | Byte mất | Khung theo đồng hồ PC | Giây sạch | Bước nhảy pha | Ngưỡng bước nhảy (µm/khung) |", "|---|---|---|---|---|---|---|---|"]
    for r in res:
        L.append(f"| {r['folder']} | {r['fps']:g} | {r['frames_complete']} | {r['bytes_missing']} | {f(r['frames_by_pc_clock'])} | {f(r['clean_s'])} | {r['jumps']} | {r['jump_threshold_um']:g} |")
    L += ["", "## b. Bản A: công suất 100–200 Hz so với nhiễu máy thu kỳ vọng", "",
          "| Bản | " + " | ".join(f"{lo}–{hi} Hz: đo (µm²) / nhiễu (µm²) / dB" for lo, hi in HIGH_BANDS) + " |", "|---|" + "---|" * 4]
    for r in A:
        h = r.get("high")
        L.append(f"| {r['folder']} | " + (" | ".join(f"{h['power_um2'][i]:.3f} / {h['noise_um2'][i]:.3f} / {f(h['over_noise_db'][i])}" for i in range(4)) if h else "không đủ cửa sổ sạch" + " |" * 3) + " |")
    L += ["", "## c. Bản A đưa về 200 khung/s: lấy mỗi khung thứ hai và lọc chống gập rồi hạ mẫu", "",
          "Công suất phần chênh giữa hai cách (µm²) / tín hiệu cách có lọc trong cùng dải (µm²) / dB:", "",
          "| Bản | " + " | ".join(names) + " (Hz) |", "|---|" + "---|" * len(BANDS)]
    for r in A:
        h = r.get("fold")
        L.append(f"| {r['folder']} | " + (" | ".join(f"{h['difference_um2'][i]:.4f} / {h['signal_um2'][i]:.2f} / {f(h['difference_over_signal_db'][i])}" for i in range(len(BANDS))) if h
                                          else "không đủ cửa sổ sạch" + " |" * (len(BANDS) - 1)) + " |")
    L += ["", "Mẫu nhịp trung bình của hai cách (cách lọc làm mốc):", "",
          "| Bản | K | Lệch rms dịch chuyển (µm) | Lệch rms đạo hàm bậc 2 (µm/s²) | Mẫu nhịp, rms (µm) | |Δt| đỉnh (ms) | |Δt| dốc lên lớn nhất (ms) | |Δt| cực đại đạo hàm bậc 2 (ms) | |Δt| cực tiểu đạo hàm bậc 2 (ms) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in A:
        b = r.get("beats")
        L.append(f"| {r['folder']} | " + (f"{b['K']} | {b['rms_disp_um']:.3f} | {b['rms_acc_um_s2']:.0f} | {b['ref_rms_disp_um']:.0f} | " + " | ".join(f"{abs(b['dt_ms'][k]):.2f}" for k in FEAT)
                                          if b else "không đủ nhịp | | | | | | | ") + " |")
    L += ["", "## d. Bản B (200 khung/s) cạnh bản A đưa về 200 khung/s (cách có lọc)", "",
          "Công suất trong dải (µm²) / nhiễu kỳ vọng (µm²):", "",
          "| Bản | " + " | ".join(names) + " (Hz) |", "|---|" + "---|" * len(BANDS)]
    for r in A:
        h = r.get("to200_filtered")
        L.append(f"| {r['folder']} (A, về 200) | " + (" | ".join(f"{h['power_um2'][i]:.2f} / {h['noise_um2'][i]:.3f}" for i in range(len(BANDS))) if h else "–" + " |" * (len(BANDS) - 1)) + " |")
    for r in B:
        h = r.get("bands")
        L.append(f"| {r['folder']} (B) | " + (" | ".join(f"{h['power_um2'][i]:.2f} / {h['noise_um2'][i]:.3f}" for i in range(len(BANDS))) if h else "không đủ cửa sổ sạch" + " |" * (len(BANDS) - 1)) + " |")
    # e. decision
    why = []
    for r in A:
        h = r.get("high")
        if h:
            why += [f"{r['folder']}: dải {lo}–{hi} Hz cao hơn nhiễu kỳ vọng {h['over_noise_db'][i]:.1f} dB" for i, (lo, hi) in enumerate(HIGH_BANDS)
                    if h["over_noise_db"][i] is not None and h["over_noise_db"][i] >= NOISE_LIMIT_DB]
        h = r.get("fold")
        if h:
            why += [f"{r['folder']}: phần gập ở dải {lo:g}–{hi:g} Hz là {h['difference_over_signal_db'][i]:.1f} dB so với tín hiệu cùng dải"
                    for i, (lo, hi) in enumerate(BANDS) if hi <= LOW_EDGE_HZ and h["difference_over_signal_db"][i] is not None
                    and h["difference_over_signal_db"][i] >= FOLD_LIMIT_DB]
    need = bool(why)
    L += ["", "## e. Quyết định", "",
          f"Điều kiện: một dải 100–200 Hz cao hơn nhiễu kỳ vọng từ {NOISE_LIMIT_DB:g} dB trở lên, hoặc phần gập vào một dải dưới {LOW_EDGE_HZ:g} Hz lớn từ {FOLD_LIMIT_DB:g} dB trở lên so với tín hiệu cùng dải, ở bất kỳ bản A nào."]
    L += ["", *[f"- {x}" for x in why[:40]], "", f"**Cần lượt 2: {'có' if need else 'không'}**"] if A else ["", "Không có bản A trong dữ liệu.", "", "**Cần lượt 2: không xác định (không có bản A)**"]
    text = "\n".join(L) + "\n"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{a.name}.md").write_text(text, encoding="utf-8")
    (out / f"{a.name}.json").write_text(json.dumps({"recordings": res, "need_round_2": need if A else None, "reasons": why}, indent=1, default=float), encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
