"""One recording at a high frame rate, looked at as if it had been taken at lower frame rates. Numbers only.

    python scripts/frame_rate_compare.py --base 400 --match 20261013_13 --name FR_so_sanh_fps
    python scripts/frame_rate_compare.py --base 200 --from-all-json --name FR_so_sanh_fps_200

Front end of scripts/frame_rate_quickcheck.py (load, bridge, site_signal, snr_pv, clean mask). From every recording:
  HW  as a lower frame rate set on the radar: every N-th frame of the bridged chest-bin channels M[:, :, k], then
      slowtime.site_signal again at the new rate (weights, circle centre, unwrapping). Every offset 0 .. N-1; the
      recording's number is the median over the offsets.
  SW  as WaveBP does it: unwrap at the base rate, then scipy.signal.resample_poly of the displacement (padtype "mean").
Base 400: HW N = 2, 3, 4, 6 (200, 133.3, 100, 66.7 frames/s); SW 1/2, 5/16, 1/4, 1/6 (200, 125 = to_125hz, 100, 66.7).
Base 200: HW N = 2, 3 (100, 66.7); SW 5/8, 1/2, 1/3 (125, 100, 66.7).
66.7 stands for 65 (the only rate near it that takes whole frames of 400); 125 cannot be taken as whole frames of 400
(400 / 125 = 3.2), so HW at 125 has only the folding estimate, with 133.3 and 100 HW on either side.
Clean mask: of the base recording (lost frames +-0.25 s, phase steps above the one 0.1 m/s makes +-0.5 s), carried to
the sample times of every variant, the same for all.
Per variant against the base of the same recording:
  bands    power in the bands of frame_rate_analysis plus 100-125 ... 175-200 Hz up to the variant's Nyquist frequency,
           um^2 and dB over the receiver noise expected from the SNR (HW: sigma^2 spread over the new Nyquist band,
           SW: over the base one)
  folding  (1) power of HW minus SW at the same rate, dB against the SW signal of the band; (2) from the base
           spectrum: power above fs/2 that lands in each band when sampled at fs, dB against the signal of the band, and
           the part of it the white receiver noise alone would give. Nothing is known above the base Nyquist frequency.
  unwrap   HW only: steps of (d_HW - d_base at the same frames) above lambda / 4
  vitals   whole bridged recording: vitals.breathing_and_heart, and the tracker heart_rate.estimate on the body bins
  beats    marks once (as quickcheck c), every variant brought back to the base rate with resample_poly, beats cut
           -0.3 .. +0.6 s on that grid; full band and 0.5-15 Hz (Butterworth 4, forward-backward); rms difference of the
           mean beat (um), of its 2nd derivative (um/s^2), correlation, and the shift of four marks (ms)
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
from pathlib import Path
import statistics as st
import sys

import numpy as np
from scipy import ndimage, signal as sps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from radarpipe.dsp import heart_rate, slowtime, vitals  # noqa: E402
from tx_grid_analysis import bridge  # noqa: E402
from frame_rate_analysis import (BANDS, FEATURE_WINDOWS, JUMP_PAD_S, LOST_PAD_S, MIN_BEATS, NEAR_S, WIN_S, align3, band_power,  # noqa: E402
                                 beat_marks, db, dilate, load, psd, refine, snr_pv, starts_in)

ALL_BANDS = (*BANDS, (100, 125), (125, 150), (150, 175), (175, 200))
SPEED_M_S = 0.1
BEAT_S = (-0.3, 0.6)
BEAT_BAND_HZ = (0.5, 15.0)
EDGE_S = 3.0                                # beats nearer than this to either end of the recording are left out of the mean beats
FEAT = ("peak", "upslope", "acc_max", "acc_min")
PLANS = {400: {"hw": (2, 3, 4, 6), "sw": ((1, 2), (5, 16), (1, 4), (1, 6)), "fold": (200.0, 400 / 3, 125.0, 100.0, 400 / 6, 65.0)},
         200: {"hw": (2, 3), "sw": ((5, 8), (1, 2), (1, 3)), "fold": (125.0, 100.0, 200 / 3, 65.0)}}
CONFIG_FPS = (400.0, 200.0, 400 / 3, 125.0, 100.0, 400 / 6, 65.0)


def rate_name(fs: float) -> str:
    return f"{fs:.1f}".rstrip("0").rstrip(".").replace(".", ",")


# ------------------------------------------------------------------ pieces
def bands_for(fs: float) -> list:
    """ALL_BANDS up to the Nyquist frequency of fs: the band that holds it is cut there, the ones above it are None."""
    ny = fs / 2
    return [None if lo >= ny - 1e-6 else (lo, min(hi, ny)) for lo, hi in ALL_BANDS]


def band_table(d: np.ndarray, valid: np.ndarray, fs: float) -> list:
    """Power in bands_for(fs) (um^2); None for a band beyond the Nyquist frequency or when there are fewer than 2 clean windows."""
    n = int(WIN_S * fs)
    starts = starts_in(valid[:len(d)], n, n // 2)
    if len(starts) < 2:
        return [None] * len(ALL_BANDS)
    f, P = psd(d, starts, fs, n)
    return [None if b is None else band_power(f, P, b[0], b[1], b[1] >= fs / 2 - 1e-6) for b in bands_for(fs)]


def noise_table(sigma: float, fs_band: float, fs_noise: float) -> list:
    """Receiver noise expected in bands_for(fs_band) when sigma^2 is spread evenly over 0 .. fs_noise / 2 (um^2)."""
    return [None if b is None else float(sigma ** 2 * (b[1] - b[0]) / (fs_noise / 2)) for b in bands_for(fs_band)]


def ratio_db(a: list, b: list) -> list:
    return [db(x / y) if x is not None and y is not None and y > 0 and x > 0 else None for x, y in zip(a, b)]


def valid_at(valid0: np.ndarray, n: int, fs: float, fs0: float, start: int = 0) -> np.ndarray:
    idx = np.minimum(start + np.round(np.arange(n) * fs0 / fs).astype(int), len(valid0) - 1)
    return valid0[idx]


def fold_estimate(f: np.ndarray, P: np.ndarray, fs_t: float, noise_psd: float) -> dict:
    """From the base spectrum: power above fs_t / 2 that lands in each band when sampled at fs_t, against the signal of the band."""
    df = f[1] - f[0]
    alias = np.abs(f - np.round(f / fs_t) * fs_t)
    above = f > fs_t / 2
    total, noise = [], []
    for b in bands_for(fs_t):
        if b is None:
            total.append(None), noise.append(None)
            continue
        lo, hi = b
        inside = (f >= lo) & (f < hi) & ~above
        landed = above & (alias >= lo) & (alias < hi)
        sig = P[inside].sum() * df
        total.append(db(P[landed].sum() * df / sig) if sig > 0 and landed.any() else None)
        noise.append(db(noise_psd * landed.sum() * df / sig) if sig > 0 and landed.any() else None)
    return {"total_db": total, "noise_only_db": noise}


def vital_numbers(d_um: np.ndarray, body: np.ndarray, fs: float, lam: float) -> dict:
    v = vitals.breathing_and_heart(d_um / 1e3, fs)
    out = {"breath_bpm": v.breath.bpm, "breath_conf": v.breath.confidence, "heart_bpm": v.heart.bpm, "heart_conf": v.heart.confidence,
           "tracker_bpm": None, "tracker_conf": None}
    try:
        est = heart_rate.estimate(body, fs, lam, band=heart_rate.RESTING_BAND_HZ)
        if est is not None:
            out["tracker_bpm"], out["tracker_conf"] = est.bpm, est.confidence
    except Exception:
        pass
    return out


def features(T: np.ndarray, u: np.ndarray, near: dict | None = None) -> dict:
    dt = u[1] - u[0]
    v = np.gradient(T, dt)
    a = np.gradient(v, dt)
    out = {}
    for name, y in (("peak", T), ("upslope", v), ("acc_max", a), ("acc_min", -a)):
        lo, hi = FEATURE_WINDOWS[name] if near is None else (near[name] - NEAR_S, near[name] + NEAR_S)
        sel = np.flatnonzero((u >= lo) & (u <= hi))
        i = int(np.argmax(y[sel]))
        out[name] = float(u[0] + (sel[0] + refine(y[sel], i)) * dt)
    return out


class Beats:
    """Beat marks of one recording (seconds from the first analysed frame) and the mean beats of the base on its own grid."""

    def __init__(self, fs0: float, msec: np.ndarray):
        self.fs0, self.msec = fs0, msec
        self.off = np.arange(int(round(BEAT_S[0] * fs0)), int(round(BEAT_S[1] * fs0)))
        self.u = self.off / fs0
        self.sos = sps.butter(4, [BEAT_BAND_HZ[0] / (fs0 / 2), BEAT_BAND_HZ[1] / (fs0 / 2)], "band", output="sos")
        self.ref = {}

    def mean_beats(self, series: np.ndarray, shift: int = 0) -> dict:
        """series on the base grid, its sample j at base frame shift + j -> {"full": mean beat, "band": mean beat of 0.5-15 Hz}"""
        out = {}
        for tag, x in (("full", series), ("band", sps.sosfiltfilt(self.sos, series))):
            coords = self.msec[:, None] * self.fs0 - shift + self.off[None, :]
            seg = ndimage.map_coordinates(x, [coords.ravel()], order=3, mode="nearest").reshape(len(self.msec), len(self.off))
            out[tag] = sps.detrend(seg, axis=1).mean(0)
        return out

    def compare(self, ref: np.ndarray, other: np.ndarray) -> dict:
        dt = 1 / self.fs0
        a_ref, a_oth = np.gradient(np.gradient(ref, dt), dt), np.gradient(np.gradient(other, dt), dt)
        fr = features(ref, self.u)
        fo = features(other, self.u, near=fr)
        return {"rms_disp_um": float(np.sqrt(np.mean((other - ref) ** 2))), "rms_acc_um_s2": float(np.sqrt(np.mean((a_oth - a_ref) ** 2))),
                "corr": float(np.corrcoef(ref, other)[0, 1]), "one_minus_corr": float(1 - np.corrcoef(ref, other)[0, 1]),
                "ref_rms_disp_um": float(np.sqrt(np.mean(ref ** 2))), "ref_rms_acc_um_s2": float(np.sqrt(np.mean(a_ref ** 2))),
                **{f"dt_{k}_ms": abs(fo[k] - fr[k]) * 1e3 for k in FEAT}}


def reduce(items: list):
    """Median over a list of equal structures (dict / list / number / None)."""
    items = [x for x in items if x is not None]
    if not items:
        return None
    if isinstance(items[0], dict):
        return {k: reduce([x.get(k) for x in items]) for k in items[0]}
    if isinstance(items[0], (list, tuple)):
        return [reduce([x[i] for x in items]) for i in range(len(items[0]))]
    return float(st.median(items))


# ------------------------------------------------------------------ one recording
def one(folder: Path, cache_dir: Path, base: int) -> dict:
    rec, M, bad, k, Rn, L = load(folder, cache_dir)
    cfg = rec.config
    fs0, lam = cfg.frame_rate_hz, cfg.wavelength_m
    if abs(fs0 - base) > 1:
        return {"folder": folder.name, "skipped": f"frame rate {fs0:g}, not {base}"}
    plan = PLANS[base]
    C = M.shape[1]
    Mk = bridge(M[:, :, k].astype(np.complex128), bad)
    b0, b1 = heart_rate.body_bins(k, M.shape[2])
    body = bridge(M[:, :, b0:b1].astype(np.complex128), bad)
    pv = snr_pv(M[~bad][:, :, k].astype(np.complex128), Rn, L, slice(0, C))
    sigma = 1e6 * lam / (4 * np.pi) / np.sqrt(2 * pv)
    z0, centre0, _, d0_mm, _ = slowtime.site_signal(Mk, lam)
    d0 = d0_mm * 1e3
    thr = SPEED_M_S / fs0 * 1e6
    big = np.flatnonzero(np.abs(np.diff(d0)) > thr)
    jump = np.zeros(len(d0), bool)
    jump[big] = jump[big + 1] = True
    valid0 = ~(dilate(bad, int(LOST_PAD_S * fs0)) | dilate(jump, int(JUMP_PAD_S * fs0)))
    quarter = lam / 4 * 1e6
    out = {"folder": folder.name, "fps": fs0, "frames": int(len(d0)), "lost_frames": int(bad.sum()), "jumps": int(len(big)), "clean_s": float(valid0.sum() / fs0),
           "snr_combined_db": db(pv), "sigma_um": float(sigma), "chest_bin": int(k), "variants": {}, "fold_estimate": {}}

    # ---- beat marks, once
    beats = None
    if base == 400:
        z_b = sps.resample_poly(z0, 1, 2, padtype="mean")[:len(z0[::2])]
        d_b = sps.detrend(slowtime.displacement_mm(z_b, lam, centre0)) * 1e3
        v_b, fs_b = valid0[::2][:len(d_b)], 200.0
    else:
        d_b, v_b, fs_b = d0, valid0, fs0
    base_vit = vital_numbers(d0, body, fs0, lam)
    bpm = base_vit["tracker_bpm"] or 70.0
    marks = beat_marks(d_b, fs_b, bpm, v_b)
    if len(marks) >= MIN_BEATS:
        marks, jitter = align3(d_b, marks, fs_b)
        msec = marks / fs_b
        inner = msec[(msec >= EDGE_S) & (msec <= len(d0) / fs0 - EDGE_S)]     # away from the ends: transients of resample_poly and of the 0.5 Hz filter
        out["beats"] = {"K": int(len(inner)), "K_marked": int(len(marks)), "jitter_rms_ms": jitter, "bpm": bpm}
        if len(inner) >= MIN_BEATS:
            beats = Beats(fs0, inner)
            beats.ref = beats.mean_beats(d0)
        else:
            out["beats"]["why"] = f"fewer than {MIN_BEATS} clean beats away from the ends"
    else:
        out["beats"] = {"K": int(len(marks)), "why": f"fewer than {MIN_BEATS} clean beats"}

    def beat_cmp(series_on_base_grid: np.ndarray, shift: int = 0):
        if beats is None:
            return None
        got = beats.mean_beats(series_on_base_grid, shift)
        return {tag: beats.compare(beats.ref[tag], got[tag]) for tag in ("band", "full")}

    # ---- base
    pw = band_table(d0, valid0, fs0)
    nz = noise_table(sigma, fs0, fs0)
    out["variants"][f"{rate_name(fs0)} gốc"] = {"fs": fs0, "kind": "base", "power_um2": pw, "noise_um2": nz, "over_noise_db": ratio_db(pw, nz),
                                                 "vitals": base_vit, "beat": beat_cmp(d0)}
    n0 = int(WIN_S * fs0)
    st0 = starts_in(valid0, n0, n0 // 2)
    if len(st0) >= 2:
        f0, P0 = psd(d0, st0, fs0, n0)
        for fs_t in plan["fold"]:
            out["fold_estimate"][rate_name(fs_t)] = fold_estimate(f0, P0, fs_t, sigma ** 2 / (fs0 / 2))

    # ---- SW
    sw_at = {}
    for up, down in plan["sw"]:
        fs = fs0 * up / down
        d = sps.resample_poly(d0, up, down, padtype="mean")
        pw = band_table(d, valid_at(valid0, len(d), fs, fs0), fs)
        back = Fraction(down, up)
        nz = noise_table(sigma, fs, fs0)
        v = {"fs": fs, "kind": "SW", "ratio": [up, down], "power_um2": pw, "noise_um2": nz, "over_noise_db": ratio_db(pw, nz),
             "vitals": vital_numbers(d, sps.resample_poly(body, up, down, axis=0, padtype="mean"), fs, lam),
             "beat": beat_cmp(sps.resample_poly(d, back.numerator, back.denominator, padtype="mean"))}
        out["variants"][f"{rate_name(fs)} SW"] = v
        sw_at[round(fs, 3)] = (up, down)

    # ---- HW
    for N in plan["hw"]:
        fs = fs0 / N
        per_offset = []
        nz = noise_table(sigma, fs, fs)
        for o in range(N):
            d = slowtime.site_signal(Mk[o::N], lam)[3] * 1e3
            val = valid0[o::N][:len(d)]
            pw = band_table(d, val, fs)
            ref = d0[o::N][:len(d)]
            steps = int(np.count_nonzero(np.abs(np.diff(d - ref)) > quarter))
            v = {"power_um2": pw, "over_noise_db": ratio_db(pw, nz),
                 "unwrap": {"steps": steps, "per_min": steps / (len(d) / fs / 60)},
                 "vitals": vital_numbers(d, body[o::N], fs, lam),
                 "beat": beat_cmp(sps.resample_poly(d, N, 1, padtype="mean"), shift=o)}
            if round(fs, 3) in sw_at:                                       # folding (1): HW minus SW at the same sample times
                sw = sps.resample_poly(d0[o:], 1, N, padtype="mean")
                m = min(len(sw), len(d))
                pe, ps = band_table(d[:m] - sw[:m], val[:m], fs), band_table(sw[:m], val[:m], fs)
                v["fold1"] = {"difference_um2": pe, "over_signal_db": ratio_db(pe, ps)}
            per_offset.append(v)
        out["variants"][f"{rate_name(fs)} HW"] = {"fs": fs, "kind": "HW", "N": N, "noise_um2": nz, **reduce(per_offset),
                                                  "unwrap_per_offset": [p["unwrap"]["steps"] for p in per_offset]}
    return out


# ------------------------------------------------------------------ report
def cell(xs: list, d: int = 1, why: str = "–") -> str:
    xs = [x for x in xs if x is not None]
    if not xs:
        return why
    if d < 0:                                                               # scientific, -d significant digits
        return f"{st.median(xs):.{-d - 1}e} ({min(xs):.{-d - 1}e} … {max(xs):.{-d - 1}e})"
    return f"{st.median(xs):.{d}f} ({min(xs):.{d}f} … {max(xs):.{d}f})"


def get(r: dict, *path):
    for p in path:
        r = r.get(p) if isinstance(r, dict) else (r[p] if isinstance(r, list) and isinstance(p, int) and p < len(r) else None)
        if r is None:
            return None
    return r


def report(res: list, base: int, lam: float, title: str, source: str) -> str:
    good = [r for r in res if "variants" in r]
    v0 = good[0]["variants"]
    base_name = next(iter(v0))
    names = [base_name] + sorted((n for n in v0 if n != base_name), key=lambda n: (-round(v0[n]["fs"], 3), v0[n]["kind"]))
    bn = [f"{lo:g}–{hi:g}".replace(".", ",") for lo, hi in ALL_BANDS]
    top = base / 2
    cols = [i for i, (lo, hi) in enumerate(ALL_BANDS) if hi <= top + 1e-6]
    L = [f"# {title}", "", f"{source} Gốc {base} khung/s; n = {len(good)} bản. Mỗi ô: trung vị (nhỏ nhất … lớn nhất) qua các bản; số từng bản trong tệp .json. Chỉ số liệu, không kết luận.", "",
         "HW = lấy 1 trong N khung của các kênh ở bin ngực rồi kết hợp kênh, tìm tâm và giải pha lại ở fps mới (mọi offset, trung vị theo offset). "
         "SW = giải pha ở fps gốc rồi `resample_poly` dịch chuyển (padtype mean).", ""]
    skipped = [r for r in res if "variants" not in r]
    if skipped:
        L += [f"Bản bị bỏ: {len(skipped)} ({'; '.join(sorted({r.get('skipped', '?') for r in skipped}))}).", ""]

    # ---- table 0
    L += ["## Bảng 0. Tham số cấu hình theo fps (tính, không đo)", "",
          "| fps | Chu kỳ khung (ms) | Nyquist (Hz) | Tốc độ ngực tối đa để giải pha đúng, λ/4 × fps (m/s) | Dữ liệu 1TX × 4 (MB/s) | Dữ liệu 3TX × 4 (MB/s) | Duty 1TX × 4 (%) | Duty 3TX × 4 (%) | Nhiễu máy thu kỳ vọng so với 400 fps, 10·log10(400/fps) (dB) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for fps in CONFIG_FPS:
        L.append(f"| {rate_name(fps)} | {1000 / fps:.2f} | {fps / 2:.1f} | {lam / 4 * fps:.3f} | {16384 * fps / 1e6:.2f} | {49152 * fps / 1e6:.2f} | "
                 f"{4 * 70e-6 * fps * 100:.1f} | {12 * 70e-6 * fps * 100:.1f} | {10 * np.log10(400 / fps):+.2f} |")
    L += ["", f"λ = {lam * 1e3:.4f} mm (từ cfg của bản thu); λ/4 = {lam / 4 * 1e3:.3f} mm. Dung lượng khung 16 384 byte (1TX × 4) và 49 152 byte (3TX × 4); chirp 70 µs. "
          "66,7 fps thay cho 65 fps ở các bảng đo vì là mức gần nhất lấy được khung nguyên từ 400 fps.", ""]

    # ---- table 1a
    vit = lambda r, n, key: get(r, "variants", n, "vitals", key)
    dv = lambda r, n, key: None if vit(r, n, key) is None or vit(r, base_name, key) is None else vit(r, n, key) - vit(r, base_name, key)
    L += ["## Bảng 1a. Giải pha sai và dấu hiệu sống (cả bản đã nối khung mất)", "",
          f"Bước giải pha sai: số bước của (d_HW − d_gốc tại cùng khung) lớn hơn λ/4 = {lam / 4 * 1e3:.3f} mm; chỉ có ở HW. "
          "Nhịp thở và nhịp tim (phổ) từ `vitals.breathing_and_heart`; nhịp tim (tracker) từ `heart_rate.estimate` trên các bin thân. Δ = hiệu so với bản gốc của cùng bản ghi.", "",
          "Số bản có ít nhất một bước giải pha sai (ở bất kỳ offset nào): "
          + "; ".join(f"{n}: {sum(1 for r in good if any(get(r, 'variants', n, 'unwrap_per_offset') or []))} / {len(good)}" for n in names if v0[n]["kind"] == "HW") + ".", "",
          "| Biến thể | Giải pha sai (số bước) | Số bước/phút | Nhịp thở (lần/phút) | Δ nhịp thở | Nhịp tim, phổ (lần/phút) | Δ | Confidence, phổ | Nhịp tim, tracker (lần/phút) | Δ | Confidence, tracker |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for n in names:
        hw = good[0]["variants"][n]["kind"] == "HW"
        L.append(f"| {n} | " + (cell([get(r, "variants", n, "unwrap", "steps") for r in good], 0) if hw else "không áp dụng") + " | " +
                 (cell([get(r, "variants", n, "unwrap", "per_min") for r in good], 1) if hw else "không áp dụng") + " | " +
                 f"{cell([vit(r, n, 'breath_bpm') for r in good])} | {cell([dv(r, n, 'breath_bpm') for r in good], 2) if n != base_name else '0'} | "
                 f"{cell([vit(r, n, 'heart_bpm') for r in good])} | {cell([dv(r, n, 'heart_bpm') for r in good], 2) if n != base_name else '0'} | {cell([vit(r, n, 'heart_conf') for r in good], 2)} | "
                 f"{cell([vit(r, n, 'tracker_bpm') for r in good], 1, 'không ước lượng được')} | {cell([dv(r, n, 'tracker_bpm') for r in good], 2, 'không ước lượng được') if n != base_name else '0'} | "
                 f"{cell([vit(r, n, 'tracker_conf') for r in good], 2, 'không ước lượng được')} |")
    L += [""]

    # ---- tables 1b, 1c
    kk = [get(r, "beats", "K") for r in good]
    for tag, head in (("band", "## Bảng 1b. Mẫu nhịp, dải 0,5–15 Hz (Butterworth bậc 4, lọc xuôi ngược)"), ("full", "## Bảng 1c. Mẫu nhịp, toàn dải")):
        L += [head, "",
              f"Mốc nhịp lấy một lần cho mỗi bản (đỉnh dải 0,8–3 Hz, tinh chỉnh 5–25 Hz như A3), dùng chung cho mọi biến thể; mọi biến thể đưa về lưới {base} Hz bằng `resample_poly`, nhịp cắt −0,3…+0,6 s. "
              f"Số bản đủ nhịp (K ≥ {MIN_BEATS}): {sum(1 for r in good if get(r, 'variants', names[1], 'beat') is not None)} / {len(good)}; các bản còn lại không vào bảng này. "
              f"Số nhịp K = {cell(kk, 0)} (đã bỏ các nhịp cách hai đầu bản ghi dưới {EDGE_S:g} s: đuôi quá độ của `resample_poly` và của bộ lọc 0,5 Hz). "
              "So với mẫu nhịp của bản gốc; giờ của cực trị tìm trong ±50 ms quanh giờ ở bản gốc."
              + (" Toàn dải: đạo hàm bậc 2 gồm cả nhiễu tới Nyquist của lưới gốc." if tag == "full" else "")
              + f" Mẫu nhịp của bản gốc: rms dịch chuyển {cell([get(r, 'variants', names[1], 'beat', tag, 'ref_rms_disp_um') for r in good], 1)} µm, "
              f"rms đạo hàm bậc 2 {cell([get(r, 'variants', names[1], 'beat', tag, 'ref_rms_acc_um_s2') for r in good], 0)} µm/s².", "",
              "| Biến thể | Lệch rms dịch chuyển (µm) | Lệch rms đạo hàm bậc 2 (µm/s²) | 1 − tương quan | Lệch giờ đỉnh (ms) | Lệch giờ dốc lên lớn nhất (ms) | Lệch giờ cực đại đạo hàm bậc 2 (ms) | Lệch giờ cực tiểu đạo hàm bậc 2 (ms) |",
              "|---|---|---|---|---|---|---|---|"]
        for n in names[1:]:
            c = lambda key, d=3: cell([get(r, "variants", n, "beat", tag, key) for r in good], d, "không đủ nhịp")
            L.append(f"| {n} | {c('rms_disp_um')} | {c('rms_acc_um_s2', 0)} | {c('one_minus_corr', -2)} | " +" | ".join(c(f"dt_{k}_ms", 2) for k in FEAT) + " |")
        L += [""]

    # ---- table 2
    L += ["## Bảng 2a. Công suất theo dải (µm²), trung vị", "",
          "Ô trống (–): dải nằm trên Nyquist của biến thể. Dải chứa Nyquist của biến thể bị cắt tại Nyquist (133,3 fps: 62,5–66,7 Hz; 100 fps: 45–50 Hz; 66,7 fps: 30–33,3 Hz; 65 fps: 30–32,5 Hz); "
          "nhiễu kỳ vọng và tín hiệu cùng dải ở các bảng sau tính trên đúng phần dải đó.", "",
          "| Biến thể | " + " | ".join(bn[i] for i in cols) + " (Hz) |", "|---|" + "---|" * len(cols)]
    for n in names:
        L.append(f"| {n} | " + " | ".join((lambda xs: "–" if not xs else f"{st.median(xs):.3g}")([x for x in (get(r, "variants", n, "power_um2", i) for r in good) if x is not None]) for i in cols) + " |")
    L += ["", "## Bảng 2b. Công suất so với nhiễu máy thu kỳ vọng (dB)", "",
          "Nhiễu kỳ vọng: σ² × bề rộng dải / (fs/2), σ suy ra từ SNR (`snr_pv`); HW dùng fs của biến thể, SW và bản gốc dùng fs gốc.", "",
          "| Biến thể | " + " | ".join(bn[i] for i in cols) + " (Hz) |", "|---|" + "---|" * len(cols)]
    for n in names:
        L.append(f"| {n} | " + " | ".join(cell([get(r, "variants", n, "over_noise_db", i) for r in good]) for i in cols) + " |")
    pairs = [n for n in names if good[0]["variants"][n]["kind"] == "HW" and get(good[0], "variants", n, "fold1") is not None]
    L += ["", "## Bảng 2c. Phần gập (1): công suất của HW − SW cùng fps so với tín hiệu SW cùng dải (dB)", "",
          "| fps | " + " | ".join(bn[i] for i in cols) + " (Hz) |", "|---|" + "---|" * len(cols)]
    for n in pairs:
        L.append(f"| {n.replace(' HW', '')} | " + " | ".join(cell([get(r, "variants", n, "fold1", "over_signal_db", i) for r in good]) for i in cols) + " |")
    rates = list(good[0]["fold_estimate"])
    for key, head in (("total_db", "## Bảng 2d. Phần gập (2), ước tính từ phổ gốc: công suất ở trên fs/2 gập về từng dải, so với tín hiệu cùng dải (dB)"),
                      ("noise_only_db", "## Bảng 2e. Phần gập (2), riêng phần nhiễu máy thu (phổ trắng σ²/(fs gốc/2)) gập về từng dải, so với tín hiệu cùng dải (dB)")):
        L += ["", head, "", f"Phổ trên {base / 2:g} Hz (Nyquist của bản gốc) không biết; phần gập từ trên đó không có trong ước tính này. "
              "Ô (–) ở dải dưới Nyquist của mức lấy mẫu: không có tần số nào của phổ gốc gập về dải đó.", "",
              "| Lấy mẫu ở (fps) | " + " | ".join(bn[i] for i in cols) + " (Hz) |", "|---|" + "---|" * len(cols)]
        for rt in rates:
            L.append(f"| {rt} | " + " | ".join(cell([get(r, "fold_estimate", rt, key, i) for r in good]) for i in cols) + " |")
    L += ["", "## Bảng 2f. So (1) với (2) ở các mức có cả hai (dB, trung vị)", "",
          "| fps | Dải (Hz) | (1) HW − SW | (2) ước tính từ phổ gốc | (2) riêng nhiễu máy thu |", "|---|---|---|---|---|"]
    for n in pairs:
        rt = n.replace(" HW", "")
        for i in cols:
            a = [x for x in (get(r, "variants", n, "fold1", "over_signal_db", i) for r in good) if x is not None]
            b = [x for x in (get(r, "fold_estimate", rt, "total_db", i) for r in good) if x is not None]
            c = [x for x in (get(r, "fold_estimate", rt, "noise_only_db", i) for r in good) if x is not None]
            if a or b:
                m = lambda xs: f"{st.median(xs):.1f}" if xs else "–"
                L.append(f"| {rt} | {bn[i]} | {m(a)} | {m(b)} | {m(c)} |")
    L += ["", "## Từng bản", "", "| Bản | Khung phân tích | Khung mất | Bước nhảy pha | Giây sạch | SNR gộp (dB) | σ (µm) | K |", "|---|---|---|---|---|---|---|---|"]
    for r in good:
        L.append(f"| {r['folder']} | {r['frames']} | {r['lost_frames']} | {r['jumps']} | {r['clean_s']:.1f} | {r['snr_combined_db']:.1f} | {r['sigma_um']:.3f} | {get(r, 'beats', 'K')} |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=int, choices=(400, 200), default=400)
    ap.add_argument("--root", default=str(ROOT / "recordings" / "datarec"))
    ap.add_argument("--match", default="20261013_13")
    ap.add_argument("--from-all-json", action="store_true", help="the recordings of results/frame_rate/all.json (base 200)")
    ap.add_argument("--out", default=str(ROOT / "results" / "frame_rate"))
    ap.add_argument("--name", default="FR_so_sanh_fps")
    a = ap.parse_args()
    out, root = Path(a.out), Path(a.root)
    if a.from_all_json:
        where = {p.name[p.name.index("2026"):]: p for p in root.glob("**/*2026[0-9][0-9][0-9][0-9]_[0-9][0-9][0-9][0-9][0-9][0-9]*")}
        folders = [where[r["folder"]] for r in json.loads((out / "all.json").read_text(encoding="utf-8"))["recordings"]]
        cache, source = out / "cache", f"Dữ liệu: các bản trong `results/frame_rate/all.json` ({len(folders)} bản, lưới TX × loop và HPF A/B/C, mọi kênh)."
    else:
        folders = [p for p in sorted(root.glob("**/*2026[0-9][0-9][0-9][0-9]_[0-9][0-9][0-9][0-9][0-9][0-9]*")) if a.match in p.name and (p / "meta.json").exists()]
        cache, source = out / "quick_cache", f"Dữ liệu: `recordings/datarec`, các bản có `{a.match}` trong tên."
    if not folders:
        raise SystemExit("no recording")
    part = out / f"{a.name}_parts"
    part.mkdir(parents=True, exist_ok=True)
    res = []
    for p in folders:
        f = part / f"{p.name}.json"
        if f.exists():
            res.append(json.loads(f.read_text(encoding="utf-8")))
            continue
        print("analysing", p.name, flush=True)
        r = one(p, cache, a.base)
        f.write_text(json.dumps(r, indent=1, default=float), encoding="utf-8")
        res.append(json.loads(f.read_text(encoding="utf-8")))
    from radarpipe.io.recording import Recording
    lam = Recording.load(folders[0]).config.wavelength_m
    title = "So sánh 400 / 200 / 125 / 65 fps từ các bản thu 400 fps" if a.base == 400 else "So sánh 200 / 125 / 100 / 66,7 fps từ các bản thu 200 fps"
    text = report(res, a.base, lam, title, source)
    (out / f"{a.name}.md").write_text(text, encoding="utf-8")
    (out / f"{a.name}.json").write_text(json.dumps({"base": a.base, "bands_hz": ALL_BANDS, "recordings": res}, indent=1, default=float), encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
