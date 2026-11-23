"""TDM timing and fixed channel weights on the recorded TX x loops set (no new recording).

    python scripts/tx_tdm_weights.py [recordings/datarec] [--out results/tx_tdm_weights] [--only 3TX]

Front end as scripts/tx_grid_analysis.py: range FFT, mean over the loops of each TX, chest bin = most moving power in
0.30-0.70 m, frames with lost packets bridged. Per recording, on the complex chest-bin series of the T*R channels:

  TDM     In a frame the chirps of the slots after the first start 70 us, 140 us later (slot s: s x chirp period). The
          series of every channel of slot s is moved back by s x chirp period (a fractional delay by a phase ramp in
          frequency, mean kept) and the channels are combined as usual. The chest displacement made so is compared with
          the one made without the shift, in the same recording: rms of the difference (0.8-3 Hz, 0.8-10 Hz, 0.1-0.5 Hz)
          and the time of every heart-band peak (parabolic peak interpolation, ms). Only for recordings with 2 or 3 TX.
  weights One set of weights for the whole recording (principal vector, what tx_grid_analysis uses) against a set chosen
          again for every 8-s window (step 4 s):
          - cosine between each window's weights and the recording's;
          - the chest displacement made with each window's weights over the whole recording against the one made with
            the recording's weights (rms of the difference 0.8-3 Hz): how far the choice of weights moves the waveform;
          - a stream made of the middle 4 s of each window's own displacement (0.8-8 Hz) against the same cut from the
            fixed weights: beat consistency (beats() of tx_test_extra) and the step at the joins;
          - weights from the first 20 s only, applied to the rest, against the recording's weights.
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
from radarpipe.dsp import slowtime  # noqa: E402
from radarpipe.dsp.filters import bandpass  # noqa: E402
from radarpipe.dsp.spectral import range_fft, split_tx  # noqa: E402
from radarpipe.io.recording import ADC_FILE, Recording, decode_complex_2lane  # noqa: E402
from tx_grid_analysis import GATE_M, MAX_M, SKIP_S, ZERO_RUN, bridge, wanted  # noqa: E402
from tx_test_extra import beats  # noqa: E402

WINDOW_S, STEP_S, CAL_S, TRIM_S = 8.0, 4.0, 20.0, 1.0
HB, WIDE, BREATH = (0.8, 3.0), (0.8, 10.0), (0.1, 0.5)


def load(folder: Path, cache_dir: Path):
    """(recording, M [frame, tx*rx, bin up to the gate + 4], lost-frame mask, chest bin); cached as npz."""
    rec = Recording.load(folder)
    cache = cache_dir / f"{folder.name}.npz"
    if cache.exists():
        d = np.load(cache)
        return rec, d["M"], d["bad"], int(d["k"])
    cfg = rec.config
    fs, T, R = cfg.frame_rate_hz, len(cfg.tx_order), cfg.num_rx
    nb = int(cfg.range_bin(MAX_M)) + 1
    lo, hi = cfg.bin_gate(*GATE_M)
    keep = hi + 4
    per_frame = cfg.bytes_per_frame // 2
    chunk = max(20, 3000 // cfg.chirps_per_frame)
    parts, bads = [], []
    with (folder / ADC_FILE).open("rb") as fh:
        for first in range(int(SKIP_S * fs), rec.num_frames, chunk):
            n = min(chunk, rec.num_frames - first)
            fh.seek(first * cfg.bytes_per_frame)
            raw = np.fromfile(fh, dtype="<i2", count=n * per_frame)
            n = len(raw) // per_frame
            if not n:
                break
            raw = raw[:n * per_frame]
            bads.append((raw.reshape(n, -1, ZERO_RUN) == 0).all(-1).any(-1))        # the hole of a lost packet
            cube = decode_complex_2lane(raw, cfg.sample_swap == 1).reshape(n, cfg.chirps_per_frame, R, cfg.num_samples)
            x = range_fft(split_tx(cube, cfg.chirps_per_loop), nb)                 # [frame, loop, tx, rx, bin]
            parts.append(x.mean(1)[..., :keep].reshape(n, T * R, keep).astype(np.complex64))
    M, bad = np.concatenate(parts), np.concatenate(bads)
    Mg = M[~bad]
    move = (np.abs(Mg - Mg.mean(0)) ** 2).mean((0, 1))
    k = lo + int(np.argmax(move[lo:hi + 1]))
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(cache, M=M, bad=bad, k=k)
    return rec, M, bad, k


def frac_delay(x: np.ndarray, d: float) -> np.ndarray:
    """y[n] = x[n - d] for a fractional d (samples), x [frame, ch] complex; mean kept, phase ramp in frequency."""
    mean = x.mean(0)
    f = np.fft.fftfreq(len(x))
    return np.fft.ifft(np.fft.fft(x - mean, axis=0) * np.exp(-2j * np.pi * f * d)[:, None], axis=0) + mean


def displacement_with(M: np.ndarray, w: np.ndarray, lam: float) -> np.ndarray:
    """Chest displacement (um) from channels [frame, ch] combined with the weights w (as slowtime.site_signal does)."""
    z = M @ w.conj()
    centre, _ = slowtime.circle_fit(z)
    return sps.detrend(slowtime.displacement_mm(z, lam, centre)) * 1e3


def rms(y: np.ndarray, fs: float, band: tuple, trim: int) -> float:
    return float(np.sqrt(np.mean(bandpass(y, fs, band)[trim:len(y) - trim] ** 2)))


def corr(a: np.ndarray, b: np.ndarray, fs: float, band: tuple, trim: int) -> float:
    return float(np.corrcoef(bandpass(a, fs, band)[trim:len(a) - trim], bandpass(b, fs, band)[trim:len(b) - trim])[0, 1])


def peak_times_ms(a: np.ndarray, b: np.ndarray, fs: float, bpm: float, trim: int) -> np.ndarray:
    """Time of every heart-band peak of a, and of the nearest peak of b, parabolic interpolation: b - a in ms."""
    ha, hb_ = bandpass(a, fs, HB), bandpass(b, fs, HB)
    f = bpm / 60.0
    peaks, _ = sps.find_peaks(ha, distance=max(1, int(0.7 * fs / f)))

    def refine(y, p):
        lo = max(p - 2, 1)
        q = lo + int(np.argmax(y[lo:p + 3]))
        y0, y1, y2 = y[q - 1], y[q], y[q + 1]
        den = y0 - 2 * y1 + y2
        return q + (0.5 * (y0 - y2) / den if den else 0.0)

    peaks = peaks[(peaks > trim) & (peaks < len(a) - trim)]
    return np.array([(refine(hb_, p) - refine(ha, p)) / fs * 1e3 for p in peaks])


def tdm(Mk: np.ndarray, cfg, lam: float, bpm: float) -> dict:
    fs, R = cfg.frame_rate_hz, cfg.num_rx
    slots = [cfg.tx_per_chirp.index(tx) for tx in cfg.tx_order]
    delay_us = [s * cfg.chirp_period_s * 1e6 for s in slots]
    if len(slots) < 2:
        return {}
    shifted = Mk.copy()
    for t, s in enumerate(slots):
        if s:
            shifted[:, t * R:(t + 1) * R] = frac_delay(Mk[:, t * R:(t + 1) * R], s * cfg.chirp_period_s * fs)
    z0, c0, r0, d0, w0 = slowtime.site_signal(Mk, lam)
    d1 = slowtime.site_signal(shifted, lam)[3]
    d0, d1 = d0 * 1e3, d1 * 1e3
    trim = int(TRIM_S * fs) * 2
    dt = peak_times_ms(d0, d1, fs, bpm, trim)
    weight = np.abs(w0) ** 2
    weight = weight / weight.sum()
    expected = float(sum(weight[t * R:(t + 1) * R].sum() * delay_us[t] for t in range(len(slots))))
    return {"delay_us": delay_us, "weighted_delay_us": expected,
            "diff_hb_um": rms(d0 - d1, fs, HB, trim), "diff_wide_um": rms(d0 - d1, fs, WIDE, trim),
            "diff_breath_um": rms(d0 - d1, fs, BREATH, trim), "heart_um": rms(d0, fs, HB, trim),
            "corr_hb": corr(d0, d1, fs, HB, trim),
            "peaks": int(len(dt)), "peak_shift_ms_median": float(np.median(dt)) if len(dt) else None,
            "peak_shift_ms_abs_median": float(np.median(np.abs(dt))) if len(dt) else None,
            "peak_shift_ms_abs_max": float(np.max(np.abs(dt))) if len(dt) else None}


def weights(Mk: np.ndarray, bad: np.ndarray, cfg, lam: float, bpm: float) -> dict:
    fs = cfg.frame_rate_hz
    F, W, S = len(Mk), int(WINDOW_S * fs), int(STEP_S * fs)
    trim = int(TRIM_S * fs)
    w_g = slowtime.principal_vector(Mk)
    d_g = displacement_with(Mk, w_g, lam)
    heart = rms(d_g, fs, HB, trim)
    z_g = Mk @ w_g.conj()
    c_g, r_g = slowtime.circle_fit(z_g)
    amp_floor = float(np.mean(np.abs(z_g - c_g) < 0.3 * r_g))    # share of frames where the combined signal sits near the circle centre
    starts = [a for a in range(0, F - W + 1, S) if bad[a:a + W].mean() <= 0.2]
    cos, diff, mad, own = [], [], [], []
    for a in starts:
        w = slowtime.principal_vector(Mk[a:a + W])
        cos.append(float(abs(np.vdot(w_g, w)) / (np.linalg.norm(w_g) * np.linalg.norm(w))))
        d = displacement_with(Mk, w, lam)
        diff.append(rms(d - d_g, fs, HB, trim))
        e = bandpass(d - d_g, fs, HB)[trim:F - trim]
        mad.append(float(1.4826 * np.median(np.abs(e - np.median(e)))))      # typical size, blind to a few phase spikes
        own.append(bandpass(d, fs, (0.8, 8.0)))
    # stream of the middle 4 s of every window against the same cut of the fixed weights
    wide_g = bandpass(d_g, fs, (0.8, 8.0))
    cut = [(a + W // 4, a + 3 * W // 4) for a in starts]
    out = {"windows": len(starts), "heart_um": heart,
           "cos_median": float(np.median(cos)), "cos_min": float(np.min(cos)),
           "diff_hb_um_median": float(np.median(diff)), "diff_hb_um_p90": float(np.percentile(diff, 90)),
           "diff_hb_um_max": float(np.max(diff)), "diff_mad_um_median": float(np.median(mad)),
           "diff_mad_um_max": float(np.max(mad)), "amp_floor_ratio": amp_floor,
           "diff_hb_rel_median": float(np.median(diff) / heart), "diff_hb_rel_max": float(np.max(diff) / heart)}
    if len(starts) >= 4:
        keep_blocks = [i for i, (a, b) in enumerate(cut) if i == 0 or cut[i][0] == cut[i - 1][1]]
        run = [i for i in range(len(starts)) if i in keep_blocks]
        stream_r = np.concatenate([own[i][cut[i][0]:cut[i][1]] for i in run])
        stream_g = np.concatenate([wide_g[cut[i][0]:cut[i][1]] for i in run])
        joins = np.cumsum([cut[i][1] - cut[i][0] for i in run])[:-1]
        for tag, s in (("own_windows", stream_r), ("fixed", stream_g)):
            step = np.abs(np.diff(s))
            at = np.median(step[joins - 1])
            elsewhere = np.median(np.delete(step, joins - 1))
            out[tag] = {**beats(s, fs, bpm), "join_step_um": float(at), "other_step_um": float(elsewhere),
                        "join_over_other": float(at / elsewhere)}
    # weights from the first 20 s only, applied to the rest
    c = int(CAL_S * fs)
    if F > c + 4 * trim:
        w_c = slowtime.principal_vector(Mk[:c])
        d_c = displacement_with(Mk, w_c, lam)
        out["first20"] = {"cos": float(abs(np.vdot(w_g, w_c)) / (np.linalg.norm(w_g) * np.linalg.norm(w_c))),
                          "diff_hb_um": float(np.sqrt(np.mean((bandpass(d_c - d_g, fs, HB)[c:F - trim]) ** 2))),
                          "corr_hb": float(np.corrcoef(bandpass(d_c, fs, HB)[c:F - trim], bandpass(d_g, fs, HB)[c:F - trim])[0, 1])}
    return out


def analyse(folder: Path, out: Path, bpms: dict) -> dict:
    rec, M, bad, k = load(folder, out / "cache")
    cfg = rec.config
    lam = cfg.wavelength_m
    Mk = bridge(M[:, :, k].astype(np.complex128), bad)
    bpm = bpms.get(folder.name, 70.0)
    return {"folder": folder.name, "tx": len(cfg.tx_order), "loops": cfg.num_loops, "chest_bin": k, "bpm": bpm,
            "bad_frame_share": float(bad.mean()), "tdm": tdm(Mk, cfg, lam, bpm), "weights": weights(Mk, bad, cfg, lam, bpm)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", nargs="?", default=str(ROOT / "recordings" / "datarec"))
    ap.add_argument("--out", default=str(ROOT / "results" / "tx_tdm_weights"))
    ap.add_argument("--only", default="", help="keep folders whose name contains this (e.g. 3TX)")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "per_recording").mkdir(parents=True, exist_ok=True)
    grid = json.loads((ROOT / "results" / "tx_grid" / "all.json").read_text(encoding="utf-8"))
    bpms = {r["folder"]: r["heart_rate"]["bpm"] for r in grid}
    folders = [f for f in sorted(Path(a.root).glob("**/*2026[0-9][0-9][0-9][0-9]_[0-9][0-9][0-9][0-9][0-9][0-9]*")) if wanted(f) and a.only in f.name]
    folders.sort(key=lambda f: (f / ADC_FILE).stat().st_size)
    results = []
    for folder in folders:
        cache = out / "per_recording" / f"{folder.name}.json"
        if cache.exists():
            r = json.loads(cache.read_text(encoding="utf-8"))
        else:
            print("analysing", folder.name, flush=True)
            r = analyse(folder, out, bpms)
            cache.write_text(json.dumps(r, indent=1), encoding="utf-8")
        results.append(r)
    results.sort(key=lambda r: r["folder"])
    (out / "all.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(len(results), "recordings ->", out / "all.json")


if __name__ == "__main__":
    main()
