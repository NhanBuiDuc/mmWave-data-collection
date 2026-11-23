"""3TX x 4RX x 4 loops against 1TX x 4RX x 12 loops: does the extra TX / virtual channel buy anything, what does TDM cost.

    python scripts/tx_test_deep.py [recordings/datarec] [--out results/tx_test]

One pass of range FFTs per recording (bins up to 5 m), then, at the chest bin (largest moving power in 0.30-0.70 m):
  A  per channel     signal, noise (loop differences) and SNR of every TX x RX channel; amplitude imbalance between
                     channels (antenna pattern / TX power); correlation of the noise between channels
  B  combining       SNR of the moving chest signal after: best single channel, one TX alone, all channels with the
                     principal vector, all channels with equal gain, the ideal (independent noise, perfect phase),
                     and the optimal (noise-whitened) combination. Same 48 chirp-channels per frame in both configs.
  C  loop averaging  noise of a single chirp against noise of the loop mean, in bins 3-5 m that hold nothing but noise
                     (frame-to-frame differences of the loop mean): the gain of averaging L loops, expected 10 log L;
                     lag dependence of the loop differences (white noise = flat); signal alignment between loops
  D  TDM timing      chest displacement made from each TX alone (4 RX x 4 loops); for 1TX from three groups of 4 loops.
                     Differences between them: rms, heart-band correlation, and the velocity term the firing offset
                     predicts (TX3 fires 70 us after TX1, TX2 140 us; groups of 4 loops are 280 us apart)
  E  waveform        beat-to-beat consistency of the 0.8-8 Hz displacement (correlation of each beat with the mean beat),
                     heart-band peak against floor, share of 5 s windows with strong body motion
  F  direction       azimuth / elevation / coherence of the 12 (or 4) element array every 2 s, without any angle zero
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
from radarpipe.dsp import angle, slowtime  # noqa: E402
from radarpipe.dsp.filters import bandpass  # noqa: E402
from radarpipe.dsp.spectral import interpolate_peak, range_fft, split_tx  # noqa: E402
from radarpipe.io.recording import Recording  # noqa: E402

GATE_M, FAR_M, MAX_M, SKIP_S, CHUNK = (0.30, 0.70), (3.0, 5.0), 5.0, 2.0, 250


def db(x):
    return float(10 * np.log10(max(float(x), 1e-30)))


def beat_quality(d_um: np.ndarray, fs: float) -> dict:
    """Beats from the 0.8-3 Hz displacement; every beat (0.25 s before to 0.45 s after the peak) of the 0.8-8 Hz displacement
    against the mean beat."""
    hb, wide = bandpass(d_um, fs, (0.8, 3.0)), bandpass(d_um, fs, (0.8, 8.0))
    peaks, _ = sps.find_peaks(hb, distance=int(0.45 * fs), prominence=0.3 * float(np.std(hb)))
    a, b = int(0.25 * fs), int(0.45 * fs)
    peaks = peaks[(peaks > a) & (peaks < len(wide) - b)]
    if len(peaks) < 10:
        return {"beats": int(len(peaks)), "r_median": None, "share_r_gt_0.7": None, "ibi_cv": None}
    beats = np.array([wide[p - a:p + b] for p in peaks])
    mean = beats.mean(0)
    r = np.array([np.corrcoef(x, mean)[0, 1] for x in beats])
    ibi = np.diff(peaks) / fs
    return {"beats": int(len(peaks)), "r_median": float(np.median(r)), "share_r_gt_0.7": float(np.mean(r > 0.7)),
            "ibi_cv": float(np.std(ibi) / np.mean(ibi))}


def analyse(folder: Path) -> dict:
    rec = Recording.load(folder)
    cfg = rec.config
    fs = cfg.frame_rate_hz
    L, T, R = cfg.num_loops, len(cfg.tx_order), cfg.num_rx
    nb = int(cfg.range_bin(MAX_M)) + 1
    lo, hi = cfg.bin_gate(*GATE_M)
    keep = hi + 4
    far = np.arange(int(cfg.range_bin(FAR_M[0])), nb)
    lag_s = np.zeros(L - 1); lag_n = 0                                   # D(tau), mean over far bins
    s1 = np.zeros(len(far)); n1 = 0
    sm = np.zeros(len(far)); nm = 0
    prev = None
    small = []
    for first in range(int(SKIP_S * fs), rec.num_frames, CHUNK):
        x = range_fft(split_tx(rec.cube(slice(first, min(first + CHUNK, rec.num_frames))), cfg.chirps_per_loop), nb)
        x = x.astype(np.complex64)                                       # [frame, loop, tx, rx, bin]
        xf = x[..., far]
        for tau in range(1, L):
            lag_s[tau - 1] += (np.abs(xf[:, tau:] - xf[:, :-tau]) ** 2 / 2).mean((0, 1, 2, 3)).mean() * xf.shape[0]
        lag_n += xf.shape[0]
        d1 = np.abs(xf[:, 1:] - xf[:, :-1]) ** 2 / 2
        s1 += d1.mean((1, 2, 3)).sum(0); n1 += xf.shape[0]
        m = xf.mean(1)                                                   # [frame, tx, rx, far bin]
        m2 = m if prev is None else np.concatenate([prev[None], m])
        dm = np.abs(m2[1:] - m2[:-1]) ** 2 / 2
        sm += dm.mean((1, 2)).sum(0); nm += dm.shape[0]
        prev = m[-1]
        small.append(x[..., :keep])
    lag = lag_s / lag_n
    s1, sm = s1 / n1, sm / nm
    gain_bins = 10 * np.log10(s1 / sm)
    quiet = sm <= np.percentile(sm, 50)                                  # the quieter half: no slow multipath motion
    X = np.concatenate(small)                                            # [F, L, T, R, keep]
    F = X.shape[0]
    M = X.mean(1).reshape(F, T * R, keep)
    move = (np.abs(M - M.mean(0)) ** 2).mean((0, 1))
    k = lo + int(np.argmax(move[lo:hi + 1]))
    Xk = X[..., k]                                                       # [F, L, T, R]
    out = {"folder": folder.name, "config": f"{T}TX", "frames": int(rec.num_frames), "L": L, "T": T, "R": R,
           "chest_range_cm": float((lo * 0 + interpolate_peak(np.log(move + 1e-30), k)) * cfg.range_resolution_m * 100)}
    # ---- A per channel
    S = (np.abs(Xk) ** 2).mean((0, 1)).reshape(-1)                        # [T*R]
    E = (Xk[:, 1:] - Xk[:, :-1]).reshape(-1, T * R)
    Rn = (E.T @ E.conj()) / E.shape[0] / 2                                # noise covariance of one chirp
    Nn = np.real(np.diag(Rn))
    out["channel_snr_db"] = [db((S[i] - Nn[i]) / Nn[i]) for i in range(T * R)]
    rho = np.abs(Rn) / np.sqrt(np.outer(Nn, Nn))
    same, cross = [], []
    for i in range(T * R):
        for j in range(i + 1, T * R):
            (same if i // R == j // R else cross).append(rho[i, j])
    out["noise_corr_same_tx"] = float(np.mean(same)) if same else None
    out["noise_corr_cross_tx"] = float(np.mean(cross)) if cross else None
    Mk = Xk.mean(1).reshape(F, T * R)
    Mc = Mk - Mk.mean(0)
    C = (Mc.conj().T @ Mc) / F
    w_, v_ = np.linalg.eigh(C)
    lam, v = float(w_[-1]), v_[:, -1]
    a = np.sqrt(lam) * v
    amp = 20 * np.log10(np.abs(a))
    out["amplitude_sd_db"] = float(np.std(amp))
    out["amplitude_by_tx_db"] = [float(np.mean(amp[t * R:(t + 1) * R]) - np.mean(amp)) for t in range(T)]
    # ---- B combining (SNR of the moving signal, L loops averaged)
    snr_ch = L * np.abs(a) ** 2 / Nn
    opt = L * float(np.real(a.conj() @ np.linalg.solve(Rn, a)))
    pv = L * lam / float(np.real(v.conj() @ Rn @ v))
    wq = a / np.abs(a)
    eq = float(np.abs(wq.conj() @ a) ** 2) / (float(np.real(wq.conj() @ Rn @ wq)) / L)
    out["combine_db"] = {"best_single": db(snr_ch.max()), "mean_single": db(snr_ch.mean()), "ideal_sum": db(snr_ch.sum()),
                         "all_principal_vector": db(pv), "all_equal_gain": db(eq), "all_optimal": db(opt)}
    per_tx = []
    for t in range(T):
        sl = slice(t * R, (t + 1) * R)
        wt, vt = np.linalg.eigh(C[sl, sl])
        lt, vt = float(wt[-1]), vt[:, -1]
        per_tx.append(db(L * lt / float(np.real(vt.conj() @ Rn[sl, sl] @ vt))))
    out["one_tx_principal_vector_db"] = per_tx
    out["efficiency_db"] = db(pv) - db(snr_ch.sum())
    # ---- C loop averaging
    out["lag_ratio"] = (lag / lag[0]).tolist()
    out["lag_us"] = [float(t * cfg.chirp_period_s * cfg.chirps_per_loop * 1e6) for t in range(1, L)]
    out["avg_gain_db"] = {"p10": float(np.percentile(gain_bins, 10)), "median": float(np.median(gain_bins)),
                          "p90": float(np.percentile(gain_bins, 90)), "quiet_half_median": float(np.median(gain_bins[quiet])),
                          "expected": float(10 * np.log10(L))}
    num = np.abs(Xk.sum(1)) ** 2
    den = L * (np.abs(Xk) ** 2).sum(1)
    out["loop_alignment_db"] = db(np.mean(num) / np.mean(den))
    # noise at the chest bin against the neighbours of the gate (motion inside the loop spacing would raise it)
    nb_ns = []
    for b in range(max(2, lo - 1), min(keep, hi + 3)):
        if abs(b - k) > 1:
            nb_ns.append(float(np.mean(np.abs(X[:, 1:, ..., b] - X[:, :-1, ..., b]) ** 2 / 2)))
    out["chest_noise_over_neighbours_db"] = db(np.mean(Nn) / np.mean(nb_ns)) if nb_ns else None
    # ---- D TDM timing and waveform consistency
    lam_m = cfg.wavelength_m

    def disp(m):
        return slowtime.site_signal(m, lam_m)[3] * 1e3                    # um

    d_full = disp(Mk)
    if T == 3:
        groups = [Mk[:, t * R:(t + 1) * R] for t in range(T)]
        offsets_us = {"TX3-TX1": 70.0, "TX2-TX1": 140.0, "TX2-TX3": 70.0}
        names = {"TX3-TX1": (1, 0), "TX2-TX1": (2, 0), "TX2-TX3": (2, 1)}
        # order of firing inside a loop is cfg.tx_order = (1, 3, 2): index 0 = TX1, 1 = TX3, 2 = TX2
    else:
        groups = [Xk[:, 4 * g:4 * g + 4, 0, :].mean(1) for g in range(L // 4)]
        offsets_us = {"G1-G0": 280.0, "G2-G0": 560.0, "G2-G1": 280.0}
        names = {"G1-G0": (1, 0), "G2-G0": (2, 0), "G2-G1": (2, 1)}
    ds = [disp(g) for g in groups]
    vel = np.gradient(bandpass(d_full, fs, (0.5, 10.0))) * fs / 1e3        # um per ms
    pairs = {}
    for name, (i, j) in names.items():
        diff = bandpass(ds[i] - ds[j], fs, (0.8, 10.0))
        coef = float(np.sum(diff * vel) / np.sum(vel ** 2)) * 1e3         # us
        resid = diff - coef * 1e-3 * vel
        hb_i, hb_j = bandpass(ds[i], fs, (0.8, 3.0)), bandpass(ds[j], fs, (0.8, 3.0))
        pairs[name] = {"rms_diff_um": float(np.sqrt(np.mean(diff ** 2))), "velocity_coef_us": coef,
                       "expected_us": offsets_us[name], "rms_after_velocity_um": float(np.sqrt(np.mean(resid ** 2))),
                       "heart_band_corr": float(np.corrcoef(hb_i, hb_j)[0, 1]),
                       "velocity_term_rms_um": float(np.sqrt(np.mean((offsets_us[name] * 1e-3 * vel) ** 2)))}
    out["tdm_pairs"] = pairs
    out["heart_band_rms_um"] = float(np.sqrt(np.mean(bandpass(d_full, fs, (0.8, 3.0)) ** 2)))
    out["velocity_rms_um_per_ms"] = float(np.sqrt(np.mean(vel ** 2)))
    # ---- E waveform consistency, peak against floor, body motion
    out["beats_full"] = beat_quality(d_full, fs)
    out["beats_one_group"] = beat_quality(ds[0], fs)
    for tag, d in (("full", d_full), ("one_group", ds[0])):
        f, psd = sps.welch(d, fs=fs, nperseg=4096)
        hbm = (f >= 0.9) & (f <= 2.2)
        pk = np.argmax(np.where(hbm, psd, 0))
        floor = np.median(psd[(f >= 3) & (f <= 8)])
        out[f"heart_peak_over_floor_db_{tag}"] = db(psd[pk] / floor)
    seg = int(5 * fs)
    h = bandpass(d_full, fs, (0.8, 3.0))
    rms5 = np.array([np.sqrt(np.mean(h[i:i + seg] ** 2)) for i in range(0, len(h) - seg + 1, seg)])
    out["motion_windows"] = float(np.mean(rms5 > 2 * np.median(rms5)))
    # ---- F direction
    calibration.use(None)
    az, el, coh = [], [], []
    win = int(2 * fs)
    for i in range(int(6 * fs), F - win + 1, win):
        x = Mk[i:i + win]
        wts = slowtime.principal_vector(x)
        a_, e_, c_ = angle.array_direction(wts, cfg.tx_order, cfg.rx_channels)
        az.append(a_); el.append(e_); coh.append(c_)
    out["az_sd"], out["el_sd"] = float(np.std(az, ddof=1)), float(np.std(el, ddof=1))
    out["az_mean"], out["el_mean"], out["coherence"] = float(np.mean(az)), float(np.mean(el)), float(np.mean(coh))
    out["angle_windows"] = len(az)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", nargs="?", default=str(ROOT / "recordings" / "datarec"))
    ap.add_argument("--out", default=str(ROOT / "results" / "tx_test"))
    a = ap.parse_args()
    out = Path(a.out)
    (out / "deep").mkdir(parents=True, exist_ok=True)
    results = []
    for folder in sorted(Path(a.root).glob("**/*2026[0-9][0-9][0-9][0-9]_[0-9][0-9][0-9][0-9][0-9][0-9]*")):
        if not (folder / "meta.json").exists() or folder.name < "20261009_160000":
            continue
        if not (folder.name.endswith("_base_line") or "TX_test_1TX" in folder.name):
            continue
        cache = out / "deep" / f"{folder.name}.json"
        if cache.exists():
            r = json.loads(cache.read_text(encoding="utf-8"))
        else:
            print("analysing", folder.name, flush=True)
            r = analyse(folder)
            cache.write_text(json.dumps(r, indent=1), encoding="utf-8")
        results.append(r)
    (out / "deep_all.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(len(results), "recordings ->", out / "deep_all.json")


if __name__ == "__main__":
    main()
