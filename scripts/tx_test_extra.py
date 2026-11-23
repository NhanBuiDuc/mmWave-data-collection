"""3TX against 1TX, second pass: what the first pass (tx_test_deep.py) left open.

    python scripts/tx_test_extra.py [recordings/datarec] [--out results/tx_test]

  G  radar or person   TX1 alone in both configs: power of the TX-to-RX leakage (bins at 4.5 and 9 cm; no person in it), of the
                       fixed echo at 2.00-2.14 m, the receiver noise at 3-5 m, and of the chest. If the first three agree
                       between the two blocks of recordings and the chest does not, the person changed, not the radar.
  H  one reflector?    eigenvalues of the covariance of the moving part of the chest bin (all channels, and the 4 channels
                       of TX1): one point reflector gives one eigenvalue above the noise. Displacement of the 2nd
                       component against the 1st.
  I  noise at the chest  loop differences at the chest bin against the time between the two chirps (white = flat), and their
                       level against the noise at 3-5 m.
  J  heart rate        radarpipe.dsp.heart_rate (the project's tracker, resting band) on all channels and on a third of the
                       data (TX1 alone / the first 4 loops): rate, confidence, spread of the track, agreement of the two.
  K  beats             beats found with the tracker's rate as a guide; correlation of each beat (0.8-8 Hz displacement)
                       with the mean beat; spread of the beat-to-beat interval; autocorrelation peak in the heart band.
  L  calm / moving     10 s windows split at the median of the slow movement (0.1-0.8 Hz rms): heart-band autocorrelation
                       peak with all channels and with a third of the data, in the calm and in the moving half.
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
from radarpipe.dsp import heart_rate, slowtime  # noqa: E402
from radarpipe.dsp.filters import bandpass  # noqa: E402
from radarpipe.dsp.spectral import range_fft, split_tx  # noqa: E402
from radarpipe.io.recording import Recording  # noqa: E402

GATE_M, FIXED_M, FAR_M, MAX_M, SKIP_S, CHUNK = (0.30, 0.70), (2.00, 2.14), (3.0, 5.0), 5.0, 2.0, 250
WIN_S = 10.0


def db(x):
    return float(10 * np.log10(max(float(x), 1e-30)))


def beats(d_um: np.ndarray, fs: float, bpm: float) -> dict:
    f = bpm / 60
    hb = bandpass(d_um, fs, (max(0.8, 0.75 * f), 3.0))
    wide = bandpass(d_um, fs, (0.8, 8.0))
    peaks, _ = sps.find_peaks(hb, distance=max(1, int(0.7 * fs / f)))
    a, b = int(0.25 * fs), int(0.45 * fs)
    peaks = peaks[(peaks > a) & (peaks < len(wide) - b)]
    seg = np.array([wide[p - a:p + b] for p in peaks])
    mean = seg.mean(0)
    r = np.array([np.corrcoef(x, mean)[0, 1] for x in seg])
    ibi = np.diff(peaks) / fs
    return {"beats": int(len(peaks)), "expected": float(f * len(d_um) / fs), "r_median": float(np.median(r)),
            "share_r_gt_0.7": float(np.mean(r > 0.7)), "ibi_cv": float(np.std(ibi) / np.mean(ibi)),
            "acf_peak": float(slowtime.periodicity(bandpass(d_um, fs, (0.8, 3.0)), fs)[0])}


def analyse(folder: Path) -> dict:
    rec = Recording.load(folder)
    cfg = rec.config
    fs, lam = cfg.frame_rate_hz, cfg.wavelength_m
    L, T, R = cfg.num_loops, len(cfg.tx_order), cfg.num_rx
    nb = int(cfg.range_bin(MAX_M)) + 1
    lo, hi = cfg.bin_gate(*GATE_M)
    keep = hi + 4
    far = np.arange(int(cfg.range_bin(FAR_M[0])), nb)
    f_lo, f_hi = cfg.bin_gate(*FIXED_M)
    csum = np.zeros((T, R, nb), np.complex128); n_c = 0
    ns = np.zeros((T, nb)); n_ns = 0
    small = []
    for first in range(int(SKIP_S * fs), rec.num_frames, CHUNK):
        x = range_fft(split_tx(rec.cube(slice(first, min(first + CHUNK, rec.num_frames))), cfg.chirps_per_loop), nb)
        x = x.astype(np.complex64)                                       # [frame, loop, tx, rx, bin]
        csum += x.sum((0, 1)); n_c += x.shape[0] * x.shape[1]
        d = np.abs(x[:, 1:] - x[:, :-1]) ** 2 / 2
        ns += d.sum((0, 1, 3)); n_ns += d.shape[0] * d.shape[1] * d.shape[3]
        small.append(x[..., :keep])
    static = np.abs(csum / n_c) ** 2                                      # [tx, rx, bin], the part that does not move
    ns /= n_ns
    X = np.concatenate(small)
    F = X.shape[0]
    M = X.mean(1).reshape(F, T * R, keep)
    move = (np.abs(M - M.mean(0)) ** 2).mean((0, 1))
    k = lo + int(np.argmax(move[lo:hi + 1]))
    out = {"folder": folder.name, "config": f"{T}TX", "L": L, "chest_bin": int(k)}
    # ---- G radar or person (TX1 = index 0 of tx_order in both configs)
    kf = f_lo + int(np.argmax(static[0].mean(0)[f_lo:f_hi + 1]))
    out["tx1"] = {"leak_4cm_db": db(static[0, :, 1].mean()), "leak_9cm_db": db(static[0, :, 2].mean()),
                  "fixed_207cm_db": db(static[0, :, kf].mean()), "noise_far_db": db(np.median(ns[0, far])),
                  "chest_static_db": db(static[0, :, k].mean()), "chest_moving_db": db((np.abs(M[:, :R, k] - M[:, :R, k].mean(0)) ** 2).mean()),
                  "chest_noise_db": db(ns[0, k])}
    # ---- H one reflector?
    Mk = M[:, :, k]
    Xk = X[..., k]                                                        # [F, L, T, R]
    E = (Xk[:, 1:] - Xk[:, :-1]).reshape(-1, T * R)
    noise_mean = float(np.mean(np.abs(E) ** 2) / 2 / L)                   # noise of one loop-averaged channel

    def spectrum(m):
        mc = m - m.mean(0)
        w, v = np.linalg.eigh((mc.conj().T @ mc) / len(mc))
        return w[::-1], v[:, ::-1]

    w_all, v_all = spectrum(Mk)
    w_tx1, _ = spectrum(Mk[:, :R])
    out["eig_all_db"] = [db(x / w_all[0]) for x in w_all[:6]]
    out["eig_tx1_db"] = [db(x / w_tx1[0]) for x in w_tx1[:4]]
    out["noise_rel_first_db"] = db(noise_mean / w_all[0])
    out["first_share_all"] = float(w_all[0] / w_all.sum())
    out["first_share_tx1"] = float(w_tx1[0] / w_tx1.sum())
    d1 = slowtime.site_signal(Mk, lam)[3] * 1e3
    z2 = (Mk @ v_all[:, 1].conj())[:, None]
    _, c2, r2, d2, _ = slowtime.site_signal(z2, lam)
    d2 = d2 * 1e3
    rms = lambda y, b: float(np.sqrt(np.mean(bandpass(y, fs, b) ** 2)))
    cc = lambda a_, b_, band: float(np.corrcoef(bandpass(a_, fs, band), bandpass(b_, fs, band))[0, 1])
    out["second_component"] = {"breath_corr": cc(d1, d2, (0.1, 0.5)), "heart_corr": cc(d1, d2, (0.8, 3.0)),
                               "breath_rms_um": rms(d2, (0.1, 0.5)), "heart_rms_um": rms(d2, (0.8, 3.0)),
                               "first_breath_rms_um": rms(d1, (0.1, 0.5)), "first_heart_rms_um": rms(d1, (0.8, 3.0))}
    # ---- I noise at the chest bin
    lag = np.array([np.mean(np.abs(Xk[:, t:] - Xk[:, :-t]) ** 2) / 2 for t in range(1, L)])
    out["chest_lag_ratio"] = (lag / lag[0]).tolist()
    out["lag_us"] = [float(t * cfg.chirp_period_s * cfg.chirps_per_loop * 1e6) for t in range(1, L)]
    out["chest_noise_over_far_db"] = db(lag[0] / np.median(ns[:, far]))
    # ---- J heart rate with the project's tracker; a third of the data = TX1 alone (3TX) or the first 4 loops (1TX)
    b0, b1 = heart_rate.body_bins(k, keep)
    body_all = M[:, :, b0:b1]
    third = M[:, :R, b0:b1] if T == 3 else X[:, :4, 0, :, b0:b1].mean(1)
    hr = {}
    for tag, body in (("all", body_all), ("third", third)):
        est = heart_rate.estimate(body, fs, lam, band=heart_rate.RESTING_BAND_HZ)
        hr[tag] = {"bpm": est.bpm, "confidence": est.confidence, "path_sd_bpm": float(np.std(est.path_bpm)),
                   "path_min": float(est.path_bpm.min()), "path_max": float(est.path_bpm.max())}
    out["heart_rate"] = hr
    # ---- K beats, guided by the tracked rate
    d_third = slowtime.site_signal(third[:, :, k - b0], lam)[3] * 1e3
    out["beats_all"] = beats(d1, fs, hr["all"]["bpm"])
    out["beats_third"] = beats(d_third, fs, hr["all"]["bpm"])
    out["third_vs_all"] = {"heart_corr": cc(d1, d_third, (0.8, 3.0)), "rms_diff_um": rms(d1 - d_third, (0.8, 3.0)),
                           "wide_corr": cc(d1, d_third, (0.8, 8.0))}
    # ---- L calm and moving windows
    n = int(WIN_S * fs)
    wins = []
    for i in range(0, F - n + 1, n):
        s = slice(i, i + n)
        wins.append({"slow_um": rms(d1[s], (0.1, 0.8)),
                     "acf_all": float(slowtime.periodicity(bandpass(d1[s], fs, (0.8, 3.0)), fs)[0]),
                     "acf_third": float(slowtime.periodicity(bandpass(d_third[s], fs, (0.8, 3.0)), fs)[0]),
                     "diff_um": rms(d1[s] - d_third[s], (0.8, 3.0)), "heart_um": rms(d1[s], (0.8, 3.0))})
    out["windows"] = wins
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", nargs="?", default=str(ROOT / "recordings" / "datarec"))
    ap.add_argument("--out", default=str(ROOT / "results" / "tx_test"))
    a = ap.parse_args()
    out = Path(a.out)
    (out / "extra").mkdir(parents=True, exist_ok=True)
    results = []
    for folder in sorted(Path(a.root).glob("**/*2026[0-9][0-9][0-9][0-9]_[0-9][0-9][0-9][0-9][0-9][0-9]*")):
        if not (folder / "meta.json").exists() or folder.name < "20261009_160000":
            continue
        if not (folder.name.endswith("_base_line") or "TX_test_1TX" in folder.name):
            continue
        cache = out / "extra" / f"{folder.name}.json"
        if cache.exists():
            r = json.loads(cache.read_text(encoding="utf-8"))
        else:
            print("analysing", folder.name, flush=True)
            r = analyse(folder)
            cache.write_text(json.dumps(r, indent=1), encoding="utf-8")
        results.append(r)
    (out / "extra_all.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(len(results), "recordings ->", out / "extra_all.json")


if __name__ == "__main__":
    main()
