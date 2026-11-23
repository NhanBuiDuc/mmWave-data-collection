"""The TX x loops grid (1TX x 4/8/12/24/36, 2TX x 4/12, 3TX x 4/8/12 loops): what more chirps and more TX buy.

    python scripts/tx_grid_analysis.py [recordings/datarec] [--out results/tx_grid]

One pass of range FFTs per recording. Frames with lost packets are found in the raw data (a run of zeros where the recorder
filled the hole), left out of every noise statistic, and bridged by interpolation in the slow-time signals. Per recording:
  loss          bytes missing (meta.json) and the share of frames that hold a hole
  person        TX1 alone: chest moving power, TX-to-RX leakage and far echo over the receiver noise (the person drifts, the radar not)
  gain          SNR of the moving chest signal for one chirp of one channel, and after combining all channels and loops
                (principal vector); the gain between the two against the ideal 10 log(channels x loops)
  loops         noise of a chirp against noise of the loop mean in bins 3-5 m: measured averaging gain against 10 log L
  fewer loops   the same recording with only the middle 4 / 8 / 12 / 24 loops, and with TX1 alone: how far the chest
                displacement moves away from the one made with everything (rms of the difference, 0.8-3 Hz and 0.8-10 Hz).
                Both see the same chest at the same time, so the difference is what the radar adds, not what the body does.
  heart         project tracker (rate, confidence, spread), beats against the mean beat, heart-band autocorrelation peak,
                rms in 6-10 Hz measured and as the receiver noise alone would give
  direction     spread of azimuth / elevation over 2 s windows, no angle zero
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from radarpipe import calibration  # noqa: E402
from radarpipe.dsp import angle, heart_rate, slowtime  # noqa: E402
from radarpipe.dsp.filters import bandpass  # noqa: E402
from radarpipe.dsp.spectral import interpolate_peak, range_fft, split_tx  # noqa: E402
from radarpipe.io.recording import ADC_FILE, Recording, decode_complex_2lane  # noqa: E402
from tx_test_extra import beats, db  # noqa: E402

GATE_M, FAR_M, MAX_M, SKIP_S, ZERO_RUN = (0.30, 0.70), (3.0, 5.0), 5.0, 2.0, 64
SUBSETS = (4, 8, 12, 24)


def bridge(x: np.ndarray, bad: np.ndarray) -> np.ndarray:
    """Complex series along axis 0: values of bad frames replaced by a straight line between their good neighbours."""
    if not bad.any():
        return x
    idx, good = np.arange(len(x)), ~bad
    flat = x.reshape(len(x), -1).copy()
    for c in range(flat.shape[1]):
        flat[bad, c] = np.interp(idx[bad], idx[good], flat[good, c].real) + 1j * np.interp(idx[bad], idx[good], flat[good, c].imag)
    return flat.reshape(x.shape)


def analyse(folder: Path) -> dict:
    rec = Recording.load(folder)
    cfg = rec.config
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    fs, lam = cfg.frame_rate_hz, cfg.wavelength_m
    L, T, R = cfg.num_loops, len(cfg.tx_order), cfg.num_rx
    nb = int(cfg.range_bin(MAX_M)) + 1
    lo, hi = cfg.bin_gate(*GATE_M)
    keep = hi + 4
    far = np.arange(int(cfg.range_bin(FAR_M[0])), nb)
    per_frame = cfg.bytes_per_frame // 2
    chunk = max(20, 3000 // cfg.chirps_per_frame)
    csum = np.zeros((T, R, nb), np.complex128); n_c = 0
    ns_far = np.zeros(T); n_ns = 0
    lag1 = lagN = 0.0
    s1 = np.zeros(len(far)); n1 = 0
    sm = np.zeros(len(far)); nm = 0
    prev = None
    small, bad_all = [], []
    start = int(SKIP_S * fs)
    with (folder / ADC_FILE).open("rb") as fh:
        for first in range(start, rec.num_frames, chunk):
            n = min(chunk, rec.num_frames - first)
            fh.seek(first * cfg.bytes_per_frame)
            raw = np.fromfile(fh, dtype="<i2", count=n * per_frame)
            n = len(raw) // per_frame
            if not n:
                break
            raw = raw[:n * per_frame]
            zero = (raw.reshape(n, -1, ZERO_RUN) == 0).all(-1).any(-1)      # a hole of a lost packet is far longer than 64 zeros
            cube = decode_complex_2lane(raw, cfg.sample_swap == 1).reshape(n, cfg.chirps_per_frame, R, cfg.num_samples)
            x = range_fft(split_tx(cube, cfg.chirps_per_loop), nb).astype(np.complex64)      # [frame, loop, tx, rx, bin]
            good = ~zero
            bad_all.append(zero)
            small.append(x[..., :keep])
            m = x[..., far].mean(1)                                          # [frame, tx, rx, far]
            pair = good.copy()
            if prev is not None:
                m2 = np.concatenate([prev[0][None], m]); ok2 = np.concatenate([[prev[1]], good])
            else:
                m2, ok2 = m, good
            both = ok2[1:] & ok2[:-1]
            if both.any():
                dm = np.abs(m2[1:] - m2[:-1])[both] ** 2 / 2
                sm += dm.mean((1, 2)).sum(0); nm += int(both.sum())
            prev = (m[-1], bool(good[-1]))
            if not good.any():
                continue
            xg = x[good]
            csum += xg.sum((0, 1)); n_c += xg.shape[0] * L
            d = np.abs(xg[:, 1:] - xg[:, :-1]) ** 2 / 2
            ns_far += d[..., far].mean((1, 3, 4)).sum(0); n_ns += xg.shape[0]
            s1 += d[..., far].mean((1, 2, 3)).sum(0); n1 += xg.shape[0]
            lag1 += float(d[..., far].mean()) * xg.shape[0]
            lagN += float((np.abs(xg[:, L - 1:] - xg[:, :1]) ** 2 / 2)[..., far].mean()) * xg.shape[0]
    bad = np.concatenate(bad_all)
    X = np.concatenate(small)                                               # [F, L, T, R, keep]
    F = X.shape[0]
    static = np.abs(csum / max(n_c, 1)) ** 2
    ns_far /= n_ns; s1 /= n1; sm /= max(nm, 1)
    Mg = X[~bad].mean(1).reshape(-1, T * R, keep)
    move = (np.abs(Mg - Mg.mean(0)) ** 2).mean((0, 1))
    k = lo + int(np.argmax(move[lo:hi + 1]))
    out = {"folder": folder.name, "tx": T, "loops": L, "chirps": T * L, "frames": int(rec.num_frames),
           "loss_percent": float(meta["loss_percent"]), "bad_frame_share": float(bad.mean()),
           "chest_range_cm": float(interpolate_peak(np.log(move + 1e-30), k) * cfg.range_resolution_m * 100)}
    # ---- person against radar (TX1 = index 0)
    out["tx1"] = {"leak_db": db(static[0, :, 1].mean() / ns_far[0]),
                  "chest_moving_db": db((np.abs(Mg[:, :R, k] - Mg[:, :R, k].mean(0)) ** 2).mean() / ns_far[0]),
                  "noise_far_db": db(ns_far[0])}
    # ---- gain from one chirp of one channel to the frame
    Xk = X[..., k]                                                          # [F, L, T, R]
    Xg = Xk[~bad]
    E = (Xg[:, 1:] - Xg[:, :-1]).reshape(-1, T * R)
    Rn = (E.T @ E.conj()) / E.shape[0] / 2
    Nn = np.real(np.diag(Rn))
    Mkg = Xg.mean(1).reshape(-1, T * R)
    Mc = Mkg - Mkg.mean(0)
    w_, v_ = np.linalg.eigh((Mc.conj().T @ Mc) / len(Mc))
    lam1, v = float(w_[-1]), v_[:, -1]
    single = float(np.mean(lam1 * np.abs(v) ** 2 / Nn))                      # one chirp, one channel
    pv = L * lam1 / float(np.real(v.conj() @ Rn @ v))
    out.update({"snr_single_db": db(single), "snr_combined_db": db(pv), "gain_db": db(pv) - db(single),
                "ideal_gain_db": db(T * R * L), "eig2_db": db(w_[-2] / w_[-1]),
                "loop_gain_db": float(np.median(10 * np.log10(s1 / sm))), "loop_gain_expected_db": db(L),
                "lag_last_ratio": float(lagN / lag1)})
    # ---- slow-time signals, holes bridged
    Mk = bridge(Xk.mean(1).reshape(F, T * R), bad)
    d_full = slowtime.site_signal(Mk, lam)[3] * 1e3                          # um
    rms = lambda y, b: float(np.sqrt(np.mean(bandpass(y, fs, b) ** 2)))
    cc = lambda a_, b_, band: float(np.corrcoef(bandpass(a_, fs, band), bandpass(b_, fs, band))[0, 1])
    sd_frame = 1e6 * lam / (4 * np.pi) / np.sqrt(2 * pv)
    out.update({"breath_um": rms(d_full, (0.1, 0.5)), "heart_um": rms(d_full, (0.8, 3.0)), "floor_6_10_um": rms(d_full, (6.0, 10.0)),
                "floor_6_10_from_snr_um": float(sd_frame * np.sqrt(4.0 / (fs / 2)))})
    # ---- fewer loops / TX1 alone, same recording
    sub = {}
    for n in SUBSETS:
        if n >= L:
            continue
        a = (L - n) // 2
        m = bridge(Xk[:, a:a + n].mean(1).reshape(F, T * R), bad)
        d = slowtime.site_signal(m, lam)[3] * 1e3
        sub[str(n)] = {"diff_hb_um": rms(d_full - d, (0.8, 3.0)), "diff_wide_um": rms(d_full - d, (0.8, 10.0)),
                       "diff_6_10_um": rms(d_full - d, (6.0, 10.0)), "corr_hb": cc(d_full, d, (0.8, 3.0)),
                       "floor_6_10_um": rms(d, (6.0, 10.0))}
    out["fewer_loops"] = sub
    if T > 1:
        d = slowtime.site_signal(Mk[:, :R], lam)[3] * 1e3
        out["tx1_alone"] = {"diff_hb_um": rms(d_full - d, (0.8, 3.0)), "diff_wide_um": rms(d_full - d, (0.8, 10.0)),
                            "corr_hb": cc(d_full, d, (0.8, 3.0))}
    # ---- heart
    b0, b1 = heart_rate.body_bins(k, keep)
    body = bridge(X[..., b0:b1].mean(1).reshape(F, T * R, b1 - b0), bad)
    est = heart_rate.estimate(body, fs, lam, band=heart_rate.RESTING_BAND_HZ)
    out["heart_rate"] = {"bpm": est.bpm, "confidence": est.confidence, "path_sd_bpm": float(np.std(est.path_bpm))}
    out["beats"] = beats(d_full, fs, est.bpm)
    # ---- direction
    calibration.use(None)
    az, el, coh = [], [], []
    win = int(2 * fs)
    for i in range(int(4 * fs), F - win + 1, win):
        if bad[i:i + win].mean() > 0.2:
            continue
        a_, e_, c_ = angle.array_direction(slowtime.principal_vector(Mk[i:i + win]), cfg.tx_order, cfg.rx_channels)
        az.append(a_); el.append(e_); coh.append(c_)
    out.update({"az_sd": float(np.std(az, ddof=1)), "el_sd": float(np.std(el, ddof=1)), "coherence": float(np.mean(coh)),
                "angle_windows": len(az)})
    return out


def wanted(folder: Path) -> bool:
    name = folder.name
    if "looptest" in name or not (folder / "meta.json").exists():
        return False
    return ("TX_test_" in name and name >= "20261009_160000") or (name.endswith("_base_line") and name >= "20261009_160000")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", nargs="?", default=str(ROOT / "recordings" / "datarec"))
    ap.add_argument("--out", default=str(ROOT / "results" / "tx_grid"))
    a = ap.parse_args()
    out = Path(a.out)
    (out / "cache").mkdir(parents=True, exist_ok=True)
    folders = [f for f in sorted(Path(a.root).glob("**/*2026[0-9][0-9][0-9][0-9]_[0-9][0-9][0-9][0-9][0-9][0-9]*")) if wanted(f)]
    folders.sort(key=lambda f: (f / ADC_FILE).stat().st_size)               # the small ones first
    results = []
    for folder in folders:
        cache = out / "cache" / f"{folder.name}.json"
        if cache.exists():
            r = json.loads(cache.read_text(encoding="utf-8"))
        else:
            print("analysing", folder.name, flush=True)
            r = analyse(folder)
            cache.write_text(json.dumps(r, indent=1), encoding="utf-8")
        results.append(r)
    results.sort(key=lambda r: r["folder"])
    (out / "all.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(len(results), "recordings ->", out / "all.json")


if __name__ == "__main__":
    main()
