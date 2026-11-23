"""Signal-processing chain from the raw ADC, chosen by a label-free reference: the heart rate of a Polar H10 belt.

Data: the Data Recorder recordings of 15/10/2026 (6 people, v2 cfg, 5 min each, H10 worn) select the chain; the test
subject's session (Jeff, H10 worn) only CONFIRMS it afterwards. No blood pressure is used here.
Reference per 30-s window (step 10 s): 60000 / mean RR (ms) of the H10 beats in the window, the beat time being the
packet's radar_t_s minus h10.sync.REPORT_DELAY_S (windows with fewer than 10 beats have no reference).

Default chain D0 (the study's): range FFT without window, loops of every TX averaged, 12 virtual channels, chest bin =
largest moving power in 0.30-0.70 m, principal-vector antenna combination, Taubin circle centre, unwrapped phase,
heart rate = dsp.heart_rate.estimate on the chest bin +-1 (multi-signal, Viterbi), band 0.8-2.0 Hz.
One step changed at a time:
    range stage   hann (range window) | loop0 (first loop only, no loop averaging) | tx1 (TX1 only, 4 channels)
    bin           static (largest |mean| in 0.3-0.7 m, best40) | cardiac (largest 0.8-2 Hz power of the displacement)
    combine       mean (antennas phase-aligned to channel 0, summed) | best (single antenna of largest cardiac SNR)
    dc            mean (subtract the mean, no circle) | none (raw angle) | ellipse (dsp.slowtime.ellipse_to_circle)
    phase         dacm (differentiate-and-cross-multiply: phase increments (I dQ - Q dI) / |z|^2, summed)
    hr            single (one spectrum of the combined displacement, dsp.vitals, harmonic rejection)
    band          wide (0.8-2.5 Hz) | wider (0.7-3.0 Hz)
Metrics: HR MAE (bpm) per person, mean over people; share of windows within 5 bpm; cardiac SNR (power within 0.1 Hz
of the H10 rate / the rest of 0.8-3 Hz, dB) of the displacement used.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from radarpipe.dsp import heart_rate, slowtime, vitals
from radarpipe.dsp.filters import bandpass
from radarpipe.dsp.spectral import split_tx
from radarpipe.h10.sync import REPORT_DELAY_S
from radarpipe.recorder.store import load_session
from radarpipe.io.recording import Recording

NB, WIN_S, STEP_S, FS = 16, 30.0, 10.0, 200.0
GATE_M = (0.30, 0.70)
VARIANTS = ("D0", "hann", "loop0", "tx1", "static", "cardiac", "mean", "best", "dc_mean", "dc_none", "ellipse", "dacm",
            "single", "wide", "wider")
RANGE_STAGE = {"hann": "hann", "loop0": "loop0", "tx1": "tx1"}


def _recording(folder: Path):
    try:
        return load_session(folder).recording
    except Exception:
        return Recording.load(Path(folder))


def range_cube(folder: Path, stage: str = "D0", chunk: int = 2000) -> dict:
    """[T, channels, NB] complex64 for a range-stage variant, cached as derived/bpstudy/sp_<stage>.npz."""
    rec = _recording(folder)
    cache = Path(folder) / "derived" / "bpstudy" / f"sp_{stage}.npz"
    stat = (Path(folder) / "adc_data.bin").stat()
    key = f"{stat.st_size}:{stat.st_mtime_ns}:{stage}:v1"
    if cache.exists():
        with np.load(cache, allow_pickle=False) as z:
            if str(z["key"]) == key:
                return {k: z[k] for k in z.files if k != "key"}
    cfg = rec.config
    n = rec.num_frames
    win = np.hanning(cfg.num_samples).astype(np.float32) if stage == "hann" else np.ones(cfg.num_samples, np.float32)
    out = []
    for s in range(0, n, chunk):
        adc = rec.cube(slice(s, min(n, s + chunk)))                      # [f, chirp, rx, sample]
        loops = split_tx(adc, cfg.chirps_per_loop)                       # [f, loop, tx, rx, sample]
        x = loops[:, 0] if stage == "loop0" else loops.mean(axis=1)
        if stage == "tx1":
            x = x[:, :1]
        X = np.fft.fft(x * win, axis=-1)[..., :NB] / cfg.num_samples
        out.append(X.reshape(len(X), -1, NB).astype(np.complex64))
    rF = np.concatenate(out)
    res = {"rF": rF, "rBins": np.arange(NB) * cfg.range_resolution_m, "lam": np.array(cfg.wavelength_m)}
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, key=np.array(key), **res)
    return res


def h10_reference(folder: Path) -> pd.DataFrame:
    h = pd.read_csv(Path(folder) / "h10" / "hr.csv")
    h = h[h.radar_t_s.notna() & h.h10_rr_ms.notna()]
    rows = []
    for _, r in h.iterrows():
        for rr in str(r.h10_rr_ms).replace(";", " ").split():           # several RR per packet, space-separated
            try:
                v = float(rr)
            except ValueError:
                continue
            if 300 < v < 2000:
                rows.append((float(r.radar_t_s) - REPORT_DELAY_S, v))
    return pd.DataFrame(rows, columns=["t", "rr_ms"])


def _chain(x: np.ndarray, r: np.ndarray, lam: float, v: str) -> tuple[float, np.ndarray]:
    """(radar heart rate bpm, displacement used) of one window x [W, channels, NB] complex128 for variant v."""
    gate = np.flatnonzero((r >= GATE_M[0]) & (r <= GATE_M[1]))
    band = {"wide": (0.8, 2.5), "wider": (0.7, 3.0)}.get(v, heart_rate.RESTING_BAND_HZ)
    if v == "static":
        b = int(gate[np.argmax(np.abs(x.mean(0)[:, gate]).mean(0))])
    elif v == "cardiac":
        pw = []
        for k in gate:
            d = slowtime.site_signal(x[:, :, k], lam)[3]
            pw.append(np.mean(bandpass(d, FS, (0.8, 2.0)) ** 2))
        b = int(gate[int(np.argmax(pw))])
    else:
        b = int(gate[np.argmax(slowtime.moving_power(x)[gate])])
    z_ch = x[:, :, b]
    if v == "mean":
        off = np.angle((z_ch * np.conj(z_ch[:, :1])).mean(0))
        z = (z_ch * np.exp(-1j * off)).sum(1)
    elif v == "best":
        snr = []
        for c in range(z_ch.shape[1]):
            d = slowtime.displacement_mm(z_ch[:, c], lam, slowtime.circle_fit(z_ch[:, c])[0])
            f = np.fft.rfftfreq(len(d), 1 / FS)
            s = np.abs(np.fft.rfft(bandpass(d, FS, (0.8, 3.0)))) ** 2
            band_ = (f >= 0.8) & (f <= 2.0)
            snr.append(s[band_].max() / (s[band_].mean() + 1e-30))
        z = z_ch[:, int(np.argmax(snr))]
    else:
        w = slowtime.principal_vector(z_ch)
        z = z_ch @ w.conj()
    if v == "dacm":
        zc = z - slowtime.circle_fit(z)[0]
        dphi = (zc.real[:-1] * np.diff(zc.imag) - zc.imag[:-1] * np.diff(zc.real)) / (np.abs(zc[:-1]) ** 2 + 1e-30)
        phase = np.r_[0.0, np.cumsum(dphi)]
    elif v == "dc_mean":
        phase = np.unwrap(np.angle(z - z.mean()))
    elif v == "dc_none":
        phase = np.unwrap(np.angle(z))
    elif v == "ellipse":
        w_, _, _ = slowtime.ellipse_to_circle(z)
        phase = np.unwrap(np.angle(w_))
    else:
        phase = np.unwrap(np.angle(z - slowtime.circle_fit(z)[0]))
    from scipy.signal import detrend
    disp = detrend(vitals.phase_to_displacement_mm(phase, lam))
    if v == "single":
        hr = vitals.breathing_and_heart(disp, FS, heart_band=band).heart.bpm
    else:
        lo, hi = heart_rate.body_bins(b, x.shape[2])
        est = heart_rate.estimate(x[:, :, lo:hi], FS, lam, report_s=10.0, band=band)
        hr = np.nan if est is None else est.bpm
    return float(hr), disp


def evaluate(folder: Path, variants=VARIANTS) -> pd.DataFrame:
    ref = h10_reference(folder)
    rows = []
    cubes = {}
    for v in variants:
        stage = RANGE_STAGE.get(v, "D0")
        if stage not in cubes:
            cubes[stage] = range_cube(folder, stage)
        c = cubes[stage]
        rF, r, lam = c["rF"], c["rBins"], float(c["lam"])
        W, step = int(WIN_S * FS), int(STEP_S * FS)
        for s in range(0, len(rF) - W + 1, step):
            t0, t1 = s / FS, (s + W) / FS
            beats = ref[(ref.t >= t0) & (ref.t < t1)]
            if len(beats) < 10:
                continue
            ref_hr = 60000.0 / beats.rr_ms.mean()
            try:
                hr, disp = _chain(rF[s:s + W].astype(np.complex128), r, lam, v)
            except (ValueError, np.linalg.LinAlgError):
                hr, disp = np.nan, None
            snr = np.nan
            if disp is not None:
                f = np.fft.rfftfreq(len(disp), 1 / FS)
                p = np.abs(np.fft.rfft(bandpass(disp, FS, (0.8, 3.0)) * np.hanning(len(disp)))) ** 2
                near = np.abs(f - ref_hr / 60) <= 0.1
                rest = (f >= 0.8) & (f <= 3.0) & ~near
                snr = 10 * np.log10(p[near].sum() / (p[rest].sum() + 1e-30) + 1e-30)
            hr_disp = np.nan
            if disp is not None:                                        # the variant's own displacement, same tracker
                times, scores = heart_rate.score_map(disp[None], FS, heart_rate.RESTING_BAND_HZ)
                if len(times):
                    grid = heart_rate.rate_grid(heart_rate.RESTING_BAND_HZ)
                    path = heart_rate.track(scores, grid)
                    hr_disp = float(60 * np.median(grid[path][times >= WIN_S - 10.0]))
            rows.append({"recording": Path(folder).name, "variant": v, "t0": t0, "ref_hr": ref_hr, "radar_hr": hr,
                         "hr_disp": hr_disp, "abs_err_disp": abs(hr_disp - ref_hr) if np.isfinite(hr_disp) else np.nan,
                         "abs_err": abs(hr - ref_hr) if np.isfinite(hr) else np.nan, "snr_db": snr})
    return pd.DataFrame(rows)
