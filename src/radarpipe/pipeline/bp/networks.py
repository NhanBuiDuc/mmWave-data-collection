"""Deep-learning CHEST methods: each prepares the network inputs its paper describes; the shared
ESTIMATE stage runs the trained model (radarpipe.bp.nets / radarpipe.bp.wavebp).

    bp-trccbp     TRCCBP 2023      VMD pulse wave at 20 Hz, single beats (r > 0.6), 30 samples
    bp-rfbp       RF-BP 2024       stationary 20 s segments, AMPD + interval / PCA SQI, +-4 s windows
    bp-dualstage  DualStageBP 2025 0.5-15 Hz at 150 Hz, 2 s windows + 2nd derivative, sequences of 4
    bp-wavebp     WaveBP 2024      0.5-15 Hz displacement + 2nd derivative at 125 Hz, 8.19 s windows
"""
from __future__ import annotations

import numpy as np
from scipy.signal import detrend

from radarpipe.bp import beats as bt
from radarpipe.bp import signal as sig
from radarpipe.pipeline.bp.estimate import ESTIMATE
from radarpipe.pipeline.bp.front import FRONT
from radarpipe.pipeline.bp.registry import CHEST, Algorithm, register
from radarpipe.pipeline.stage import Stage
from radarpipe.viz import bp_plots as plots


def _target(ctx, fs_new: float | None = None, band: tuple[float, float] | None = None) -> np.ndarray:
    """Displacement of the target site, optionally band-passed and resampled."""
    x = ctx["sites"]["target"].displacement_mm
    if band:
        x = sig.bandpass(x, ctx["fs"], band)
    return sig.resample(x, ctx["fs"], fs_new) if fs_new else x


def _count(key: str):
    return lambda c: {key: int(len(c["bp_inputs"]))}


# ------------------------------------------------------------------ TRCCBP
def _vmd_pulse(ctx) -> dict:
    """VMD (K=7); heartbeat mode = most energetic mode centred in 0.8-2 Hz; pulse wave = the modes
    from the heartbeat mode down in energy, without the weakest (noise)."""
    p = ctx["params"]
    fs = p["trccbp_fs"]
    x = _target(ctx, fs)
    modes, centres = sig.vmd(x - x.mean(), fs, k=p["vmd_modes"], alpha=p["vmd_alpha"])
    order = np.argsort((modes ** 2).sum(axis=1))[::-1]
    in_band = [i for i in order if 0.8 <= centres[i] <= 2.0]
    heart = in_band[0] if in_band else order[min(1, len(order) - 1)]
    rank = int(np.flatnonzero(order == heart)[0])
    keep = order[rank: len(order) - 1] if rank < len(order) - 1 else order[rank:]
    return {"vmd_x": x, "vmd_modes": modes, "vmd_centres_hz": centres, "vmd_heart": int(heart),
            "vmd_kept": keep, "trccbp_pulse": modes[keep].sum(axis=0), "trccbp_fs": fs}


def _trccbp_beats(ctx) -> dict:
    """Split at pulse minima, keep beats with r > 0.6 against the heartbeat mode, zero-pad to 30."""
    p, fs = ctx["params"], ctx["trccbp_fs"]
    pulse, heart = ctx["trccbp_pulse"], ctx["vmd_modes"][ctx["vmd_heart"]]
    minima = bt.detect_peaks(-pulse, fs, max_rate_hz=2.5, prominence=0.1)
    length = p["trccbp_beat_len"]
    beats, r_all, bounds = [], [], []
    for a, b in zip(minima[:-1], minima[1:]):
        r = float(np.corrcoef(pulse[a:b], heart[a:b])[0, 1]) if b - a > 3 else -1.0
        r_all.append(r)
        bounds.append((int(a), int(b)))
        if r > p["trccbp_min_r"] and 8 <= b - a <= length:
            beats.append(np.pad(pulse[a:b], (0, length - (b - a))))
    beats = np.array(beats) if beats else np.zeros((0, length))
    scale = np.percentile(np.abs(beats), 99) if len(beats) else 1.0
    return {"trccbp_bounds": bounds, "trccbp_r": np.array(r_all),
            "bp_inputs": (beats / (scale + 1e-12))[:, None, :].astype(np.float32),
            "bp_features": {"beats": float(len(beats)), "hr_bpm": 60 * sig.dominant_rate_hz(pulse, fs, (0.8, 2.0))}}


# ------------------------------------------------------------------ RF-BP
def _rfbp_gate(ctx) -> dict:
    """Resample to 200 Hz (paper rate); 20 s segments kept when stationary (ACF > 0.6)."""
    p = ctx["params"]
    fs = p["rfbp_fs"]
    x = _target(ctx, fs)
    seg = int(p["rfbp_segment_s"] * fs)
    starts = list(range(0, max(1, len(x) - seg + 1), seg))
    scores = np.array([sig.stationarity(x[s: s + seg], fs) for s in starts])
    return {"rfbp_x": x, "rfbp_fs": fs, "rfbp_segments": starts, "rfbp_stationarity": scores,
            "rfbp_stationary": scores > p["rfbp_min_acf"]}


def _zscore(w: np.ndarray) -> np.ndarray:
    return (w - w.mean()) / (w.std() + 1e-12)


def _rfbp_pulses(ctx) -> dict:
    """0.8-10 Hz pseudo pulse, AMPD peaks, aliased / PCA (< 0.8) rejection, +-4 s windows."""
    p, fs = ctx["params"], ctx["rfbp_fs"]
    seg, half = int(p["rfbp_segment_s"] * fs), int(p["rfbp_half_window_s"] * fs)
    pulse = sig.bandpass(ctx["rfbp_x"], fs, (0.8, 10.0), order=2)
    all_peaks, all_ok, windows = [], [], []
    for start, stationary in zip(ctx["rfbp_segments"], ctx["rfbp_stationary"]):
        r = pulse[start: start + seg]
        peaks = bt.ampd(r, max_scale=int(1.5 * fs)) if len(r) > 3 else np.zeros(0, int)
        if len(peaks) < 3:
            continue
        period = fs / sig.dominant_rate_hz(r, fs, (0.8, 3.0))
        ok = (bt.interval_ok(peaks, period) & stationary &
              (np.nan_to_num(bt.pca_similarity(r, peaks, int(period / 2))) >= p["rfbp_min_similarity"]))
        for q, good in zip(peaks + start, ok):
            all_peaks.append(q)
            all_ok.append(good)
            if good and q - half >= 0 and q + half <= len(pulse):
                w = pulse[q - half: q + half]
                windows.append(np.stack([_zscore(w), _zscore(np.gradient(w))]))
    inputs = np.array(windows, dtype=np.float32) if windows else np.zeros((0, 2, 2 * half), np.float32)
    return {"rfbp_pulse": pulse, "rfbp_peaks": np.array(all_peaks, int), "rfbp_peak_ok": np.array(all_ok, bool),
            "bp_inputs": inputs,
            "bp_features": {"windows": float(len(inputs)), "hr_bpm": 60 * sig.dominant_rate_hz(pulse, fs)}}


# ------------------------------------------------------------------ DualStageBP
def _dual_windows(ctx) -> dict:
    """2 s windows, linear detrend, 2nd derivative, L2 norm per channel; sequences of 4."""
    p = ctx["params"]
    fs = p["dual_fs"]
    x = _target(ctx, fs, (0.5, 15.0))
    n = int(p["dual_window_s"] * fs)
    windows = []
    for s in range(0, len(x) - n + 1, n):
        w = detrend(x[s: s + n])
        d2 = np.zeros_like(w)
        d2[1:-1] = (w[2:] - 2 * w[1:-1] + w[:-2]) * fs ** 2
        windows.append(np.stack([w / (np.linalg.norm(w) + 1e-12), d2 / (np.linalg.norm(d2) + 1e-12)]))
    windows = np.array(windows, dtype=np.float32) if windows else np.zeros((0, 2, n), np.float32)
    seq = p["dual_sequence"]
    inputs = windows[: len(windows) // seq * seq].reshape(-1, seq, 2, n)
    return {"dual_x": x, "dual_fs": fs, "dual_windows": windows, "bp_inputs": inputs,
            "bp_features": {"windows": float(len(windows)), "hr_bpm": 60 * sig.dominant_rate_hz(x, fs)}}


# ------------------------------------------------------------------ WaveBP
def _wavebp_windows(ctx) -> dict:
    from radarpipe.bp import wavebp_inputs as wavebp       # numpy only: no torch needed to build the windows
    channels = wavebp.radar_channels(ctx["sites"]["target"].displacement_mm, ctx["fs"])
    wins = [w for _, w, _ in wavebp.windows(channels, wavebp.WINDOW // 2)]
    inputs = np.array(wins, dtype=np.float32) if wins else np.zeros((0, 2, 1, wavebp.WINDOW), np.float32)
    return {"wavebp_channels": channels, "bp_inputs": inputs,
            "bp_features": {"windows": float(len(inputs)), "hr_bpm": 60 * sig.dominant_rate_hz(channels[0], wavebp.FS)}}


register(Algorithm(
    "bp-trccbp", "VMD single beats + CNN-GRU-attention", "TRCCBP 2023", CHEST,
    [*FRONT, Stage("vmd", "VMD pulse-wave extraction", _vmd_pulse, plots.vmd),
     Stage("single_beats", "Single-beat segmentation and SQI", _trccbp_beats, plots.trccbp_beats, _count("beats_kept")),
     ESTIMATE],
    "net", 20.0, arch="trccbp",
    params={"trccbp_fs": 20.0, "vmd_modes": 7, "vmd_alpha": 2000.0, "trccbp_beat_len": 30, "trccbp_min_r": 0.6}))

register(Algorithm(
    "bp-rfbp", "Quasi-pulse windows + multi-scale attention CNN", "RF-BP 2024", CHEST,
    [*FRONT,
     Stage("stationarity", "Stationary-segment gate", _rfbp_gate, plots.rfbp_gate,
           lambda c: {"segments": len(c["rfbp_segments"]), "stationary": int(c["rfbp_stationary"].sum())}),
     Stage("quasi_pulses", "Peak SQI and quasi-pulse windows", _rfbp_pulses, plots.rfbp_pulses, _count("windows")),
     ESTIMATE],
    "net", 100.0, arch="rfbp",
    params={"rfbp_fs": 200.0, "rfbp_segment_s": 20.0, "rfbp_min_acf": 0.6, "rfbp_min_similarity": 0.8,
            "rfbp_half_window_s": 4.0}))

register(Algorithm(
    "bp-dualstage", "ResNet + cross-fusion Transformer", "DualStageBP 2025", CHEST,
    [*FRONT, Stage("windows", "2 s windows and 2nd derivative", _dual_windows, plots.dual_windows, _count("sequences")),
     ESTIMATE],
    "net", 100.0, arch="dualstage", params={"dual_fs": 150.0, "dual_window_s": 2.0, "dual_sequence": 4}))

register(Algorithm(
    "bp-wavebp", "mmFormer: radar -> continuous BP waveform", "WaveBP 2024", CHEST,
    [*FRONT, Stage("wavebp_windows", "WaveBP input windows", _wavebp_windows, plots.wavebp_windows, _count("windows")),
     ESTIMATE],
    "net", 125.0, arch="wavebp", live_window_s=10.0, live_every_s=2.0))     # one 8.2 s window, every 2 s
