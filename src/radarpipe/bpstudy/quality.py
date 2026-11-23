"""Window quality from the radar alone, and a chest tracker for a person who moves to and fro inside the gate.

Per 30-s window (same windows as the study), computed on the cube of bpstudy.data:
    bin_mig_cm   SD over 2-s blocks of the chest bin (largest moving power in 0.30-0.70 m) x bin size: the person
                 moving towards / away from the radar
    az_deg, el_deg, coherence   direction of the chest reflector (dsp.angle.array_direction of the principal
                 antenna vector): sitting off-centre; coherence < 0.8 = no single clear reflector
    jump_ratio   99th percentile of |displacement step over 0.1 s| / its median: fidgeting, body movement
    arc_resid    SD of the I/Q radius / mean radius after the circle fit: a clean breathing arc is near 0
    self_snr_db  cardiac peak (0.8-2 Hz) of the displacement over the band mean, no reference used
    hr_track     heart rate of the window with the TRACKED chest (below), dsp.heart_rate on the tracked bin +-1
Tracked chest: the chest bin is chosen again for every 5-s block; each block is demodulated on its own bin (principal
vector, Taubin centre, unwrap, detrend) and the blocks are joined mean-free. A window then follows a person who moves
between bins, instead of one bin for the whole 30 s.
Thresholds of the gate are chosen on the Data Recorder recordings against the Polar H10 (bpstudy.sp), never on the
test subject: `gate(df, rule)`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from radarpipe.bpstudy import maps
from radarpipe.dsp import angle, heart_rate, slowtime
from radarpipe.dsp.filters import bandpass

GATE_M, BLOCK_S, TRACK_S = (0.30, 0.70), 2.0, 5.0
TX_ORDER, RX = (1, 3, 2), (1, 2, 3, 4)                      # cfg.tx_order, cfg.rx_channels


def _bin(x: np.ndarray, gate: np.ndarray) -> int:
    return int(gate[np.argmax(slowtime.moving_power(x)[gate])])


def tracked_displacement(x: np.ndarray, gate: np.ndarray, lam: float, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """(displacement mm, chest bin per block) with the chest bin re-chosen every TRACK_S."""
    n = int(TRACK_S * fs)
    parts, bins = [], []
    for s in range(0, len(x), n):
        blk = x[s:s + n]
        if len(blk) < n // 2:
            break
        b = _bin(blk, gate)
        d = slowtime.site_signal(blk[:, :, b], lam)[3]
        parts.append(d - d.mean())
        bins.append(b)
    return np.concatenate(parts), np.array(bins)


def window_quality(x: np.ndarray, r: np.ndarray, lam: float, fs: float) -> dict:
    gate = np.flatnonzero((r >= GATE_M[0]) & (r <= GATE_M[1]))
    res = float(r[1] - r[0])
    n = int(BLOCK_S * fs)
    blocks = [_bin(x[s:s + n], gate) for s in range(0, len(x) - n + 1, n)]
    b = _bin(x, gate)
    w = slowtime.principal_vector(x[:, :, b])
    az, el, coh = angle.array_direction(w, TX_ORDER, RX)
    z = x[:, :, b] @ w.conj()
    c, rad = slowtime.circle_fit(z)
    d = slowtime.site_signal(x[:, :, b], lam)[3]
    step = np.abs(d[int(0.1 * fs):] - d[:-int(0.1 * fs)])
    card = bandpass(d, fs, (0.8, 3.0))
    f = np.fft.rfftfreq(len(card), 1 / fs)
    p = np.abs(np.fft.rfft(card * np.hanning(len(card)))) ** 2
    band = (f >= 0.8) & (f <= 2.0)
    td, _ = tracked_displacement(x, gate, lam, fs)
    lo, hi = heart_rate.body_bins(b, x.shape[2])
    est = heart_rate.estimate(x[:, :, lo:hi], fs, lam, report_s=10.0, band=heart_rate.RESTING_BAND_HZ)
    ft = np.fft.rfftfreq(len(td), 1 / fs)
    pt = np.abs(np.fft.rfft(bandpass(td, fs, (0.8, 3.0)) * np.hanning(len(td)))) ** 2
    bt = (ft >= 0.8) & (ft <= 2.0)
    return {"bin_mig_cm": float(np.std(blocks) * res * 100), "az_deg": float(az), "el_deg": float(el), "coherence": float(coh),
            "jump_ratio": float(np.percentile(step, 99) / (np.median(step) + 1e-9)),
            "arc_resid": float(np.std(np.abs(z - c)) / (rad + 1e-30)),
            "self_snr_db": float(10 * np.log10(p[band].max() / (p[band].mean() + 1e-30))),
            "hr_fixed": float(est.bpm) if est is not None else np.nan,
            "hr_track": float(60 * ft[bt][np.argmax(pt[bt])])}


def windows(cube: dict) -> pd.DataFrame:
    """Quality of every study window of a cube (same starts as bpstudy.maps)."""
    rF, valid, fs, lam, r = cube["rF"], ~cube["invalid"], float(cube["fs"]), float(cube["lam"]), cube["rBins"]
    static = rF[valid].mean(0)
    W, step = int(round(maps.WIN_S * fs)), int(round(maps.STEP_S * fs))
    rows = []
    for s in range(0, len(rF) - W + 1, step):
        x = rF[s:s + W].astype(np.complex128)
        x[~valid[s:s + W]] = static
        try:
            q = window_quality(x, r, lam, fs)
        except (ValueError, np.linalg.LinAlgError):
            q = {}
        rows.append({"t0": s / fs, "centre_s": (s + W / 2) / fs, **q})
    return pd.DataFrame(rows)


RULES = {
    "none": lambda q: np.ones(len(q), bool),
    "coh": lambda q: q.coherence >= 0.8,
    "still": lambda q: (q.bin_mig_cm <= 5.0) & (q.jump_ratio <= q.jump_ratio.quantile(0.8)),
    "centre": lambda q: (q.az_deg.abs() <= 15) & (q.el_deg.abs() <= 15),
    "snr": lambda q: q.self_snr_db >= q.self_snr_db.quantile(0.3),
    "all": lambda q: (q.coherence >= 0.8) & (q.bin_mig_cm <= 5.0) & (q.jump_ratio <= q.jump_ratio.quantile(0.8)),
}


def gate(q: pd.DataFrame, rule: str) -> np.ndarray:
    k = RULES[rule](q)
    return np.asarray(k.fillna(False) if hasattr(k, "fillna") else k, bool)
