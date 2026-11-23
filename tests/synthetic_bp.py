"""Synthetic chest / wrist motion with a known transit time and pulse shape, for BP tests.

Chest: breathing + slow cardiac wall motion + a short dip at aortic-valve opening (its 2nd
derivative peaks there, like an SCG AO point). Wrist: an arterial pulse whose foot arrives PTT
seconds after the aortic opening. BP is tied to PTT by a log law (Moens-Korteweg), so the models
have something real to recover.
"""
from __future__ import annotations

import numpy as np

from radarpipe.config import RadarConfig
from tests import synthetic


def arterial_pulse(phase: np.ndarray, width: float = 1.0) -> np.ndarray:
    """One beat on phase in [0, 1): upstroke from the foot at 0, systolic peak, notch, reflected wave."""
    p = np.asarray(phase)
    up = np.clip(p / (0.12 * width), 0, None)
    systolic = up ** 2 * np.exp(2 - 2 * up)                    # rises from 0, peaks at 0.12*width
    reflected = 0.35 * np.exp(-((p - 0.38 * width) / (0.07 * width)) ** 2)
    return systolic + reflected


def beat_times(duration_s: float, hr_bpm: float, jitter_s: float = 0.01, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    period = 60 / hr_bpm
    t = np.arange(0.2, duration_s + 1, period)
    return t + rng.normal(0, jitter_s, len(t))


def ptt_from_dbp(dbp: float) -> float:
    """PTT (s) falls exponentially with pressure: DBP = 75 - 60 ln(PTT / 0.2)."""
    return 0.2 * np.exp(-(dbp - 75) / 60)


def motions(duration_s: float, hr_bpm: float, ptt_s: float, pep_s: float = 0.06, width: float = 1.0,
            breath_mm: float = 3.0, seed: int = 0):
    """(chest_mm(t), wrist_mm(t), ao_times): vectorised displacement functions."""
    beats = beat_times(duration_s, hr_bpm, seed=seed)
    period = 60 / hr_bpm
    ao = beats + pep_s

    def pulse_train(t, starts, amp, shape):
        t = np.asarray(t, dtype=float)
        idx = np.searchsorted(starts, t, side="right") - 1
        valid = idx >= 0
        phase = np.where(valid, (t - starts[np.clip(idx, 0, None)]) / period, 0.0)
        return np.where(valid & (phase < 1), amp * shape(phase), 0.0)

    def chest(t):
        t = np.asarray(t, dtype=float)
        idx = np.clip(np.searchsorted(ao, t) - 1, 0, len(ao) - 1)
        near = np.minimum(np.abs(t - ao[idx]), np.abs(t - ao[np.clip(idx + 1, 0, len(ao) - 1)]))
        dip = -0.02 * np.exp(-0.5 * (near / 0.008) ** 2)
        wall = pulse_train(t, beats, 0.15, lambda p: np.sin(np.pi * np.clip(p / 0.35, 0, 1)) ** 2)
        return breath_mm * np.sin(2 * np.pi * 0.25 * t) + wall + dip

    def wrist(t):
        return 0.5 * np.sin(2 * np.pi * 0.25 * t + 0.3) + pulse_train(t, ao + ptt_s, 0.04,
                                                                       lambda p: arterial_pulse(p, width))

    return chest, wrist, ao


def small_bp_config(frames: int, frame_period_ms: float = 5.0) -> RadarConfig:
    """base_line.cfg with 64 samples at 1.25 Msps (same ramp, same 51.2 us window, same 4.5 cm
    bins, 2.9 m of range) so a synthetic recording stays small."""
    base = synthetic.config(synthetic.BASE, frames)
    cmds = []
    for c in base.commands:
        parts = c.split()
        if parts[0] == "profileCfg":
            parts[10], parts[11] = "64", "1250"
        if parts[0] == "frameCfg":
            parts[5] = f"{frame_period_ms:g}"
        cmds.append(" ".join(parts))
    return RadarConfig.from_commands(cmds)


def two_site_adc(cfg: RadarConfig, frames: int, chest, wrist, chest_m: float = 0.55, wrist_m: float = 0.15):
    return (synthetic.adc_cube(cfg, frames, range_m=chest_m, displacement_mm=chest, amplitude=3000.0, seed=1)
            + synthetic.adc_cube(cfg, frames, range_m=wrist_m, displacement_mm=wrist, amplitude=1500.0,
                                 noise=0.0, seed=2))
