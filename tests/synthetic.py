"""Synthetic FMCW data with known targets, encoded exactly like the DCA1000 LVDS stream."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from radarpipe.config import LIGHT_SPEED, RadarConfig, read_commands
from radarpipe.dsp import angle

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
BASE, WAVEBP = "base_line.cfg", "wave_bp.cfg"     # the project's two radar configurations: the baseline (the
#                                                   default, slope 65 MHz/us) and the one adapted to WaveBP (66.5)
# Radar set-ups the code must still read although they are no cfg files (old recordings, the point-cloud
# and vital-signs pipelines): the base configuration with these command lines replaced.
VARIANTS = {
    "old": {"profileCfg": ["profileCfg 0 60 7 3 24 0 0 166 1 128 6250 0 0 158"]},        # the sessions of 2026-10-05
    "pointcloud": {"profileCfg": ["profileCfg 0 60 7 3 24 0 0 166 1 256 12500 0 0 158"],
                   "frameCfg": ["frameCfg 0 2 32 0 100 1 0"]},                             # 96 chirps a frame, 10 fps
    "vitals": {"channelCfg": ["channelCfg 15 1 0"], "profileCfg": ["profileCfg 0 60 7 3 24 0 0 166 1 256 12500 0 0 158"],
               "chirpCfg": ["chirpCfg 0 0 0 0 0 0 0 1"], "frameCfg": ["frameCfg 0 0 16 0 50 1 0"]},   # 1 TX, 20 fps
}


def encode_2lane(samples: np.ndarray, iq_swap: bool) -> bytes:
    """Inverse of recording.decode_complex_2lane: complex samples -> int16 LVDS byte stream."""
    s = samples.ravel()
    re, im = np.round(s.real).astype("<i2"), np.round(s.imag).astype("<i2")
    first, second = (im, re) if iq_swap else (re, im)
    groups = np.empty((len(s) // 2, 4), dtype="<i2")
    groups[:, 0], groups[:, 1] = first[0::2], first[1::2]
    groups[:, 2], groups[:, 3] = second[0::2], second[1::2]
    return groups.tobytes()


def element_phases(cfg: RadarConfig, az_deg: float, el_deg: float) -> np.ndarray:
    """[tx, rx] complex response of the AOP virtual array to a far-field plane wave,
    including the 180 deg inversion of RX1/RX3 that to_grid() undoes."""
    positions, signs = angle.virtual_array(cfg.tx_order, cfg.rx_channels)
    az, el = np.radians(az_deg), np.radians(el_deg)
    phase = np.pi * (positions[:, 0] * np.sin(az) * np.cos(el) + positions[:, 1] * np.sin(el))
    return (signs * np.exp(1j * phase)).reshape(len(cfg.tx_order), cfg.num_rx)


def adc_cube(cfg: RadarConfig, frames: int, range_m: float, velocity_mps: float = 0.0,
             az_deg: float = 0.0, el_deg: float = 0.0, displacement_mm=None,
             amplitude: float = 2000.0, noise: float = 20.0, seed: int = 0) -> np.ndarray:
    """[frame, chirp, rx, sample] for one point target. displacement_mm(t) adds slow-time motion."""
    rng = np.random.default_rng(seed)
    n = np.arange(cfg.num_samples)
    beat = 2 * range_m * cfg.slope_hz_per_s / LIGHT_SPEED
    fast = np.exp(2j * np.pi * beat * n / cfg.sample_rate_hz)                      # [sample]
    t_frame = np.arange(frames) / cfg.frame_rate_hz
    t_chirp = np.arange(cfg.chirps_per_frame) * cfg.chirp_period_s
    t = t_frame[:, None] + t_chirp[None, :]                                        # [frame, chirp]
    path = 2 * velocity_mps * t
    if displacement_mm is not None:
        path = path + 2 * displacement_mm(t) * 1e-3
    slow = np.exp(2j * np.pi * path / cfg.wavelength_m)                            # [frame, chirp]
    spatial = element_phases(cfg, az_deg, el_deg)                                  # [tx, rx]
    tx_index = np.array([cfg.tx_order.index(tx) for tx in cfg.tx_per_chirp * cfg.num_loops])
    cube = amplitude * slow[:, :, None, None] * spatial[tx_index][None, :, :, None] * fast
    cube += noise * (rng.standard_normal(cube.shape) + 1j * rng.standard_normal(cube.shape))
    return cube.astype(np.complex64)


def commands(name: str = BASE) -> list[str]:
    """Command lines of a cfg file of the project (BASE, WAVEBP) or of one of the VARIANTS of BASE."""
    lines = read_commands(CONFIGS / (BASE if name in VARIANTS else name))
    for key, new in VARIANTS.get(name, {}).items():
        at = [i for i, line in enumerate(lines) if line.split()[0] == key]
        lines[at[0]:at[-1] + 1] = new
    return lines


def config(name: str, frames: int) -> RadarConfig:
    base = RadarConfig.from_commands(commands(name))
    return RadarConfig.from_commands(base.capture_commands(frames))
