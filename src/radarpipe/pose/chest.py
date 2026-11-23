"""The chest of one person, locked, and the point on it where the heartbeat is strongest.

'Lock chest' takes the person estimate.find_people reports (what moves: the breathing chest). From then on the
chest is followed: each update the person within FOLLOW_M / FOLLOW_DEG of it moves it a little (FOLLOW_GAIN).
Every HEART_EVERY_S the newest HEART_S of frames are summed over the 12 virtual antennas towards a grid of
directions around the chest (+-SPAN_DEG, STEP_DEG apart) in every range bin within +-SPAN_M (`steering`). In each
cell the I/Q circle is fitted and taken off (`circle_fit`) and the unwrapped phase gives the displacement. The
heartbeat of a cell is the displacement's power in HEART_BAND_HZ (without breathing harmonics 2-HARMONICS) times
the circle's radius squared: the power the heartbeat adds to the signal of that cell. Its strongest cell, refined
between grid steps by a parabola (across directions, and across range bins for the distance), is the centre of the
heartbeat; the median of the last SMOOTH centres is shown. Distance (the radar's y axis) comes from the range bins,
the two angles from the antennas: the array is flat (x and z), so it cannot tell front from back - something
behind the board shows mirrored in front.
How clearly it shows: that power over the displacement's power in NOISE_BAND_HZ, where nothing of a sitting body
moves (the cell's phase noise).

Why not the ratio to the noise band as the map itself: tried first; with ~60 noise-band frequencies its estimate
scatters by about 0.5 dB, smoothly from one direction to the next, and near the top of a ~29 deg beam the map
changes by tenths of a dB per step, so its peak landed 3.6-4.1 deg off on made data. The circle radius is
measured from every sample and does not scatter like that.

What it resolves: the array is about 4 lambda/2 wide, so sources closer than about 29 deg (25 cm at 0.5 m) blur
into one; the centre found is the middle of that blur, found to a fraction of it, not a spot on the skin. Range
bins are 4.7 cm (cfg v2). Left / right and up / down are the radar's (as seen from behind it): a person facing the
radar has them the other way round.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import signal

from radarpipe import calibration
from radarpipe.dsp import angle
from radarpipe.dsp.filters import bandpass

HEART_S, HEART_EVERY_S = 12.0, 1.0       # frames of one heartbeat map (12 s: 0.08 Hz resolution); how often one is made
WORK_FS = 25.0                           # slow time averaged down to this (heart band <= 3 Hz, noise band <= 10 Hz)
HEART_BAND_HZ = (0.9, 3.0)               # 54-180 beats/min
BREATH_BAND_HZ = (0.1, 0.7)              # where the breathing rate is looked for; its harmonics 2-4 are left out of
NOTCH_HZ, HARMONICS = 0.08, 4            # the heart band, +- NOTCH_HZ (a heartbeat on one of them is lost too)
NOISE_BAND_HZ = (5.0, 10.0)              # nothing of a sitting body moves here
SPAN_M, SPAN_DEG, STEP_DEG = 0.15, 20.0, 2.5     # the cells searched around the chest (or the last centre on it)
FOLLOW_M, FOLLOW_DEG, FOLLOW_GAIN = 0.25, 20.0, 0.2
LOST_S = 5.0                             # nobody on the chest for this long: said so (the lock stays)
SMOOTH = 5                               # centres whose median is shown


def bearing(xyz) -> tuple[float, float]:
    """(degrees to the right of the radar's front, degrees up) of a point in the radar's axes."""
    x, y, z = (float(v) for v in xyz)
    return float(np.degrees(np.arctan2(x, y))), float(np.degrees(np.arctan2(z, np.hypot(x, y))))


def toward(h_deg, v_deg) -> np.ndarray:
    """Unit vectors (radar axes) of bearings: degrees right of the front, degrees up."""
    h, v = np.radians(np.asarray(h_deg, float)), np.radians(np.asarray(v_deg, float))
    return np.stack([np.cos(v) * np.sin(h), np.cos(v) * np.cos(h), np.sin(v)], axis=-1)


def apart_deg(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.degrees(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12), -1, 1))))


def steering(config, directions: np.ndarray, mirror=(False, False)) -> np.ndarray:
    """Weights [tx * rx, direction] that add the 12 virtual antennas up towards the unit vectors `directions` [n, 3]
    (radar axes): the conjugate of the plane-wave response dsp/angle expects from there, its corrections included
    (the beamformer of angle.array_direction); `mirror` as in estimate.find_reflectors."""
    positions, corrections = angle.virtual_array(config.tx_order, config.rx_channels)
    weights = []
    for u in directions:
        _, az, el = angle.from_xyz(u)
        az, el = np.radians(-az if mirror[0] else az), np.radians(-el if mirror[1] else el)
        kx, ky = np.pi * np.sin(az) * np.cos(el), np.pi * np.sin(el)
        weights.append(corrections * np.exp(-1j * (kx * positions[:, 0] + ky * positions[:, 1])))
    return np.array(weights).T / len(positions)


def circle_fit(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(centres, radii) of the I/Q circles of the columns of z [time, cell]: algebraic (Kasa) least-squares fit of
    x^2 + y^2 = 2 a x + 2 b y + c, all columns at once (radius^2 = c + a^2 + b^2)."""
    x, y = z.real.astype(np.float64), z.imag.astype(np.float64)
    a = np.stack([x, y, np.ones_like(x)], axis=-1)
    ata = np.einsum("tci,tcj->cij", a, a)
    ata += np.eye(3) * (1e-12 * np.trace(ata, axis1=1, axis2=2))[:, None, None]
    atb = np.einsum("tci,tc->ci", a, x * x + y * y)
    s = np.linalg.solve(ata, atb[..., None])[..., 0]
    centres = s[:, 0] / 2 + 1j * s[:, 1] / 2
    return centres, np.sqrt(np.clip(s[:, 2] + np.abs(centres) ** 2, 0, None))


def _vertex(a: float, b: float, c: float) -> float:
    """Offset (-0.5 .. 0.5 steps) of the top of the parabola through three equally spaced values."""
    den = a - 2 * b + c
    return float(np.clip(0.5 * (a - c) / den, -0.5, 0.5)) if abs(den) > 1e-12 else 0.0


@dataclass
class Chest:
    """The locked chest, radar axes (m); `centres`: the last SMOOTH heartbeat centres found on it."""
    xyz: np.ndarray
    locked_s: float
    seen_s: float
    centres: list = field(default_factory=list)


@dataclass
class Heart:
    """The centre of the heartbeat on the locked chest and the map it was found in."""
    xyz: np.ndarray                      # median of the last SMOOTH centres, radar axes (m)
    snr_db: float                        # heartbeat band (without breathing harmonics) over the noise band, that cell
    rms_um: float                        # displacement in the heartbeat band, rms (breathing harmonics included)
    rate_bpm: float                      # strongest frequency of the heartbeat band there
    breath_bpm: float                    # breathing rate whose harmonics were left out
    h_deg: np.ndarray                    # columns of the map: degrees right of the radar's front
    v_deg: np.ndarray                    # rows: degrees up
    map_db: np.ndarray                   # [v, h] heartbeat power, dB under the strongest cell, range bin of the centre
    r_m: np.ndarray                      # distances of the range bins searched
    depth_db: np.ndarray                 # [bin, h] the same seen from above: every range bin, the centre's row
    cells: int


def follow(chest: Chest, people, now_s: float) -> bool:
    """Move the chest a little towards the person on it (the nearest within FOLLOW_M and FOLLOW_DEG); False when
    nobody is there."""
    near = [p.xyz for p in people if abs(np.linalg.norm(p.xyz) - np.linalg.norm(chest.xyz)) <= FOLLOW_M
            and apart_deg(p.xyz, chest.xyz) <= FOLLOW_DEG]
    if not near:
        return False
    best = min(near, key=lambda q: np.linalg.norm(q - chest.xyz))
    chest.xyz = chest.xyz + FOLLOW_GAIN * (best - chest.xyz)
    chest.seen_s = now_s
    return True


def heart_map(window: np.ndarray, config, first_bin: int, fs: float, chest: Chest,
              mirror=(False, False)) -> Heart | None:
    """`window`: [frame, tx * rx, bin] of the bins first_bin, first_bin + 1, ... (estimate.responses), the newest
    HEART_S. None when it holds less than 4 s or no range bin lies on the chest. Adds the centre found to
    chest.centres."""
    step = max(1, int(round(fs / WORK_FS)))
    n = (len(window) // step) * step
    work_fs = fs / step
    if n / fs < 4.0:
        return None
    slow = window[len(window) - n:].reshape(n // step, step, *window.shape[1:]).mean(1)          # [t, ch, bin]
    res, bias = config.range_resolution_m, calibration.active().range_bias_m
    aim = chest.xyz
    if chest.centres:                                     # around the last centres while they stay on the chest
        middle = np.median(np.array(chest.centres), axis=0)
        if apart_deg(middle, chest.xyz) <= SPAN_DEG / 2:
            aim = middle
        else:
            chest.centres.clear()
    reach = float(np.linalg.norm(aim))
    bins = [b for b in range(slow.shape[2]) if abs((first_bin + b) * res - bias - reach) <= SPAN_M]
    if not bins:
        return None
    h0, v0 = bearing(aim)
    hs = h0 + np.arange(-SPAN_DEG, SPAN_DEG + 1e-9, STEP_DEG)
    vs = v0 + np.arange(-SPAN_DEG, SPAN_DEG + 1e-9, STEP_DEG)
    hh, vv = np.meshgrid(hs, vs)                                                          # [v, h]
    beams = steering(config, toward(hh.ravel(), vv.ravel()), mirror)                     # [ch, direction]
    z = np.einsum("tcb,cd->tbd", slow[:, :, bins], beams).reshape(len(slow), -1)          # [t, bin * direction]
    centres, radii = circle_fit(z)
    phase = np.unwrap(np.angle(z - centres), axis=0)
    displacement = signal.detrend(phase * config.wavelength_m / (4 * np.pi), axis=0)      # m
    nfft = 1 << int(np.ceil(np.log2(4 * len(displacement))))
    power = np.abs(np.fft.rfft(displacement * np.hanning(len(displacement))[:, None], nfft, axis=0)) ** 2
    freq = np.fft.rfftfreq(nfft, 1 / work_fs)
    in_breath = np.flatnonzero((freq >= BREATH_BAND_HZ[0]) & (freq <= BREATH_BAND_HZ[1]))
    strongest = int(np.argmax(radii))               # the cell where the chest moves most clearly (a cell of pure noise
    #                                                 has a small circle, and its unwrapped phase wanders by metres)
    breath_hz = float(freq[in_breath[np.argmax(power[in_breath, strongest])]])
    heart = (freq >= HEART_BAND_HZ[0]) & (freq <= HEART_BAND_HZ[1])
    for k in range(2, HARMONICS + 1):                                                     # breathing harmonics out
        heart &= np.abs(freq - k * breath_hz) > NOTCH_HZ
    noise = (freq >= NOISE_BAND_HZ[0]) & (freq <= min(NOISE_BAND_HZ[1], 0.45 * work_fs))
    if not heart.any() or not noise.any():
        return None
    heart_power = power[heart].mean(0)
    strength = 10 * np.log10(heart_power * radii ** 2 + 1e-30)                             # [bin * direction]
    grid = (strength - strength.max()).reshape(len(bins), *hh.shape)                      # dB under the strongest
    b = int(np.argmax(grid.max(axis=(1, 2))))                                             # the range bin
    top = grid[b]
    i, j = np.unravel_index(int(np.argmax(top)), top.shape)
    v_c = vs[i] + (STEP_DEG * _vertex(*top[i - 1:i + 2, j]) if 0 < i < len(vs) - 1 else 0.0)
    h_c = hs[j] + (STEP_DEG * _vertex(*top[i, j - 1:j + 2]) if 0 < j < len(hs) - 1 else 0.0)
    along = grid[:, i, j]                                                                 # the distance (y axis)
    reach = (first_bin + bins[b] + (_vertex(*along[b - 1:b + 2]) if 0 < b < len(bins) - 1 else 0.0)) * res - bias
    chest.centres = (chest.centres + [reach * toward(h_c, v_c)])[-SMOOTH:]
    best = b * hh.size + i * len(hs) + j
    in_band = np.flatnonzero(heart)
    rate_hz = float(freq[in_band[np.argmax(power[in_band, best])]])
    rms = float(np.sqrt(np.mean(bandpass(displacement[:, best], work_fs, HEART_BAND_HZ) ** 2)))
    snr = 10 * np.log10(heart_power[best] / (power[noise, best].mean() + 1e-30) + 1e-30)
    distances = np.array([(first_bin + k) * res - bias for k in bins])
    return Heart(np.median(np.array(chest.centres), axis=0), float(snr), rms * 1e6, rate_hz * 60, breath_hz * 60,
                 hs, vs, top, distances, grid[:, i, :], len(strength))
