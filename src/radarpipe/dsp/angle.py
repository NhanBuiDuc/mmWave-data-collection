"""Angle of arrival for the IWR6843AOP 2D virtual array.

Geometry from SWRU546E Figure 4-8 (units of lambda/2, x = azimuth column, y = elevation row):
TX1 (0,0), TX3 (0,2), TX2 (2,2); RX4 (0,0), RX2 (1,0), RX3 (0,1), RX1 (1,1).
Virtual element = TX position + RX position, which gives a 4x4 grid with two holes.

RX sign (measured on our board, 2026-09-28, recording 20260928_183633, person at boresight):
horizontal neighbours RX4-RX2 / RX3-RX1 showed about 155 deg (sign aside) and vertical neighbours ~0 deg with the
earlier table (RX1, RX3 inverted). So one antenna of each *horizontal* pair is inverted too:
the consistent table is RX2 and RX3 inverted (diagonal pattern). With it the person comes out
within ~10 deg of boresight, ~1 deg elevation.

The same layout and signs are what TI ships for this board (antGeometry0 / antGeometry1 /
antPhaseRot 1 -1 -1 1 in the AOP people-tracking configs), mirrored in both axes.

Direction of one target (`array_direction`), two steps:
1. coarse, unambiguous: phase differences of neighbouring antennas of the SAME TX
   (`pair_direction`; lambda/2 baselines only, so it is noisy: +-5 deg on a sitting person);
2. fine: the full 12-element array (3-4 x the aperture) searched around the coarse value.
The full array needs the TX-to-TX phases. Measured on three recordings (2026-10-01): TX2-TX1
0 +- 10 deg, TX3-TX1 +13 ... +23 deg, i.e. small, and TI applies no correction either
(compRangeBiasAndRxChanPhase = 1). TDM motion phase is small too: 31 us per chirp slot is
4.5 deg per TX slot at 1 m/s. An earlier note called the full array unreliable; that was before
the RX sign table and the principal-vector conjugation were fixed.

Conventions and what is still open:
* Left/right: AZIMUTH_POSITIVE_IS_LEFT (tentative: one recording with a person behind-left,
  mirrored to the front). Confirm with a person ~45 deg to one side in front of the board.
* A planar array cannot tell front from back; targets behind the board appear mirrored.
* Elevation sign is not calibrated against a known target.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from radarpipe import calibration

TX_POS = {1: (0, 0), 3: (0, 2), 2: (2, 2)}
RX_POS = {4: (0, 0), 2: (1, 0), 3: (0, 1), 1: (1, 1)}
RX_SIGN = {1: 1.0, 2: -1.0, 3: -1.0, 4: 1.0}
AZIMUTH_POSITIVE_IS_LEFT = True


def virtual_array(tx_order: tuple[int, ...], rx_channels: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    """(positions [n_virt, 2] as (col, row), corrections [n_virt]) in the order tx-major,
    rx-minor, matching the [tx, rx] axes produced by split_tx. Multiplying an element vector by
    the corrections undoes the RX sign inversions and, when a board calibration is active
    (radarpipe.calibration), the per-antenna phase errors: real +-1 without one, complex with."""
    cal = calibration.active()
    pos, corr = [], []
    for tx in tx_order:
        for rx in rx_channels:
            pos.append((TX_POS[tx][0] + RX_POS[rx][0], TX_POS[tx][1] + RX_POS[rx][1]))
            corr.append(RX_SIGN[rx] * cal.factor(tx, rx))
    corr = np.array(corr)
    return np.array(pos), (corr.real.astype(np.float32) if cal.identity else corr.astype(np.complex64))


def to_grid(snapshots: np.ndarray, positions: np.ndarray, signs: np.ndarray) -> np.ndarray:
    """[..., n_virt] -> [..., rows, cols] with phase-corrected elements, zeros in the holes."""
    cols, rows = positions[:, 0].max() + 1, positions[:, 1].max() + 1
    grid = np.zeros(snapshots.shape[:-1] + (rows, cols), dtype=np.complex64)
    grid[..., positions[:, 1], positions[:, 0]] = snapshots * signs
    return grid


def angle_spectrum(grid: np.ndarray, n_fft: int = 32) -> np.ndarray:
    """2D spatial FFT power [..., n_fft (elevation), n_fft (azimuth)], centred (fftshift).

    With lambda/2 spacing, spatial bin k maps to sin(angle) = 2*(k - n/2)/n.
    """
    spectrum = np.fft.fftshift(np.fft.fft2(grid, s=(n_fft, n_fft)), axes=(-2, -1))
    return np.abs(spectrum) ** 2


def sine_axis(n_fft: int) -> np.ndarray:
    return 2 * (np.arange(n_fft) - n_fft // 2) / n_fft


def azimuth_profile(grid: np.ndarray, n_fft: int = 64) -> np.ndarray:
    """Azimuth power [..., n_fft] from the FFT along columns, summed over elevation rows."""
    spectrum = np.fft.fftshift(np.fft.fft(grid, n=n_fft, axis=-1), axes=-1)
    return (np.abs(spectrum) ** 2).sum(axis=-2)


def direction(grid: np.ndarray, n_fft: int = 32) -> tuple[float, float]:
    """(azimuth_deg, elevation_deg) of the strongest spatial peak of one snapshot grid."""
    power = angle_spectrum(grid, n_fft)
    row, col = np.unravel_index(np.argmax(power), power.shape)
    s = sine_axis(n_fft)
    return from_wavenumbers(np.pi * s[col], np.pi * s[row])


# ------------------------------------------------------------------ direction of one target
def from_wavenumbers(kx: float, ky: float) -> tuple[float, float]:
    """Phase steps per lambda/2 element along columns (kx = pi sin(az) cos(el)) and rows
    (ky = pi sin(el)) -> (azimuth_deg, elevation_deg); clipped to the visible region."""
    el = np.arcsin(np.clip(ky / np.pi, -1, 1))
    az = np.arcsin(np.clip(kx / np.pi / max(np.cos(el), 1e-6), -1, 1))
    return float(np.degrees(az)), float(np.degrees(el))


def beam_weights(tx_order, rx_channels, directions_deg) -> np.ndarray:
    """[n_virt, n_beams] weights that steer the virtual channels (tx-major, rx-minor) to each (azimuth, elevation)
    in degrees, RX signs (and an active calibration) undone, 1 / n_virt gain. `channels @ W` gives the beams."""
    pos, corr = virtual_array(tuple(tx_order), tuple(rx_channels))
    W = []
    for az, el in directions_deg:
        a, e = np.radians(az), np.radians(el)
        steer = np.exp(1j * np.pi * (pos[:, 0] * np.sin(a) * np.cos(e) + pos[:, 1] * np.sin(e)))
        W.append(np.conj(steer) * corr / len(pos))
    return np.array(W).T.astype(np.complex64)


@lru_cache(maxsize=8)
def _geometry(tx_order: tuple, rx_channels: tuple, calibration_generation: int):
    """Per array layout (and calibration), computed once: element columns / rows, corrections,
    and the index pairs of horizontally / vertically neighbouring elements of the same TX."""
    positions, corrections = virtual_array(tx_order, rx_channels)
    n_rx = len(rx_channels)
    h_pairs, v_pairs = [], []
    for t in range(len(tx_order)):
        where = {tuple(positions[i]): i for i in range(t * n_rx, (t + 1) * n_rx)}
        for (c, r), i in where.items():
            if (c + 1, r) in where:
                h_pairs.append((i, where[(c + 1, r)]))
            if (c, r + 1) in where:
                v_pairs.append((i, where[(c, r + 1)]))
    return (positions[:, 0].astype(float), positions[:, 1].astype(float), corrections,
            np.array(h_pairs).T, np.array(v_pairs).T)


def _geometry_of(tx_order, rx_channels):
    return _geometry(tuple(tx_order), tuple(rx_channels), calibration.generation())


def _pair_wavenumbers(e: np.ndarray, h_pairs: np.ndarray, v_pairs: np.ndarray) -> tuple[float, float]:
    h = np.sum(e[h_pairs[1]] * np.conj(e[h_pairs[0]]))
    v = np.sum(e[v_pairs[1]] * np.conj(e[v_pairs[0]]))
    return float(np.angle(h)), float(np.angle(v))


def pair_direction(weights: np.ndarray, tx_order, rx_channels) -> tuple[float, float]:
    """(azimuth, elevation) from phase differences of neighbouring antennas of the *same* TX:
    independent of TX-to-TX phases, never ambiguous, but only lambda/2 of aperture."""
    _, _, corrections, h_pairs, v_pairs = _geometry_of(tx_order, rx_channels)
    return from_wavenumbers(*_pair_wavenumbers(weights * corrections, h_pairs, v_pairs))


def array_direction(weights: np.ndarray, tx_order, rx_channels, span: float = 1.2) -> tuple[float, float, float]:
    """(azimuth_deg, elevation_deg, coherence) of one target from its 12-element response
    (principal vector of the bin, [tx * rx]).

    Coarse `pair_direction`, then the conventional beamformer |sum e_i exp(-j(kx c_i + ky r_i))|
    of the whole array is maximised within +-`span` rad of it (two nested grids, final step
    0.01 rad ~ 0.2 deg). The window is narrower than the distance to the first sidelobe of the
    4-element aperture (~2.4 rad), so the search cannot lock onto one. coherence = beamformer
    output / sum |e_i| (1 = a perfect plane wave; low = several reflectors or noise).

    The steering vector separates into a column and a row factor, so a grid costs two small
    matrices and one product instead of a 3-D array of exponentials (it runs for every detected
    point, ten times a second)."""
    col, row, corrections, h_pairs, v_pairs = _geometry_of(tx_order, rx_channels)
    e = weights * corrections
    kx, ky = _pair_wavenumbers(e, h_pairs, v_pairs)
    for half, steps in ((span, 25), (span / 12, 21)):
        gx = kx + np.linspace(-half, half, steps)
        gy = ky + np.linspace(-half, half, steps)
        power = np.abs((np.exp(-1j * np.outer(gy, row)) * e) @ np.exp(-1j * np.outer(gx, col)).T)   # [ky, kx]
        iy, ix = divmod(int(np.argmax(power)), steps)
        kx, ky = float(gx[ix]), float(gy[iy])
    az, el = from_wavenumbers(kx, ky)
    return az, el, float(power[iy, ix] / (np.abs(e).sum() + 1e-30))


def to_xyz(range_m: np.ndarray, az_deg: np.ndarray, el_deg: np.ndarray) -> np.ndarray:
    """Cartesian points [n, 3]: x right, y forward (boresight), z up."""
    az, el = np.radians(az_deg), np.radians(el_deg)
    lateral = -1.0 if AZIMUTH_POSITIVE_IS_LEFT else 1.0
    return np.column_stack([lateral * range_m * np.cos(el) * np.sin(az),
                            range_m * np.cos(el) * np.cos(az),
                            -range_m * np.sin(el)])          # grid rows grow downwards


def from_xyz(xyz: np.ndarray) -> tuple[float, float, float]:
    """Inverse of `to_xyz` for one point: (range m, azimuth deg, elevation deg), same conventions."""
    x, y, z = (float(v) for v in xyz)
    rng = float(np.sqrt(x * x + y * y + z * z))
    lateral = -1.0 if AZIMUTH_POSITIVE_IS_LEFT else 1.0
    az = float(np.degrees(np.arctan2(lateral * x, y)))
    el = float(np.degrees(np.arcsin(np.clip(-z / max(rng, 1e-9), -1.0, 1.0))))
    return rng, az, el


def side(x_m: float, range_m: float, centre_deg: float = 10.0) -> str:
    """"left" / "centre" / "right" of the radar (x right) with a +-`centre_deg` centre sector."""
    if abs(x_m) <= range_m * np.sin(np.radians(centre_deg)):
        return "centre"
    return "right" if x_m > 0 else "left"
