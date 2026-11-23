"""Virtual-array geometry and beam steering of wavebp_sbpdbp (implementation plan A2 and B9).

Positions are (x, z) of every virtual channel in units of lambda/2, x across (azimuth), z up and
down (elevation), in the channel order of `wavebp_inputs.range_profiles` (v = slot * n_rx + rx).
The response of the array to a source in direction (azimuth az, elevation el) is

    W_v(az, el) = exp(-j * pi * (x_v * sin(az) * cos(el) + z_v * sin(el)))

and steering towards it is X(az, el) = (1 / n) * sum_v conj(W_v) * X_v (WaveBP Eq. 6-7, carried to
two dimensions). The same convention as `dsp.angle` and tests/synthetic.py with x = -column,
z = -row.

Two tables give the positions:
    "angle"   `dsp.angle.TX_POS` / `RX_POS` (SWRU546E Fig. 4-8), the default: on the session
              20261005_Manh_lan1 the 12 channels of the moving chest agree with a plane wave to 0.964
              with it, against 0.737 with the table below
    "plan"    TI's antGeometry table read in slot order, the starting hypothesis of the plan (it puts
              the groups of TX3 and TX2 the other way round)
Neither has been confirmed with a reflector at a known angle: that is what
`phase_calibration.geometry_check` is for, and a geometry stored in a calibration file wins over
both tables. Without a phase calibration the channels are not aligned (RX2 and RX3 are inverted on
this board) and no steered result means anything.

Only numpy; `wavebp_inputs` adds scipy, nothing here needs torch.
"""
from __future__ import annotations

import numpy as np

from radarpipe.bp.wavebp_inputs import FS, HEART_BAND_HZ, to_model_input
from radarpipe.dsp import angle

TABLES = ("angle", "plan")
# [HW] TI antGeometry0 (x) / antGeometry1 (z) of the IWR6843AOP in TI's virtual-antenna order, 3 groups of 4
PLAN_X = (-1, -1, 0, 0, -3, -3, -2, -2, -1, -1, 0, 0)
PLAN_Z = (-1, 0, -1, 0, -3, -2, -3, -2, -3, -2, -3, -2)
AZ_GRID = np.arange(-60, 61, 10)          # [PAPER] azimuth -60 .. 60 deg in steps of 10
EL_GRID = np.arange(-30, 31, 10)          # [OURS] elevation -30 .. 30 deg in steps of 10
GRID = tuple((int(az), int(el)) for el in EL_GRID for az in AZ_GRID)      # 91 (az, el), elevation-major
N_DIRECTIONS = 4                          # [PAPER] BeamDA: 4 random directions and 1 single antenna per window
SINGLE_CHANNEL = 0                        # [OURS] the single-antenna view: v = 0 (TX1 x RX1)
ROW_SIZE = 4                              # [PAPER] WaveBP's array: 4 elements in one line


def positions(tx_order, rx_channels, table: str = "angle") -> np.ndarray:
    """(x, z) [n_tx * n_rx, 2] in lambda/2 for the TX numbers in firing order and the RX numbers in
    stream order (`RadarConfig.tx_order`, `.rx_channels`). "angle" works for any of them; "plan" is
    a table of 12 and stands for 3 TX slots x RX1-4 only."""
    if table == "angle":
        return np.array([(-(angle.TX_POS[tx][0] + angle.RX_POS[rx][0]), -(angle.TX_POS[tx][1] + angle.RX_POS[rx][1]))
                         for tx in tx_order for rx in rx_channels], float)
    if table == "plan":
        if len(tx_order) != 3 or tuple(rx_channels) != (1, 2, 3, 4):
            raise ValueError("the plan's table is for 3 TX slots x RX 1-4, "
                             f"not TX {tuple(tx_order)} x RX {tuple(rx_channels)}")
        return np.column_stack([PLAN_X, PLAN_Z]).astype(float)
    raise ValueError(f"unknown geometry table {table!r}; known: {', '.join(TABLES)}")


def steering_vector(pos: np.ndarray, az_deg: float, el_deg: float) -> np.ndarray:
    """W [n] of the direction (az, el) in degrees for positions [n, 2] (see the module text)."""
    az, el = np.deg2rad(az_deg), np.deg2rad(el_deg)
    return np.exp(-1j * np.pi * (pos[:, 0] * np.sin(az) * np.cos(el) + pos[:, 1] * np.sin(el)))


def steer(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """x [n, ...] complex and W [n] -> (1 / n) * sum_v conj(W_v) * x_v: the channels added in phase
    for the direction of W. One direction serves all range bins."""
    return np.tensordot(np.conj(w), x, axes=(0, 0)) / len(w)


def direction_energies(xk: np.ndarray, pos: np.ndarray, fs: float = FS, band: tuple[float, float] = HEART_BAND_HZ,
                       grid=GRID) -> np.ndarray:
    """xk [n, T] complex, the chest bin of a whole piece -> float [len(grid)], in the order of
    `grid`: the energy of the steered signal in the heart band [OURS: |f| in 0.8-3 Hz of the complex
    signal after removing its mean; the paper follows RF-SCG]. Steering and the FFT are both linear,
    so every channel is transformed once and the directions are combined in the band."""
    f = np.abs(np.fft.fftfreq(xk.shape[-1], 1 / fs))
    spectrum = np.fft.fft(xk - xk.mean(axis=-1, keepdims=True), axis=-1)[:, (f >= band[0]) & (f <= band[1])]
    w = np.array([steering_vector(pos, az, el) for az, el in grid])               # [direction, n]
    return (np.abs(np.conj(w) @ spectrum / len(pos)) ** 2).sum(axis=-1)


def best_direction(xk: np.ndarray, pos: np.ndarray, fs: float = FS, band: tuple[float, float] = HEART_BAND_HZ,
                   grid=GRID) -> tuple[int, int]:
    """(az, el) of `grid` with the most heart-band energy: the one direction used for all test
    windows of a piece [PAPER]. The first one wins a tie."""
    return grid[int(np.argmax(direction_energies(xk, pos, fs, band, grid)))]


def pick_directions(rng: np.random.Generator, n_dir: int = N_DIRECTIONS, grid=GRID) -> np.ndarray:
    """BeamDA: indices into `grid` of `n_dir` different directions, drawn anew for every window in
    every epoch [PAPER]."""
    return rng.choice(len(grid), size=n_dir, replace=False)


def beamda_views(win: np.ndarray, pos: np.ndarray, rng: np.random.Generator, n_dir: int = N_DIRECTIONS,
                 single: int = SINGLE_CHANNEL, grid=GRID) -> np.ndarray:
    """win [n, 4, T] complex (one window: channel x range bin x sample) -> float32
    [n_dir + 1, 2, 4, T]: `n_dir` views steered to the directions of `pick_directions(rng, n_dir, grid)`
    and, last, channel `single` alone, each through `to_model_input` [PAPER, Sec. 5.3]."""
    views = [to_model_input(steer(win, steering_vector(pos, *grid[i]))) for i in pick_directions(rng, n_dir, grid)]
    views.append(to_model_input(win[single]))
    return np.stack(views)


def row4(pos: np.ndarray) -> tuple[np.ndarray, tuple, int]:
    """The "one row of 4" comparison of the plan (WaveBP's own array is a line of 4): the channels
    with the same z and ROW_SIZE consecutive x, of the lowest such row, found from the positions.
    Returns (their indices sorted by x, the azimuth directions at elevation 0, which of the 4 is the
    single-antenna view: the lowest-numbered channel, v = 4 with either table). Use as
        idx, grid, single = row4(pos); beamda_views(win[idx], pos[idx], rng, single=single, grid=grid)"""
    for z in np.unique(pos[:, 1]):                                   # ascending: the lowest row first
        row = np.flatnonzero(pos[:, 1] == z)
        row = row[np.argsort(pos[row, 0], kind="stable")]
        for first in range(len(row) - ROW_SIZE + 1):
            idx = row[first:first + ROW_SIZE]
            if np.all(np.diff(pos[idx, 0]) == 1):
                return idx, tuple((int(az), 0) for az in AZ_GRID), int(np.argmin(idx))
    raise ValueError(f"no row of {ROW_SIZE} channels with consecutive x in this geometry")
