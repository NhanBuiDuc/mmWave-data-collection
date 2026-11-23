"""Board calibration: range bias and per-antenna phase, measured once with a target on boresight.

Why: the antenna geometry is known (dsp/angle.py), but every board adds its own small phase to
each RX / TX path and a constant delay to the range. On our board two recordings with the
antenna pointed straight at a person both read azimuth -10 ... -17 deg instead of 0: a
systematic offset that no estimator can remove without a reference. TI's SDK handles this with
the same procedure (`compRangeBiasAndRxChanPhase`): put a target at a known distance exactly
on boresight, measure, store the corrections.

    radarpipe calibrate --cfg configs/base_line.cfg --distance 0.60

writes `calibration.json`; every later command loads it (cli.py) and
* dsp/angle.virtual_array multiplies each element by its phase correction,
* ranges reported by the live tracker and the BP front end subtract `range_bias_m`.
Without the file everything behaves as before (identity calibration).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path

import numpy as np

DEFAULT_PATH = Path("calibration.json")


@dataclass(frozen=True)
class Calibration:
    range_bias_m: float = 0.0                                   # measured minus true distance
    phase_deg: dict[str, float] = field(default_factory=dict)   # "tx-rx" -> phase to ADD to that element
    note: str = ""

    def factor(self, tx: int, rx: int) -> complex:
        return complex(np.exp(1j * np.radians(self.phase_deg.get(f"{tx}-{rx}", 0.0))))

    @property
    def identity(self) -> bool:
        return self.range_bias_m == 0.0 and not self.phase_deg

    def save(self, path: Path = DEFAULT_PATH) -> None:
        Path(path).write_text(json.dumps({"range_bias_m": self.range_bias_m, "phase_deg": self.phase_deg,
                                          "note": self.note}, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path = DEFAULT_PATH) -> "Calibration":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(float(d.get("range_bias_m", 0.0)), {k: float(v) for k, v in d.get("phase_deg", {}).items()},
                   d.get("note", ""))


_active = Calibration()
_generation = 0                 # bumped by use(): cache key for whatever is derived from the calibration


def active() -> Calibration:
    return _active


def generation() -> int:
    return _generation


def use(calibration: Calibration | None) -> None:
    """Set the calibration applied by dsp/angle and the range reports (None = identity)."""
    global _active, _generation
    _active = calibration or Calibration()
    _generation += 1


def load_default(path: Path = DEFAULT_PATH) -> Calibration | None:
    """Activate `calibration.json` if it exists; returns it (None when there is none)."""
    if not Path(path).exists():
        return None
    use(Calibration.load(path))
    return _active


def estimate(channels: np.ndarray, config, distance_m: float | None = None,
             search_m: tuple[float, float] = (0.2, 2.0)) -> tuple[Calibration, dict]:
    """Calibration from channels [frame, virt, bin] of ONE target on boresight (a person sitting
    still and breathing, chest centred on the antenna, or a moving corner reflector).

    The target is the range bin with the most moving power inside `search_m`; its principal
    vector should be a flat phase front, so each element's phase (relative to the first) is the
    correction. The range bias needs the true `distance_m` (antenna to chest surface).
    Returns (calibration, report) with what was measured before the correction."""
    from radarpipe.dsp import angle, spectral
    from radarpipe.dsp import slowtime as sig
    use(None)                                                     # measure against the raw geometry
    res = config.range_resolution_m
    moving = channels - channels.mean(axis=0)
    power = sig.moving_power(channels)
    lo, hi = config.bin_gate(*search_m, first=1)
    hi = min(hi, len(power) - 2)
    b = lo + int(np.argmax(power[lo:hi + 1]))
    measured_m = spectral.interpolate_peak(10 * np.log10(power + 1e-30), b) * res
    weights = sig.principal_vector(moving[:, :, b])
    positions, signs = angle.virtual_array(config.tx_order, config.rx_channels)
    e = weights * signs
    az, el, coherence = angle.array_direction(weights, config.tx_order, config.rx_channels)
    ref = e[0] / abs(e[0])
    phase = {}
    for i, (tx, rx) in enumerate((t, r) for t in config.tx_order for r in config.rx_channels):
        phase[f"{tx}-{rx}"] = round(float(-np.degrees(np.angle(e[i] / ref))), 1)
    bias = 0.0 if distance_m is None else round(float(measured_m - distance_m), 4)
    report = {"bin": b, "measured_range_m": float(measured_m), "azimuth_before_deg": az, "elevation_before_deg": el,
              "coherence": coherence, "snr_db": float(10 * np.log10(power[b] / (np.median(power) + 1e-30)))}
    return Calibration(bias, phase), report
