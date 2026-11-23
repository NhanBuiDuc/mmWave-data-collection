"""Radar configuration: parse a TI mmWave SDK .cfg file and derive every physical quantity.

Everything else in the package reads parameters from RadarConfig, so a .cfg file (the one
sent to the radar, saved next to each recording) is the single source of truth.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

LIGHT_SPEED = 299_792_458.0

# lvdsStreamCfg <subFrameIdx> <enableHeader> <dataFmt=1 ADC> <enableSW>: raw ADC, no header
LVDS_ADC_STREAM = "lvdsStreamCfg -1 0 1 0"


def read_commands(path: Path) -> list[str]:
    """Non-empty, non-comment lines of a .cfg file ('%' starts a comment)."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip() and not line.strip().startswith("%")]


def _fields(commands: list[str], name: str) -> list[list[str]]:
    return [line.split()[1:] for line in commands if line.split()[0] == name]


@dataclass(frozen=True)
class RadarConfig:
    """Parameters of one chirp/frame configuration (single profile, no sub-frames)."""

    commands: tuple[str, ...]
    rx_mask: int
    tx_mask: int
    complex_output: bool
    sample_swap: int              # adcbufCfg: 1 = Q in LSB (Q first in the LVDS stream)
    start_freq_ghz: float
    idle_time_us: float
    adc_start_us: float
    ramp_end_us: float
    slope_mhz_per_us: float
    num_samples: int
    sample_rate_ksps: float
    tx_per_chirp: tuple[int, ...]  # TX number (1-3) of each chirp in one loop, in order
    num_loops: int
    num_frames: int
    frame_period_ms: float

    # ------------------------------------------------------------------ parsing
    @classmethod
    def from_commands(cls, commands: list[str]) -> "RadarConfig":
        channel = _fields(commands, "channelCfg")[0]
        adc = _fields(commands, "adcCfg")[0]
        adcbuf = _fields(commands, "adcbufCfg")[0]
        profile = _fields(commands, "profileCfg")[0]
        frame = _fields(commands, "frameCfg")[0]

        tx_of_chirp = {}
        for chirp in _fields(commands, "chirpCfg"):
            start, end, mask = int(chirp[0]), int(chirp[1]), int(chirp[7])
            for index in range(start, end + 1):
                tx_of_chirp[index] = mask.bit_length()          # mask 1/2/4 -> TX1/2/3
        first, last = int(frame[0]), int(frame[1])

        return cls(
            commands=tuple(commands),
            rx_mask=int(channel[0]),
            tx_mask=int(channel[1]),
            complex_output=int(adc[1]) != 0,
            sample_swap=int(adcbuf[2]),
            start_freq_ghz=float(profile[1]),
            idle_time_us=float(profile[2]),
            adc_start_us=float(profile[3]),
            ramp_end_us=float(profile[4]),
            slope_mhz_per_us=float(profile[7]),
            num_samples=int(profile[9]),
            sample_rate_ksps=float(profile[10]),
            tx_per_chirp=tuple(tx_of_chirp[i] for i in range(first, last + 1)),
            num_loops=int(frame[2]),
            num_frames=int(frame[3]),
            frame_period_ms=float(frame[4]),
        )

    @classmethod
    def from_file(cls, path: Path) -> "RadarConfig":
        return cls.from_commands(read_commands(path))

    # ------------------------------------------------------------------ capture
    def capture_commands(self, frames: int) -> list[str]:
        """Commands to send for a DCA1000 capture: raw-ADC LVDS stream on, finite frame count."""
        out = []
        for line in self.commands:
            name = line.split()[0]
            if name == "lvdsStreamCfg":
                line = LVDS_ADC_STREAM
            elif name == "frameCfg":
                fields = line.split()
                fields[4] = str(frames)
                line = " ".join(fields)
            out.append(line)
        if LVDS_ADC_STREAM not in out:
            out.insert(out.index("sensorStart") if "sensorStart" in out else len(out), LVDS_ADC_STREAM)
        if out[-1] != "sensorStart":
            out.append("sensorStart")
        return out

    # ------------------------------------------------------------------ derived
    @property
    def rx_channels(self) -> tuple[int, ...]:
        """RX numbers (1-4) enabled by channelCfg, in stream order."""
        return tuple(i + 1 for i in range(4) if self.rx_mask >> i & 1)

    @property
    def num_rx(self) -> int:
        return len(self.rx_channels)

    @property
    def tx_order(self) -> tuple[int, ...]:
        """Distinct TX numbers in the order they fire within a loop."""
        return tuple(dict.fromkeys(self.tx_per_chirp))

    @property
    def chirps_per_loop(self) -> int:
        return len(self.tx_per_chirp)

    @property
    def chirps_per_frame(self) -> int:
        return self.chirps_per_loop * self.num_loops

    @property
    def bytes_per_frame(self) -> int:
        return self.num_samples * self.num_rx * self.chirps_per_frame * (4 if self.complex_output else 2)

    @property
    def sample_rate_hz(self) -> float:
        return self.sample_rate_ksps * 1e3

    @property
    def slope_hz_per_s(self) -> float:
        return self.slope_mhz_per_us * 1e12

    @property
    def range_resolution_m(self) -> float:
        """Metres per range bin: c * fs / (2 * slope * N)."""
        return LIGHT_SPEED * self.sample_rate_hz / (2 * self.slope_hz_per_s * self.num_samples)

    @property
    def num_range_bins(self) -> int:
        """Usable range bins: complex (1x) sampling keeps all N (beat tones are positive
        frequencies, no mirror image), real sampling only N/2."""
        return self.num_samples if self.complex_output else self.num_samples // 2

    @property
    def range_axis_m(self):
        """Range of the centre of every usable bin [num_range_bins] (numpy array)."""
        import numpy as np
        return np.arange(self.num_range_bins) * self.range_resolution_m

    def range_bin(self, range_m: float) -> int:
        """Nearest range bin, clipped to the usable ones."""
        return int(min(max(round(range_m / self.range_resolution_m), 0), self.num_range_bins - 1))

    def bin_gate(self, lo_m: float, hi_m: float, first: int = 0) -> tuple[int, int]:
        """(lo_bin, hi_bin) inclusive: the bins whose centres lie inside [lo_m, hi_m], never
        below `first` nor beyond the last usable bin; at least one bin."""
        res, last = self.range_resolution_m, self.num_range_bins - 1
        lo = min(max(first, int(-(-lo_m // res))), last)
        return lo, max(lo, min(last, int(hi_m // res)))

    @property
    def center_freq_hz(self) -> float:
        """Frequency at the middle of the ADC sampling window."""
        t_mid = self.adc_start_us * 1e-6 + self.num_samples / self.sample_rate_hz / 2
        return self.start_freq_ghz * 1e9 + self.slope_hz_per_s * t_mid

    @property
    def wavelength_m(self) -> float:
        return LIGHT_SPEED / self.center_freq_hz

    @property
    def chirp_period_s(self) -> float:
        return (self.idle_time_us + self.ramp_end_us) * 1e-6

    @property
    def same_tx_interval_s(self) -> float:
        """Time between two chirps of the same TX (the Doppler sampling period)."""
        return self.chirps_per_loop * self.chirp_period_s

    @property
    def max_velocity_mps(self) -> float:
        return self.wavelength_m / (4 * self.same_tx_interval_s)

    @property
    def velocity_resolution_mps(self) -> float:
        return 2 * self.max_velocity_mps / self.num_loops

    @property
    def frame_rate_hz(self) -> float:
        return 1000.0 / self.frame_period_ms

    @property
    def active_duty_cycle(self) -> float:
        """Fraction of the frame spent chirping (IWR6843AOPEVM should stay below 0.5)."""
        return self.chirps_per_frame * self.chirp_period_s / (self.frame_period_ms * 1e-3)

    def summary(self) -> str:
        return (f"{self.num_samples} samples x {self.num_rx} RX x {self.chirps_per_frame} chirps "
                f"(TX {'/'.join(map(str, self.tx_order))} x {self.num_loops} loops), "
                f"{self.bytes_per_frame / 1024:.0f} KB/frame, {self.frame_rate_hz:g} fps, "
                f"{self.range_resolution_m * 100:.1f} cm/bin, v_max {self.max_velocity_mps:.2f} m/s, "
                f"duty {self.active_duty_cycle:.1%}")
