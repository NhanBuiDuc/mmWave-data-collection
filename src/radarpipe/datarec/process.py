"""What the Data Recorder shows: raw ADC, range profile with its noise floor, the same against the IF
frequency (where the receiver high-pass filters act), range-time, the chest bin's I/Q circle and its
displacement. No vital signs and no blood pressure; this is for trying radar configurations.

`Analyzer.push` takes batches of frames (a copy of what the writer stores), `slow` picks the chest bin
about every 2 s and notes one row of numbers, `snapshot` gives the arrays to draw. All of it may fall
behind the radar without losing a frame: the file is written by another thread (recorder.engine.Engine).
"""
from __future__ import annotations

from collections import deque

import numpy as np

from radarpipe import calibration
from radarpipe.config import RadarConfig
from radarpipe.dsp import angle, slowtime
from radarpipe.dsp.filters import bandpass
from radarpipe.dsp.spectral import interpolate_peak, range_fft, split_tx
from radarpipe.io.recording import decode_complex_2lane

C = 299_792_458.0
HPF1_HZ = (175e3, 235e3, 350e3, 700e3)          # profileCfg field 12 (IWR6843AOP datasheet 7.9, first order)
HPF2_HZ = (350e3, 700e3, 1400e3, 2800e3)        # profileCfg field 13
HISTORY_S, RANGE_TIME_S, NOISE_S = 20.0, 10.0, 5.0
RANGE_TIME_MAX_M = 1.5
HEART_BAND_HZ, NOISE_BAND_HZ = (0.8, 3.0), (0.8, 10.0)
PLACE_S, PLACE_MIN_S, PLACE_MIN_DB, PLACE_MOVING_DB = 2.0, 1.0, 6.0, 10.0   # alignment: window, shortest usable, static peak over the median, moving peak over thermal noise


def hpf_codes(config: RadarConfig) -> tuple[int, int, float, float]:
    """(code 1, code 2, corner 1 Hz, corner 2 Hz) of the cfg's profile."""
    fields = next(c.split() for c in config.commands if c.startswith("profileCfg"))
    a, b = int(fields[12]), int(fields[13])
    return a, b, HPF1_HZ[a], HPF2_HZ[b]


def hpf_db(f_hz, f1_hz: float, f2_hz: float):
    """Power response of the two first-order high-pass filters, dB."""
    f = np.maximum(np.asarray(f_hz, float), 1.0)
    return 10 * np.log10(f ** 2 / (f ** 2 + f1_hz ** 2)) + 10 * np.log10(f ** 2 / (f ** 2 + f2_hz ** 2))


def db(x):
    return 10 * np.log10(np.maximum(x, 1e-30))


class Analyzer:
    def __init__(self, config: RadarConfig, gate_m: tuple[float, float] = (0.30, 0.70)):
        self.cfg, self.gate_m = config, gate_m
        self.fs, self.bins = config.frame_rate_hz, config.num_range_bins
        self.range_m = np.asarray(config.range_axis_m)[:self.bins]
        self.if_hz = np.arange(self.bins) * config.sample_rate_hz / config.num_samples
        self.hpf = hpf_codes(config)
        lo, hi = config.bin_gate(*gate_m)
        self.gate = (max(1, lo), hi)
        self.keep = slice(max(1, lo - 2), min(self.bins, hi + 3))             # bins whose channels are kept
        self.rt_bins = int(config.range_bin(RANGE_TIME_MAX_M)) + 1
        channels = config.chirps_per_loop * config.num_rx
        self.chan = np.zeros((int(HISTORY_S * self.fs), channels, self.keep.stop - self.keep.start), np.complex64)
        self.rt = np.zeros((int(RANGE_TIME_S * self.fs), self.rt_bins), np.complex64)
        self.count = 0
        self._acc: deque = deque()                                           # (frames, signal, signal n, noise, noise n)
        self.adc = np.zeros((config.num_rx, config.num_samples), np.complex64)
        self.adc_peak = 0
        self.bin: int | None = None
        self.rows: list[dict] = []
        self.values: dict = {}
        self.move: np.ndarray | None = None                                    # moving power of the kept bins (slow)
        self.place: dict | None = None                                         # alignment read-out, see _place
        self._weights: np.ndarray | None = None                                # antenna response behind it

    # ------------------------------------------------------------------ input
    def push(self, frames: list) -> None:
        cfg, n = self.cfg, len(frames)
        raw = np.frombuffer(b"".join(f.data for f in frames), dtype="<i2")
        adc = decode_complex_2lane(raw, cfg.sample_swap == 1).reshape(n, cfg.chirps_per_frame, cfg.num_rx, cfg.num_samples)
        self.adc = adc[-1, 0]
        self.adc_peak = int(np.abs(raw.astype(np.int32)).max())
        x = split_tx(range_fft(adc, self.bins).astype(np.complex64), cfg.chirps_per_loop)   # [frame, loop, tx, rx, bin]
        power = x.real ** 2 + x.imag ** 2
        diff = x[:, 1:] - x[:, :-1]                                           # one loop apart: the chest cannot move
        noise = (diff.real ** 2 + diff.imag ** 2).sum((0, 1, 2, 3)) / 2
        self._acc.append((n, power.sum((0, 1, 2, 3)), power[..., 0].size, noise, diff[..., 0].size))
        while sum(a[0] for a in self._acc) > NOISE_S * self.fs + n:
            self._acc.popleft()
        mean_loops = x.mean(1)                                                # [frame, tx, rx, bin]
        index = np.arange(self.count, self.count + n)
        self.chan[index % len(self.chan)] = mean_loops.reshape(n, -1, self.bins)[:, :, self.keep]
        self.rt[index % len(self.rt)] = mean_loops[:, 0, 0, :self.rt_bins]
        self.count += n

    # ------------------------------------------------------------------ every 2 s
    def recent(self, seconds: float, ring: np.ndarray) -> np.ndarray:
        n = min(int(seconds * self.fs), self.count, len(ring))
        return ring[np.arange(self.count - n, self.count) % len(ring)]

    def slow(self) -> None:
        """Chest bin = the bin of largest moving power inside the gate over the last 5 s; one row of numbers."""
        data = self.recent(NOISE_S, self.chan)
        if len(data) < 2 * self.fs:
            return
        move = (np.abs(data - data.mean(0)) ** 2).mean((0, 1))               # per kept bin
        local = np.arange(self.keep.start, self.keep.stop)
        inside = (local >= self.gate[0]) & (local <= self.gate[1])
        self.bin = int(local[inside][np.argmax(move[inside])])
        self.move = move
        self._place(move)

    def _place(self, move: np.ndarray) -> None:
        """Alignment read-out, every 2 s: where the target is (range to a fraction of a bin, the bias of the
        active calibration taken off) and in which direction the 12 antennas see it (azimuth / elevation,
        0 / 0 = straight in front of the board). `move` is the moving power of the kept bins (slow()).

        The target is the moving reflector, i.e. the breathing chest: the bin of largest moving power inside the
        gate if it stands PLACE_MOVING_DB above what thermal noise alone would give there. Walls, stands and
        other fixed things do not move and are not taken for it. Only when nothing moves (a plate, a corner
        reflector) the strongest static reflector of the gate is the target; `kind` says which of the two it was.
        Without an angle zero (calibration.active().phase_deg) the board reads about 10-17 deg off on boresight
        (dsp/angle.py)."""
        win = self.recent(PLACE_S, self.chan)
        if len(win) < PLACE_MIN_S * self.fs or not self._acc:
            return
        cfg = self.cfg
        local = np.arange(self.keep.start, self.keep.stop)

        def maxima(v):
            return [i for i in range(1, len(v) - 1) if self.gate[0] <= local[i] <= self.gate[1] and v[i] >= v[i - 1] and v[i] >= v[i + 1]]

        _, nse = self.noise_floor()
        above = db(move / np.maximum(nse[self.keep] / cfg.num_loops, 1e-30))       # moving power over thermal noise, dB
        moving = [i for i in maxima(move) if above[i] >= PLACE_MOVING_DB]
        if moving:
            i = max(moving, key=lambda j: move[j])
            kind, metric, peak_db = "moving", move, float(above[i])
            weights = slowtime.principal_vector(win[:, :, i])
        else:
            power = (np.abs(win) ** 2).mean((0, 1))
            still = maxima(power)
            if not still:
                self.place = self._weights = None
                return
            i = max(still, key=lambda j: power[j])
            kind, metric, peak_db = "static", power, float(db(power[i] / max(float(np.median(power)), 1e-30)))
            x = win[:, :, i]
            weights = np.linalg.eigh(x.conj().T @ x)[1][:, -1].conj()
        az, el, coherence = angle.array_direction(weights, cfg.tx_order, cfg.rx_channels)
        fine = self.keep.start + interpolate_peak(np.log(metric + 1e-30), i)
        range_m = fine * cfg.range_resolution_m - calibration.active().range_bias_m
        self._weights = weights
        self.place = {"range_cm": float(range_m * 100), "az_deg": az, "el_deg": el, "coherence": coherence, "kind": kind,
                      "peak_db": peak_db, "found": kind == "moving" or peak_db >= PLACE_MIN_DB,
                      "angle_zero": bool(calibration.active().phase_deg)}
        self.values.update({"align_range_cm": self.place["range_cm"], "align_az_deg": az, "align_el_deg": el,
                            "align_coherence": coherence, "align_peak_db": peak_db, "align_moving": float(kind == "moving")})

    def angle_zero(self) -> calibration.Calibration | None:
        """The calibration that makes the direction read just now the zero (phases to add to every antenna,
        as calibration.estimate gives them), or None when no target was found."""
        if self._weights is None or not self.place or not self.place["found"]:
            return None
        cfg = self.cfg
        elements = [(tx, rx) for tx in cfg.tx_order for rx in cfg.rx_channels]
        e = self._weights * np.array([angle.RX_SIGN[rx] for _, rx in elements])
        ref = e[0] / abs(e[0])
        phase = {f"{tx}-{rx}": round(float(-np.degrees(np.angle(e[k] / ref))), 1) for k, (tx, rx) in enumerate(elements)}
        return calibration.Calibration(calibration.active().range_bias_m, phase,
                                       f"Data Recorder: target taken as straight ahead, read azimuth {self.place['az_deg']:+.1f}, "
                                       f"elevation {self.place['el_deg']:+.1f} deg at {self.place['range_cm']:.1f} cm")

    # ------------------------------------------------------------------ for the screen
    def noise_floor(self) -> tuple[np.ndarray, np.ndarray]:
        """(signal + noise, noise) per chirp and bin, mean over the last NOISE_S seconds."""
        sig = sum(a[1] for a in self._acc) / sum(a[2] for a in self._acc)
        nse = sum(a[3] for a in self._acc) / sum(a[4] for a in self._acc)
        return sig, nse

    def snapshot(self) -> dict | None:
        if not self._acc or self.count < self.fs:
            return None
        cfg = self.cfg
        sig, nse = self.noise_floor()
        ref = (self.if_hz >= 1e6) & (self.if_hz <= 2e6)
        floor_rel = db(nse) - np.median(db(nse[ref])) if ref.any() else db(nse)
        model_rel = hpf_db(self.if_hz, *self.hpf[2:]) - (np.median(hpf_db(self.if_hz[ref], *self.hpf[2:])) if ref.any() else 0.0)
        rt = self.recent(RANGE_TIME_S, self.rt)
        moving = np.abs(rt - rt.mean(0)) ** 2
        out = {"count": self.count, "adc": self.adc, "adc_peak": self.adc_peak, "range_m": self.range_m, "if_hz": self.if_hz,
               "signal_db": db(sig), "noise_db": db(nse), "floor_rel_db": floor_rel, "model_rel_db": model_rel,
               "range_time_db": db(moving[::max(1, len(moving) // 400)]).T, "chest": None, "place": self.place}
        if self.bin is not None and self.count > 4 * self.fs:
            k = self.bin - self.keep.start
            data = self.recent(HISTORY_S, self.chan)[:, :, k]
            z, centre, radius, disp, _ = slowtime.site_signal(data, cfg.wavelength_m)
            heart = bandpass(disp, self.fs, HEART_BAND_HZ)
            snr_chirp = max((sig[self.bin] - nse[self.bin]) / max(nse[self.bin], 1e-30), 1e-12)
            snr_frame = snr_chirp * cfg.num_loops * data.shape[1]
            noise_um = 1e6 * cfg.wavelength_m / (4 * np.pi) / np.sqrt(2 * snr_frame) * np.sqrt(
                (NOISE_BAND_HZ[1] - NOISE_BAND_HZ[0]) / (self.fs / 2))
            # between bins (a bin is 4.5-4.9 cm), on the moving power so that fixed objects next to the chest do not pull it
            fine = self.keep.start + interpolate_peak(np.log(self.move + 1e-30), self.bin - self.keep.start)
            if_hz = fine * cfg.sample_rate_hz / cfg.num_samples
            out["chest"] = {"bin": self.bin,
                            "range_cm": float((fine * cfg.range_resolution_m - calibration.active().range_bias_m) * 100),
                            "if_khz": float(if_hz / 1e3), "hpf_db": float(hpf_db(if_hz, *self.hpf[2:])),
                            "snr_chirp_db": float(db(snr_chirp)), "noise_um": float(noise_um),
                            "heart_rms_um": float(np.sqrt(np.mean(heart ** 2)) * 1e3), "radius": float(radius),
                            "z": z[::max(1, len(z) // 400)] - centre, "t": (np.arange(len(disp)) - len(disp)) / self.fs,
                            "disp_mm": disp, "heart_um": heart * 1e3}
            self.values.update({k2: v for k2, v in out["chest"].items() if not isinstance(v, np.ndarray)})
        return out

    def note_row(self, seconds: float, lost_bytes: int, frames: int) -> dict:
        """One line of metrics.csv."""
        row = {"t_s": round(seconds, 1), "frames": frames, "bytes_missing": lost_bytes, "adc_peak": self.adc_peak}
        row.update({k: round(v, 3) for k, v in self.values.items() if k not in ("radius",)})
        self.rows.append(row)
        return row
