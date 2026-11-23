"""The signal chain of the Recorder, one step at a time, computed only when somebody looks.

    1 adc            raw ADC: I/Q samples of one chirp
    2 fft            range FFT: tone frequency -> distance
    3 target         which range bin is the chest (the one that moves)
    4 phase          I/Q of that bin over time -> circle fit -> unwrapped phase
    5 displacement   phase * wavelength / 4 pi -> chest displacement
    6 vitals         band-pass + spectrum -> breathing rate, heart rate
    7 bp             not computed: no model has shown skill on people it has not seen

Three levels of work, to keep the recording light:
  * always: level, DC and clipping of the newest frame and the share of lost frames (no FFT);
  * tracking (`active`, or a step 2-6 is open): range FFT of every frame, 22 s of history, chest
    bin, chest motion, and the watch for somebody or something else moving in range - needed for
    the warnings while a segment is recorded;
  * the open step (`view`): the arrays its picture needs, and the rates when `want_rates`.
Switching tracking on starts an empty history, so a picture needs a few seconds to fill.

No Qt here, and no threads but the SCG heart rate's (SCG_EVERY_S): `push` takes frames, `snapshot` (a few
times a second) returns what the screen needs, `slow` (every couple of seconds) chooses the chest bin and
estimates the rates.
Live and review use this same code. The signal processing itself is radarpipe.dsp.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import queue
import threading

import numpy as np

from radarpipe import calibration
from radarpipe.config import RadarConfig
from radarpipe.dsp import angle, heart_rate, scg, slowtime, vitals
from radarpipe.dsp.spectral import interpolate_peak, power_db, range_fft, split_tx, to_db
from radarpipe.io.recording import decode_complex_2lane
from radarpipe.live import tracking

VIEWS = ("adc", "fft", "target", "phase", "displacement", "vitals", "bp")
TRACKED_VIEWS = VIEWS[1:6]   # these need the range FFT history
HISTORY_S = 32.0             # virtual channels kept per range bin (heart rate needs 20 s, the SCG chain 30 s)
RATES_WINDOW_S, RATES_MIN_S = 20.0, 10.0
# heart-rate chain of the live view. "SP1" (results/spbench/FINDINGS.md, rounds 15-16): chest bin +-14 cm and a 4-s
# STFT in dsp.heart_rate; replayed as the live view runs (Hann range window kept, 20-s window, last 10 s) against a
# Polar H10 it halves the error of "E0" (5.83 -> 2.83 /min). Opt-in until it has been tried on a live session.
HR_CHAIN = "E0"
# "the heartbeat is not seen" (SP chains only; results/spbench/FINDINGS.md, weak-heartbeat flag): more than half of the
# rates of the last WEAK_WINDOW_S have a confidence below WEAK_CONFIDENCE. Threshold fixed on 7 recordings (10th
# percentile of the good rates); on 4 others it flagged 68 % of the session where the radar never saw the heartbeat
# (Farchan, error 21 /min) and 0 % of the three where it did.
WEAK_CONFIDENCE, WEAK_WINDOW_S, WEAK_SHARE = 1.095, 60.0, 0.5
# SP5's |s''| signals raise every confidence (median +0.03-0.14): its own threshold by the same rule (10th percentile of
# the good rates of the 7 select recordings, live replay, live_replay_SP4,SP5.csv): Farchan 66 %, Phuc 85 % flagged,
# Nghi 36 %, the other 11 recordings 0-1 % (with 1.095 Farchan was flagged 2 %)
WEAK_CONFIDENCE_SP5 = 1.139
# "SCG": the beat-to-beat rate of dsp.scg (SCG band, 30-s window, 60 / median beat interval) - ~2 s of work, so it runs
# on the last scg.WINDOW_S every SCG_EVERY_S in a thread of its own (in slow() it would hold up the frames: the engine
# keeps only 2 s of them); the newest finished window's rate is shown until the next one, and only if that window passed
# scg's quality gate (Beats.ok; weak = it failed). First rate ~32 s after tracking starts. Replayed against the H10 over
# the last 10 s (results/spbench/FINDINGS.md, round 23): select 2.97, confirm 3.21 /min on the 57 % of ticks it shows
# (SP5 2.28 / 3.43 without Farchan, where SCG shows nothing and SP5 is 27 /min off) - not better than SP5 for the live
# view: the window is 30 s long and ~8 s old; against the H10 over its own 30 s it is 1.2 /min off.
SCG_EVERY_S = 15.0
# take a 1-Hz line artefact (sessions/20261005_Nhan_lan1) out before the heart rate (dsp.artefacts.remove_lines;
# results/spbench/FINDINGS.md: replayed with that artefact added, SP1 13.4 -> 8.5 /min, clean recordings unchanged;
# +~30 ms per slow() with SP1, +~75 ms with SP4). Opt-in.
REMOVE_LINES = False
MOTION_WINDOW_S = 5.0        # chest displacement peak-to-peak is taken over this
PLACE_S = 2.0                # the distance of the chest (to a fraction of a bin) is taken over this ...
DIRECTION_S = 5.0            # ... and its direction over this: on a breathing chest a 2 s reading swings by
                             # several degrees (session 20261005_Manh_lan1: SD 2-5 deg over 2 s, 1-4 deg over 5 s)
PLACE_FLOOR_DB, PLACE_FAR_M = 10.0, 1.5      # a chest moves at least this far above what the quiet bins beyond
                             # PLACE_FAR_M show (their 10th percentile); less = nobody there
PHASE_S, TARGET_S, TARGET_ROWS = 10.0, 10.0, 100
RAW_S, MAP_ROWS = 1.0, 100   # the raw-ADC map: last second, at most this many rows
TREND_POINTS = 240           # ADC level history (one point per snapshot: a minute at 4 per second)
BIN_WINDOW_S = 3.0           # the chest bin is the bin that moved most in this window ...
BIN_SWITCH_RATIO, BIN_SWITCH_COUNT = 2.0, 2      # ... and changes only for a clearly better bin, twice in a row
FIRST_PEAK_SHARE = 0.25      # first choice: the nearest peak that has this share of the strongest one
PRESENT_SHARE = 0.25         # the subject is "still there" while its bin keeps this share of its own usual moving
                             # power; then no mover elsewhere, however strong, takes over as the subject
LOSS_WINDOW_S, LOSS_LIMIT = 3.0, 0.02            # more loss than this: no rates
FULL_SCALE = 32768           # int16 ADC counts
SATURATION_LEVEL = 32000     # |int16| at or above this counts as clipped
MOTION_SMOOTHING = 0.4
DERIVED_EVERY = 2            # chest motion and the heavier pictures on every 2nd snapshot
RATES_EVERY = 2              # the rates on every 2nd slow() unless step 6 is open
DISPLAY_POINTS, IQ_POINTS, SPECTRUM_MAX_HZ = 1000, 400, 3.5
EMPTY, PRESENT, LOST = 0, 1, 2                   # rows of the raw-ADC map
# Somebody or something else in range. The subject is the chest bin (the stable, strongest mover
# in the gate). Anything that moves outside the subject's own bins, nearly as strongly, and whose
# motion is not a copy of the subject's (a multipath reflection of the subject moves like the
# subject) is reported: the operator sitting down beside the subject, a person walking past,
# an arm reaching in. It is only reported - no data are changed or dropped.
GATE_M = (0.30, 0.70)        # where a chest is looked for: the seat is 40-50 cm from the radar
GUARD_M = 0.18               # reflections this close to the chest bin are the subject's own body
WATCH_FIRST_BIN = 2          # bins 0-1 hold the radar's own leakage; from 9 cm on a hand or an arm can be seen
OTHER_WINDOW_S, OTHER_COPY_S = 2.0, 4.0
OTHER_ON_DB, OTHER_OFF_DB = -6.0, -10.0          # its moving power relative to the subject's: raise / clear
OTHER_FLOOR_DB = 10.0        # ... and this far above the median moving power of all watched bins
OTHER_COPY = 0.7             # |correlation| with the subject's motion from here on: a reflection of the subject
OTHER_ON_COUNT, OTHER_OFF_COUNT = 2, 4           # evaluations in a row (two a second) to raise / clear


@dataclass
class Snapshot:
    frame: int                 # radar frame number of the newest sample
    # --- always: the newest frame of one RX, and the share of lost frames
    rx: int
    i_peak: float              # over all chirps of the newest frame, ADC counts
    q_peak: float
    rms: float                 # per component
    dc: complex
    peak_fs: float             # larger peak / full scale, 0 .. 1
    saturation: float          # fraction of the newest frame's int16 values (all RX) at the clipping level
    loss: float                # fraction of frames lost or damaged in the last LOSS_WINDOW_S
    # --- while tracking (bin is -1 otherwise)
    tracking: bool
    history_s: float           # seconds of range-FFT history collected so far
    bin: int
    range_m: float
    locked: bool
    confidence: float          # share of the moving power inside the chosen bin and its neighbours, 0 .. 1
    intruder: bool             # a second, independent moving reflector is in range (see GUARD_M ...)
    other_m: float             # where the strongest mover outside the subject's bins is (nan: none looked at)
    other_db: float            # its moving power relative to the subject's
    other_copy: float          # |correlation| of its motion with the subject's (1 = a reflection of the subject)
    fine_m: float              # distance of the chest to a fraction of a range bin (nan: not tracked)
    azimuth_deg: float         # where the 12 antennas see it: 0 / 0 = straight in front of the board. Signs as in
    elevation_deg: float       # dsp/angle.py (which side is "left" and which is "up" is not verified on this board)
    coherence: float           # 1 = one reflector seen alike by all antennas; low = no clear direction
    disp_pp_mm: float          # chest displacement, peak to peak over MOTION_WINDOW_S
    motion_mm_s: float         # body-surface speed
    motion: str                # still / slight / moderate / strong
    breath_bpm: float | None   # only when the rates are wanted
    heart_bpm: float | None
    # --- the pipeline step that is open, and the arrays of its picture (None: still filling)
    view: str | None
    data: dict | None
    heart_weak: bool = False   # SP heart-rate chains: the heartbeat has not been seen for a while (WEAK_*)

    @property
    def range_cm(self) -> float:
        return self.range_m * 100


class Processor:
    def __init__(self, config: RadarConfig, range_max_m: float = 3.0, gate_m: tuple[float, float] = GATE_M):
        self.config, self.fs = config, config.frame_rate_hz
        self.nb = min(config.num_range_bins, config.range_bin(range_max_m) + 1)
        self.range_m = config.range_axis_m[:self.nb]
        self.gate_m = (float(gate_m[0]), float(gate_m[1]))     # metres; the bins follow from the config
        self.gate = config.bin_gate(*gate_m, first=1)
        self.guard = max(1, round(GUARD_M / config.range_resolution_m))
        self.n = int(HISTORY_S * self.fs)
        self.buf = np.zeros((2 * self.n, len(config.tx_order) * config.num_rx, self.nb), np.complex64)
        self.end = self.count = 0
        self.last_index = -1
        # set by the window (plain attributes, read by the processing thread)
        self.active = False                    # track the chest although no step is open
        self.view: str | None = None           # the pipeline step whose picture is wanted
        self.want_rates = False                # breathing / heart rate although step 6 is closed
        self.wide_band = False                 # after exercise: heart rates up to 180 /min
        self.hr_chain = HR_CHAIN               # "E0" (+-1 bin, 8-s STFT), "SP1" (+-14 cm, 4-s STFT), "SP4" (+ beams),
                                               # "SP2" (+ 15 beams), "SP5" (SP4 + |s''| of every signal,
                                               # dsp.heart_rate.accel_signals); slow() ~40 / 80 / 200 / 550 ms;
                                               # "SCG" (dsp.scg, ~2 s per window in its own thread)
        self.remove_lines = REMOVE_LINES       # 1-Hz line artefact taken out before the heart rate
        self._beams: np.ndarray | None = None  # SP2 / SP4 / SCG beam weights [channels, beams], made on first use
        self.scg_job: threading.Thread | None = None   # the SCG window being worked on
        self._scg: scg.Beats | None = None     # the newest finished SCG window ...
        self.scg_end = -1                      # ... and the radar frame of its last sample
        self._scg_next, self._scg_generation = 0, 0    # frame of the next SCG window; reset() makes a running one stale
        self.heart_weak = False                # SP chains: the heartbeat has not been seen for a while (WEAK_*)
        self._weak: deque = deque(maxlen=max(2, int(WEAK_WINDOW_S / 2.0)))      # one entry per rate (every ~2 s)
        self.rx, self.part = 0, "I"            # what step 1 shows
        self.bin: int | None = None
        self.locked = False
        self.confidence = 0.0
        self.intruder, self.other = False, (float("nan"), -99.0, 0.0)      # (range m, dB, copy)
        self._other_run = 0                    # evaluations in a row that disagree with `intruder`
        self._place = (float("nan"), float("nan"), float("nan"), 0.0)       # fine range m, azimuth, elevation, coherence
        self.zero_wanted, self.zero = False, {}    # the window asks: take the present direction as 0 / 0
        self._usual: float | None = None       # usual moving power of the subject's bin (is the subject still there?)
        self.breath_bpm = self.heart_bpm = self.heart_confidence = None
        self.events: queue.SimpleQueue = queue.SimpleQueue()       # ("bin_change", frame, text) for events.csv
        self._request = None                   # bin asked for by the operator, applied by the processing thread
        self._streak = self._snapshots = self._slows = 0
        self._motion: float | None = None
        self._disp_pp = self._saturation = 0.0
        self._vitals: dict | None = None
        self._shown: tuple = (None, None)      # (step, arrays) handed out last: an unchanged dict is not drawn again
        self._loss: deque = deque(maxlen=max(1, int(LOSS_WINDOW_S * self.fs)))
        self._newest = np.zeros((config.chirps_per_frame, config.num_rx, config.num_samples), np.complex64)
        self._n1 = max(1, int(RAW_S * self.fs))
        self._raw = np.zeros((self._n1, config.num_rx, config.num_samples), np.complex64)
        self._raw_state = np.zeros(self._n1, np.int8)
        self._raw_pos = 0
        self._map_step = max(1, self._n1 // MAP_ROWS)
        self._trend: deque = deque(maxlen=TREND_POINTS)

    @property
    def band(self) -> tuple[float, float]:
        return heart_rate.WIDE_BAND_HZ if self.wide_band else heart_rate.RESTING_BAND_HZ

    @property
    def tracking(self) -> bool:
        return self.active or self.view in TRACKED_VIEWS

    # ------------------------------------------------------------------ input
    def _append(self, block: np.ndarray) -> None:
        m = len(block)
        if self.end + m > len(self.buf):                       # keep the newest n samples, continue behind them
            self.buf[:self.n] = self.buf[self.end - self.n:self.end]
            self.end = self.n
        self.buf[self.end:self.end + m] = block
        self.end += m
        self.count = min(self.count + m, self.n)

    def _raw_slot(self, chirp: np.ndarray | None, holes: int = 0) -> None:
        """Step 1's map: `holes` rows for frames that never came, then this frame's first chirp
        (None: the frame arrived damaged and counts as lost)."""
        for _ in range(min(holes, self._n1)):
            self._raw_state[self._raw_pos % self._n1] = LOST
            self._raw_pos += 1
        slot = self._raw_pos % self._n1
        self._raw_state[slot] = LOST if chirp is None else PRESENT
        if chirp is not None:
            self._raw[slot] = chirp
        self._raw_pos += 1

    def reset(self) -> None:
        """Forget the range-FFT history (tracking was switched off, or the data jumped)."""
        self.end = self.count = 0
        self._motion = self.breath_bpm = self.heart_bpm = self.heart_confidence = self._vitals = self._scg = None
        self._scg_next, self._scg_generation = 0, self._scg_generation + 1

    def push(self, frames: list) -> None:
        """Frames (live.stream.Frame) in index order. Without tracking only the newest frame is
        decoded. With it: a short hole or a damaged frame repeats the last good sample, a long
        hole or a jump back starts a new history."""
        cfg, track, mapped = self.config, self.tracking, self.view == "adc"
        use = frames if track or mapped else frames[-1:]
        raw = np.frombuffer(b"".join(f.data for f in use), dtype="<i2")
        adc = decode_complex_2lane(raw, cfg.sample_swap == 1).reshape(len(use), cfg.chirps_per_frame, cfg.num_rx,
                                                                      cfg.num_samples)
        if track:
            # 12 virtual channels [frame, tx * rx, bin] as slowtime.virtual_channels gives them, but the loops
            # of each TX are averaged before the range FFT (it is linear): a quarter of the FFTs, same numbers
            channels = range_fft(split_tx(adc, cfg.chirps_per_loop).mean(axis=1), self.nb).reshape(len(use), -1, self.nb)
        elif self.count:
            self.reset()
        if not mapped and self._raw_pos:
            self._raw_state[:], self._raw_pos = EMPTY, 0
        for k, frame in enumerate(frames):
            gap = frame.index - self.last_index - 1 if self.last_index >= 0 else 0
            self._loss.extend([True] * min(max(gap, 0), self._loss.maxlen))
            self._loss.append(bool(frame.missing))
            if track:
                if gap and not (0 < gap <= self.fs and self.count):
                    self.reset()
                elif gap:
                    self._append(np.repeat(self.buf[self.end - 1:self.end], gap, axis=0))
                self._append(self.buf[self.end - 1:self.end].copy() if frame.missing and self.count else channels[k:k + 1])
            if mapped:
                self._raw_slot(None if frame.missing else adc[k, 0], max(gap, 0))
            self.last_index = frame.index
        self._newest = adc[-1]
        last = raw[-(cfg.bytes_per_frame // 2):]
        self._saturation = float(np.mean(np.abs(last.astype(np.int32)) >= SATURATION_LEVEL))

    # ------------------------------------------------------------------ chest bin
    def lock_bin(self, target: int | None) -> None:
        """Operator: use this range bin; None = automatic again."""
        self._request = ("auto",) if target is None else ("bin", int(np.clip(target, 1, self.nb - 1)))

    def _set_bin(self, new: int, how: str) -> None:
        if new != self.bin:
            old = "none" if self.bin is None else f"{self.bin} ({self.range_m[self.bin] * 100:.0f} cm)"
            self.events.put(("bin_change", self.last_index, f"{old} -> {new} ({self.range_m[new] * 100:.0f} cm) {how}"))
            self.bin, self._streak, self._motion, self._usual = new, 0, None, None

    def _moving_power(self) -> np.ndarray:
        """Power of what moved in the last BIN_WINDOW_S, per range bin of the gate."""
        lo, hi = self.gate
        return slowtime.moving_power(self.buf[self.end - min(self.count, int(BIN_WINDOW_S * self.fs)):self.end, :, lo:hi + 1])

    def _choose_bin(self) -> None:
        request, self._request = self._request, None
        if request:
            self.locked = request[0] == "bin"
            if self.locked:
                self._set_bin(request[1], "manual")
        if self.count < self.fs:
            return
        (lo, hi), power = self.gate, self._moving_power()
        best = lo + int(np.argmax(power))
        inside = self.bin is not None and lo <= self.bin <= hi
        mine = power[self.bin - lo] if inside else 0.0
        if inside and self._usual is None:
            self._usual = mine
        present = inside and mine >= PRESENT_SHARE * self._usual
        if present and not self.intruder:                        # what this subject's bin usually shows (slow average)
            self._usual += 0.2 * (mine - self._usual)
        if not self.locked:
            if self.bin is None:                                 # the subject: the NEAREST strong mover, not just the
                strong = power >= FIRST_PEAK_SHARE * power.max()     # strongest (somebody behind may move more)
                peaks = [k for k in np.flatnonzero(strong) if power[k] >= power[max(k - 1, 0)]
                         and power[k] >= power[min(k + 1, len(power) - 1)]]
                self._set_bin(lo + int(peaks[0]) if peaks else best, "auto")
            elif abs(best - self.bin) > self.guard and present:
                self._streak = 0                                 # a stronger mover elsewhere while the subject is still
            elif best != self.bin and power[best - lo] > BIN_SWITCH_RATIO * mine:    # there: somebody else (_watch)
                self._streak += 1
                if self._streak >= BIN_SWITCH_COUNT:
                    self._set_bin(best, "auto")
            else:
                self._streak = 0
        if self.bin is not None and lo <= self.bin <= hi and power.sum() > 0:
            self.confidence = float(power[max(self.bin - 1 - lo, 0):self.bin + 2 - lo].sum() / power.sum())
        else:
            self.confidence = 0.0

    # ------------------------------------------------------------------ output
    def _watch(self, b: int) -> None:
        """Twice a second while tracking: is something other than the subject moving in range?"""
        wavelength = self.config.wavelength_m
        power = slowtime.moving_power(self._window(OTHER_WINDOW_S))
        power[:WATCH_FIRST_BIN] = 0.0
        subject = float(power[max(b - 1, WATCH_FIRST_BIN):b + 2].max())
        rest = power.copy()
        rest[max(b - self.guard, 0):b + self.guard + 1] = 0.0
        o = int(np.argmax(rest))
        db = float(10 * np.log10(rest[o] / subject)) if subject > 0 and rest[o] > 0 else -99.0
        strong = db > (OTHER_OFF_DB if self.intruder else OTHER_ON_DB) \
            and rest[o] > float(np.median(power[WATCH_FIRST_BIN:])) * 10 ** (OTHER_FLOOR_DB / 10)
        copy = 0.0
        if strong:                                               # the same motion as the subject's = its reflection
            win = self._window(OTHER_COPY_S)
            mine, theirs = (slowtime.site_signal(win[:, :, k], wavelength)[3] for k in (b, o))
            if mine.std() > 0 and theirs.std() > 0:
                copy = abs(float(np.corrcoef(mine, theirs)[0, 1]))
        seen = strong and copy < OTHER_COPY
        self.other = (float(self.range_m[o]), db, copy)
        self._other_run = self._other_run + 1 if seen != self.intruder else 0
        if self._other_run >= (OTHER_OFF_COUNT if self.intruder else OTHER_ON_COUNT):
            self.intruder, self._other_run = seen, 0
            where = f"subject at {self.range_m[b] * 100:.0f} cm"
            self.events.put(("intruder_start", self.last_index, f"at {self.range_m[o] * 100:.0f} cm, {db:+.0f} dB of the "
                             f"{where}, in step with it {copy:.2f}") if seen else ("intruder_end", self.last_index, where))

    def _where(self, b: int) -> None:
        """Twice a second while tracking: how far the chest is, to a fraction of a range bin, and in
        which direction the 12 antennas see it. Both are read where the subject is NOW (the tracked bin
        `b` changes only slowly, a person who slides the chair must be seen at once): of the moving peaks
        of the last PLACE_S inside the gate, the strongest among the subject's own bins (b +- guard); when
        the subject has left those, the nearest strong one, as the first choice in _choose_bin. A peak is
        a bin above both neighbours, so the skirt of something outside the gate is not taken for the
        chest. Nothing that moves clearly above the quiet far bins: no chest, no numbers. On request the
        present direction becomes the zero: `zero` then holds the phase every antenna needs for that (as
        calibration.estimate gives it)."""
        cfg = self.config
        power = slowtime.moving_power(self._window(PLACE_S))
        tops = [k for k in range(max(self.gate[0], 1), min(self.gate[1], self.nb - 2) + 1)
                if power[k] >= power[k - 1] and power[k] >= power[k + 1]]
        own = [k for k in tops if abs(k - b) <= self.guard]
        strong = [k for k in tops if power[k] >= FIRST_PEAK_SHARE * max(power[j] for j in tops)]
        peak = max(own, key=lambda k: power[k]) if own else strong[0] if strong else None
        far = power[min(cfg.range_bin(PLACE_FAR_M), max(self.nb - 8, 0)):]
        if peak is None or not power[peak] > float(np.percentile(far, 10)) * 10 ** (PLACE_FLOOR_DB / 10):
            self._place, self.zero_wanted = (float("nan"), float("nan"), float("nan"), 0.0), False
            return
        fine = interpolate_peak(np.log(power + 1e-30), peak) * cfg.range_resolution_m - calibration.active().range_bias_m
        weights = slowtime.principal_vector(self._window(DIRECTION_S)[:, :, peak])
        azimuth, elevation, coherence = angle.array_direction(weights, cfg.tx_order, cfg.rx_channels)
        self._place = (float(fine), azimuth, elevation, coherence)
        if self.zero_wanted:
            self.zero_wanted = False
            elements = [(tx, rx) for tx in cfg.tx_order for rx in cfg.rx_channels]
            e = weights * np.array([angle.RX_SIGN[rx] for _, rx in elements])
            self.zero = {f"{tx}-{rx}": round(float(-np.degrees(np.angle(e[i] * np.conj(e[0])))), 1)
                         for i, (tx, rx) in enumerate(elements)}
            self.events.put(("angle_zero", self.last_index, f"the direction read azimuth {azimuth:+.1f}, elevation "
                             f"{elevation:+.1f} deg at {fine * 100:.1f} cm and is the zero from now on"))

    def _window(self, seconds: float) -> np.ndarray:
        return self.buf[self.end - min(self.count, int(seconds * self.fs)):self.end]

    def loss(self) -> float:
        return sum(self._loss) / len(self._loss) if self._loss else 0.0

    def slow(self) -> None:
        """Every couple of seconds while tracking: the chest bin and how sure; with `want_rates`
        or step 6 open also breathing rate, heart rate and the arrays of step 6."""
        if not self.tracking:
            return
        self._choose_bin()
        self._slows += 1
        wanted = self.want_rates or self.view == "vitals"
        if not wanted or self.bin is None or self.count < RATES_MIN_S * self.fs or self.loss() > LOSS_LIMIT:
            self.breath_bpm = self.heart_bpm = self.heart_confidence = self._vitals = self._scg = None
            return
        if self.view != "vitals" and self._slows % RATES_EVERY and self.heart_bpm is not None and self.hr_chain != "SCG":
            return                                               # numbers only: every other time is enough
        win, fs, wavelength = self._window(RATES_WINDOW_S), self.fs, self.config.wavelength_m
        displacement = slowtime.site_signal(win[:, :, self.bin], wavelength)[3]
        both = vitals.breathing_and_heart(displacement, fs, heart_band=self.band)
        if self.hr_chain == "SCG":
            heart = self._scg_window()
        elif self.hr_chain in ("SP1", "SP2", "SP4", "SP5"):
            lo, hi = heart_rate.body_bins(self.bin, self.nb, heart_rate.sp1_spread(self.config.range_resolution_m))
            body, extra = win[:, :, lo:hi], None
            if self.hr_chain != "SP1":                           # + the steered beams as extra signals
                if self._beams is None:
                    self._beams = angle.beam_weights(self.config.tx_order, self.config.rx_channels,
                                                     heart_rate.SP2_DIRECTIONS if self.hr_chain == "SP2"
                                                     else heart_rate.SP4_DIRECTIONS)
                extra = np.einsum("fcb,cd->fdb", body, self._beams)
            heart = heart_rate.estimate(body, fs, wavelength, report_s=10.0, band=self.band, stft_s=heart_rate.SP1_STFT_S,
                                        extra=extra, remove_lines=self.remove_lines, accel=self.hr_chain == "SP5")
        else:
            lo, hi = heart_rate.body_bins(self.bin, self.nb)
            heart = heart_rate.estimate(win[:, :, lo:hi], fs, wavelength, report_s=10.0, band=self.band,
                                        remove_lines=self.remove_lines)
        self.breath_bpm = both.breath.bpm
        shown = heart is not None and np.isfinite(heart.bpm) and (self.hr_chain != "SCG" or heart.ok)
        self.heart_bpm = heart.bpm if shown else None
        self.heart_confidence = heart.confidence if heart is not None else None   # low: the beat may not be seen
        if self.hr_chain != "E0" and self.heart_confidence is not None:
            self._weak.append(not heart.ok if self.hr_chain == "SCG" else
                              self.heart_confidence < (WEAK_CONFIDENCE_SP5 if self.hr_chain == "SP5" else WEAK_CONFIDENCE))
            self.heart_weak = len(self._weak) >= self._weak.maxlen // 2 and sum(self._weak) > WEAK_SHARE * len(self._weak)
        keep, thin = both.breath.freqs <= SPECTRUM_MAX_HZ, max(1, len(displacement) // DISPLAY_POINTS)
        self._vitals = {"t_s": (np.arange(len(displacement)) - len(displacement) + 1)[::thin] / fs,
                        "breath_mm": both.breath_mm[::thin], "heart_mm": both.heart_mm[::thin],
                        "freqs": both.breath.freqs[keep], "breath_spectrum": both.breath.spectrum[keep],
                        "heart_spectrum": both.heart.spectrum[keep], "band": self.band,
                        "single_peak_bpm": both.heart.bpm}

    def _scg_window(self) -> scg.Beats | None:
        """SCG chain: the newest finished window (None before the first); a new one is started on the last
        scg.WINDOW_S every SCG_EVERY_S, unless the one before is still being worked on."""
        n = int(scg.WINDOW_S * self.fs)
        if self.count >= n and self.last_index >= self._scg_next and not (self.scg_job and self.scg_job.is_alive()):
            lo, hi = max(1, self.bin - scg.SPREAD), self.bin + scg.SPREAD + 1
            channels = self.buf[self.end - n:self.end, :, lo:hi].copy()
            self._scg_next = self.last_index + int(SCG_EVERY_S * self.fs)
            self.scg_job = threading.Thread(target=self._scg_run, args=(channels, self._scg_generation, self.last_index),
                                            daemon=True)
            self.scg_job.start()
        return self._scg

    def _scg_run(self, channels: np.ndarray, generation: int, end: int) -> None:
        cfg = self.config
        try:
            beams = angle.beam_weights(cfg.tx_order, cfg.rx_channels, heart_rate.SP4_DIRECTIONS)
            beats = scg.heart_beats(channels, self.fs, cfg.wavelength_m, beams)
        except Exception:                                        # never let the heart rate stop the recording:
            beats = scg.Beats(np.nan, 0.0, np.zeros(0, int), np.zeros(0, bool))     # no rate for this window
        if generation == self._scg_generation:                   # not from before a reset()
            self._scg, self.scg_end = beats, end

    def _view_data(self, rx: int) -> dict | None:
        """The arrays of the open step's picture; None while its history is still filling."""
        view, fs, wavelength, b = self.view, self.fs, self.config.wavelength_m, self.bin
        if view == "adc":
            rows = ((self._raw_pos - self._n1 + np.arange(self._n1)) % self._n1)[::self._map_step]      # oldest .. newest
            block, trend = self._raw[rows, rx, :], np.array(self._trend)
            return {"adc": self._newest[0, rx], "map": block.imag if self.part == "Q" else block.real,
                    "state": self._raw_state[rows], "part": self.part,
                    "trend_s": (trend[:, 0] - self.last_index) / fs, "trend_peak": trend[:, 1]}
        if view == "bp":
            return {}
        if b is None or self.count < fs:
            return None
        if view == "fft":
            profile = to_db(np.abs(self.buf[self.end - 1]).mean(axis=0))
            return {"range_m": self.range_m, "profile_db": profile, "peak_bin": 1 + int(np.argmax(profile[1:]))}
        if view == "target":
            rows = min(TARGET_ROWS, self.count)
            step = min(self.count, int(TARGET_S * fs)) // rows
            block = np.abs(self.buf[self.end - rows * step:self.end]).reshape(rows, step, -1, self.nb).mean(axis=(1, 2))
            lo, hi = self.gate
            moving = slowtime.moving_power(self._window(OTHER_WINDOW_S))[WATCH_FIRST_BIN:]
            return {"range_m": self.range_m, "waterfall_db": to_db(block), "seconds": rows * step / fs,
                    "moving_m": self.range_m[WATCH_FIRST_BIN:], "moving_db": power_db(moving / moving.max()),
                    "gate_m": (float(self.range_m[lo]), float(self.range_m[hi])),
                    "own_m": (float(self.range_m[max(b - self.guard, 0)]), float(self.range_m[min(b + self.guard, self.nb - 1)]))}
        if view == "phase":
            z, centre, radius, _, _ = slowtime.site_signal(self._window(PHASE_S)[:, :, b], wavelength)
            phase = np.unwrap(np.angle(z - centre))
            thin = max(1, len(z) // DISPLAY_POINTS)
            return {"iq": z[::max(1, len(z) // IQ_POINTS)], "centre": complex(centre), "radius": float(radius),
                    "mm_per_rad": wavelength * 1e3 / (4 * np.pi),
                    "t_s": (np.arange(len(z)) - len(z) + 1)[::thin] / fs, "phase_rad": (phase - phase.mean())[::thin]}
        if view == "displacement":
            displacement = slowtime.site_signal(self._window(RATES_WINDOW_S)[:, :, b], wavelength)[3]
            thin = max(1, len(displacement) // DISPLAY_POINTS)
            return {"t_s": (np.arange(len(displacement)) - len(displacement) + 1)[::thin] / fs,
                    "disp_mm": displacement[::thin]}
        return self._vitals

    def snapshot(self) -> Snapshot | None:
        """What the screen shows now, or None before the first frame."""
        if self.last_index < 0:
            return None
        cfg, fs, wavelength = self.config, self.fs, self.config.wavelength_m
        rx = min(max(self.rx, 0), cfg.num_rx - 1)
        newest = self._newest[:, rx, :]                                  # [chirp, sample] of the chosen RX
        i_peak, q_peak = float(np.abs(newest.real).max()), float(np.abs(newest.imag).max())
        peak_fs = max(i_peak, q_peak) / FULL_SCALE
        self._snapshots += 1
        self._trend.append((self.last_index, 100.0 * peak_fs))
        tracked = self.tracking and self.count >= fs
        if tracked and self.bin is None:
            self._choose_bin()
        b = self.bin if tracked else None
        heavy = self._snapshots % DERIVED_EVERY == 1
        if b is None:
            self._disp_pp, self._motion = 0.0, None
            if self.intruder:
                self.events.put(("intruder_end", self.last_index, "tracking stopped"))
            self.intruder, self.other, self._other_run = False, (float("nan"), -99.0, 0.0), 0
            self._place = (float("nan"), float("nan"), float("nan"), 0.0)
        elif heavy or self._motion is None:
            self._disp_pp = float(np.ptp(slowtime.site_signal(self._window(MOTION_WINDOW_S)[:, :, b], wavelength)[3]))
            lo, hi = tracking.surface_bins(b, self.nb)
            with np.errstate(invalid="ignore", divide="ignore"):         # a second of held samples has no circle
                speed = tracking.surface_speed_mm_s(self._window(1.0)[:, :, lo:hi], b, fs, wavelength, bins=(lo, hi))
            if np.isfinite(speed):
                self._motion = speed if self._motion is None else \
                    MOTION_SMOOTHING * speed + (1 - MOTION_SMOOTHING) * self._motion
            if self.count >= OTHER_COPY_S * fs:
                self._watch(b)
            self._where(b)
        motion = self._motion or 0.0
        view = self.view
        if view and (heavy or view in ("adc", "fft") or self._shown[0] != view):
            self._shown = (view, self._view_data(rx))                    # the lighter pictures on every snapshot
        elif not view:
            self._shown = (None, None)
        data = self._shown[1]
        return Snapshot(
            frame=self.last_index, rx=rx, i_peak=i_peak, q_peak=q_peak,
            rms=float(np.sqrt((newest.real ** 2 + newest.imag ** 2).mean() / 2)), dc=complex(newest.mean()),
            peak_fs=peak_fs, saturation=self._saturation, loss=self.loss(),
            tracking=self.tracking, history_s=self.count / fs,
            bin=-1 if b is None else b, range_m=float("nan") if b is None else float(self.range_m[b]),
            locked=self.locked, confidence=self.confidence if b is not None else 0.0,
            intruder=self.intruder, other_m=self.other[0], other_db=self.other[1], other_copy=self.other[2],
            fine_m=self._place[0], azimuth_deg=self._place[1], elevation_deg=self._place[2], coherence=self._place[3],
            disp_pp_mm=self._disp_pp,
            motion_mm_s=float(motion), motion=tracking.motion_level(motion),
            breath_bpm=self.breath_bpm, heart_bpm=self.heart_bpm, view=view if data is not None else None, data=data,
            heart_weak=self.heart_weak)
