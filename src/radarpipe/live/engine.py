"""Real-time processing: frames -> people (tracked) -> presence -> vital signs -> blood pressure.

Runs in a background thread; the viewer only reads the latest `Snapshot`. Detection, presence and
tracking live in radarpipe.live.tracking (EMA background, range CFAR, clustering, Kalman tracker,
breathing-based static presence, near-radar / radar-moved events); everything else reuses the
offline building blocks (virtual channels, eigen-combining, circle-fit displacement, vital-rate
estimation, chest/wrist site type, BP pipelines from the registry).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import queue
import threading
import time

import numpy as np

from radarpipe.dsp import slowtime as sig
from radarpipe.bp import site_type
from radarpipe.bp.readings import Reading, Readings
from radarpipe.config import RadarConfig
from radarpipe.dsp import angle, heart_rate, spectral, vitals
from radarpipe.io.recording import decode_complex_2lane
from radarpipe.live import tracking as trk
from radarpipe.live.stream import FrameSource

EMPTY = "empty"
MOTION_HISTORY = 600             # movement values kept for the plot (1 min at 10 updates / s)
BP_HISTORY = 600                 # estimates kept for the trend plot (20 min at one every 2 s)


@dataclass
class LiveParams:
    history_s: float = 40.0
    update_s: float = 0.1
    tracking: trk.TrackingParams = field(default_factory=trk.TrackingParams)
    vitals_s: float = 20.0
    vitals_min_s: float = 8.0
    vitals_every_s: float = 1.0
    no_data_s: float = 2.0             # no frames for this long = source lost (unplugged, powered off)
    max_data_loss: float = 0.02        # above this share of lost bytes no rate and no BP is shown
    loss_window_s: float = 3.0         # the share is measured over this much data time


@dataclass
class Person:
    id: int
    state: str                       # moving | static
    centre: np.ndarray               # x, y, z (m): x right, y along the beam, z up
    velocity: np.ndarray             # vx, vy (m/s)
    size: np.ndarray                 # box width, depth, height (m)
    range_m: float                   # to the tracked centre of the body
    nearest_m: float                 # to its nearest surface (what "how close am I" means)
    motion_mm_s: float               # how much the person moves: body-surface speed (mm/s)
    motion_level: str                # still | slight | moderate | strong
    azimuth_deg: float               # angle.from_xyz of the tracked position (same convention as points)
    elevation_deg: float
    side: str
    bin: int
    last_seen: float

    @classmethod
    def from_track(cls, t: trk.Track) -> "Person":
        c = t.position
        rng, az, el = angle.from_xyz(c)
        return cls(t.id, t.state, c, t.x[2:].copy(), t.size.copy(), rng, min(t.nearest_m, rng),
                   t.motion_mm_s, trk.motion_level(t.motion_mm_s), az, el, angle.side(c[0], rng), t.bin, t.last_hit)


@dataclass
class Snapshot:
    time_s: float = 0.0
    frames: int = 0
    fps: float = 0.0
    missing_bytes: int = 0
    points: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    point_power_db: np.ndarray = field(default_factory=lambda: np.zeros(0))
    range_m: np.ndarray = field(default_factory=lambda: np.zeros(0))
    moving_db: np.ndarray = field(default_factory=lambda: np.zeros(0))
    threshold_db: float = 0.0
    people: list = field(default_factory=list)                # every confirmed person (Person)
    person: Person | None = None                              # the one vitals / BP follow
    presence: str = EMPTY                                     # empty | moving | static
    near_radar: bool = False                                  # something touches / covers the radar
    near_db: float = 0.0
    scene_reset_s: float | None = None                        # time of the last "radar moved" reset
    breath_bpm: float | None = None
    breath_conf: float | None = None
    heart_bpm: float | None = None
    heart_conf: float | None = None
    bp: dict | None = None
    bp_status: str = "no BP model loaded (--bp-model)"
    bp_history: list = field(default_factory=list)          # (time s, SBP, DBP) of every estimate
    bp_reading: Reading | None = None                       # last completed reading (bp.readings)
    bp_average: Reading | None = None                       # mean of the last readings within 10 min
    bp_progress_s: float = 0.0                              # seconds of the measurement now running
    site: site_type.SiteDecision | None = None              # is the radar looking at a chest or a wrist?
    motion_history: list = field(default_factory=list)      # (time s, mm/s) of the main person, last minute
    no_data_s: float | None = None                          # seconds without frames (device lost), else None
    data_loss: float = 0.0                                  # share of the radar's bytes lost in the last seconds


CARRIED = ("breath_bpm", "breath_conf", "heart_bpm", "heart_conf", "bp", "bp_status", "bp_history", "site",
           "bp_reading", "bp_average", "bp_progress_s")


class LiveEngine:
    def __init__(self, source: FrameSource, params: LiveParams | None = None, bp_algorithm: str | None = None,
                 bp_model: dict | None = None, cuff: tuple[float, float] | None = None, log=print,
                 profile=None, bp_prior: dict | None = None, audit=None):
        params = params or LiveParams()               # never share one mutable default between engines
        self.source, self.p, self.log = source, params, log
        cfg: RadarConfig = source.config
        self.cfg, self.fs = cfg, cfg.frame_rate_hz
        self.bins = cfg.num_range_bins
        self.range_axis = cfg.range_axis_m
        self.capacity = int(params.history_s * self.fs)
        self.history = np.zeros((self.capacity, cfg.chirps_per_loop * cfg.num_rx, self.bins), dtype=np.complex64)
        self.count = 0                                  # frames written in total
        tp = params.tracking
        self.background = trk.Background(self.fs, tp.background_s, tp.slow_background_s)
        self.tracker = trk.Tracker(tp)
        self.bp_algorithm, self.bp_model, self.cuff = bp_algorithm, bp_model, cuff
        self._bp_offset: np.ndarray | None = None
        self.profile, self.bp_prior = profile, bp_prior    # level from demographics when there is no cuff
        self._bp_raw: list = []                            # model outputs, for their own baseline
        self._motion: list = []                            # (data time, mm/s) of the main person
        self.audit = audit                                 # radarpipe.audit.AuditLog or None
        self._bp_reason: str | None = None                 # why BP is withheld (logged on change)
        self._loss = 0.0                                   # share of radar bytes lost recently
        self._bp_history: list = []
        self._readings = Readings()                        # estimates -> readings -> their average
        self._site: site_type.SiteDecision | None = None
        if bp_algorithm:
            from radarpipe.pipeline.bp import ALGORITHMS
            alg = ALGORITHMS[bp_algorithm]
            self.bp_window_s, self.bp_every_s = alg.live_window_s, alg.live_every_s
        else:
            self.bp_window_s = self.bp_every_s = float("inf")
        self._snapshot = Snapshot(range_m=self.range_axis)
        self._lock = threading.Lock()
        self._history_lock = threading.Lock()              # ring buffer: written by the fast lane, read by both
        self._slow_lock = threading.Lock()
        self._slow = {k: getattr(self._snapshot, k) for k in CARRIED}     # results of the slow lane
        self._slow_job = None                              # (person, time, invalid) for the slow lane
        self._slow_thread = threading.Thread(target=self._slow_run, daemon=True)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._missing = 0
        self._good_bytes = 0                           # bytes that arrived, in total
        self._last_index: int | None = None            # frame number (from the DCA1000 byte counter) of the last frame
        self._first_index = 0
        self._loss_log: list[tuple[float, int, int]] = []     # (data time, frame number, good bytes)
        self._t_start = None
        self._vitals_at = self._bp_at = 0.0
        self._scene_reset: float | None = None
        self._started = self._last_frame = 0.0         # perf_counter of start() / of the last frame
        self._learn_from: float | None = 0.0         # data time the scene learning started, None = done
        self._fps_frames: list[tuple[float, int]] = []

    # ------------------------------------------------------------------ thread control
    def start(self) -> None:
        self._started = time.perf_counter()
        self._slow_thread.start()
        self._thread.start()

    def stop(self) -> None:
        """Wait for the worker (a BP forward pass can take seconds): the caller closes the source
        right after, which must not happen under a running update."""
        self._stop.set()
        for thread in (self._thread, self._slow_thread):
            if thread.is_alive():
                thread.join(timeout=15)
                if thread.is_alive():
                    self.log("live engine did not stop within 15 s")

    def snapshot(self) -> Snapshot:
        with self._lock:
            return self._snapshot

    # ------------------------------------------------------------------ ingestion
    def _ingest(self, frames: list) -> None:
        cfg = self.cfg
        raw = np.frombuffer(b"".join(f.data for f in frames), dtype="<i2")
        adc = decode_complex_2lane(raw, cfg.sample_swap == 1).reshape(
            len(frames), cfg.chirps_per_frame, cfg.num_rx, cfg.num_samples)
        ch = sig.virtual_channels(spectral.range_fft(adc, self.bins), cfg.chirps_per_loop)
        idx = np.arange(self.count, self.count + len(ch)) % self.capacity
        with self._history_lock:
            self.history[idx] = ch
            self.count += len(ch)
        self.background.update(ch)
        self._missing += sum(f.missing for f in frames)
        if self._last_index is None:
            self._first_index = frames[0].index
        self._last_index = frames[-1].index
        self._good_bytes += len(frames) * cfg.bytes_per_frame - sum(f.missing for f in frames)

    def data_loss(self) -> float:
        """Share of the bytes the radar sent during the last `loss_window_s` that never arrived:
        zero-filled parts of frames and whole frames skipped (frame numbers come from the
        DCA1000 byte counter, so a skipped frame leaves a hole in them)."""
        if self._last_index is None:
            return 0.0
        sent = self._last_index + 1 - self._first_index
        t = sent / self.fs
        self._loss_log = [e for e in self._loss_log if t - e[0] <= self.p.loss_window_s] + [(t, sent, self._good_bytes)]
        _, sent0, good0 = self._loss_log[0]
        if sent == sent0:
            return 0.0
        return float(np.clip(1.0 - (self._good_bytes - good0) / ((sent - sent0) * self.cfg.bytes_per_frame), 0.0, 1.0))

    def recent(self, n: int, bins: slice | int = slice(None)) -> np.ndarray:
        """Last n frames in time order, [n, virt, bin] or only the range bins `bins`. A consumer
        that needs one bin of 20 s asks for that bin: the full window would be a 100 MB copy (256 bins)."""
        with self._history_lock:
            n = min(n, self.count, self.capacity)
            start = (self.count - n) % self.capacity
            if start + n <= self.capacity:                       # contiguous: one plain copy
                return self.history[start:start + n, :, bins].copy()
            return np.concatenate([self.history[start:, :, bins], self.history[:start + n - self.capacity, :, bins]])

    def _run(self) -> None:
        next_update = time.perf_counter()
        while not self._stop.is_set():
            frames = []
            try:
                frames.append(self.source.queue.get(timeout=0.05))
                while len(frames) < 400:
                    frames.append(self.source.queue.get_nowait())
            except queue.Empty:
                pass
            if frames:
                self._ingest(frames)
                self._last_frame = time.perf_counter()
                if self._t_start is None:
                    self._t_start = time.perf_counter()
            now = time.perf_counter()
            silent = now - max(self._started, self._last_frame)
            if now >= next_update and silent > self.p.no_data_s:
                next_update = now + self.p.update_s
                self._no_data(silent)
            elif now >= next_update and self.count > self.fs * self.p.tracking.motion_window_s:
                next_update = now + self.p.update_s
                try:
                    self._update(now)
                except Exception as exc:                  # keep the live view alive
                    self.log(f"update failed: {exc!r}")

    def _no_data(self, silent: float) -> None:
        """No frames for a while (cable pulled, DCA1000 / radar off, stream stopped): show nobody
        instead of freezing the last picture, and say so."""
        if self.snapshot().no_data_s is None:
            self._audit("no_data", silent_s=round(silent, 1))
        self._site = None
        with self._lock:
            self._snapshot = replace(self._snapshot, no_data_s=silent, fps=0.0, people=[], person=None,
                                     presence=EMPTY, near_radar=False, points=np.zeros((0, 3)),
                                     point_power_db=np.zeros(0), breath_bpm=None, heart_bpm=None, bp=None,
                                     site=None, bp_status="no data from the radar")

    # ------------------------------------------------------------------ processing
    def _breath_score(self, b: int) -> float:
        """Static-presence check around a track's range bin (+-1 bin: a still body drifts a little)."""
        window = self.recent(int(self.p.tracking.micro_window_s * self.fs))
        power = (window.real ** 2 + window.imag ** 2).mean(axis=(0, 1))
        return max(trk.breathing_score(window, k, self.fs, self.cfg.wavelength_m, power=power)
                   for k in range(max(1, b - 1), min(self.bins - 1, b + 2)))

    def track(self, now: float) -> dict:
        """Detection -> scene events -> clustering -> tracker. Returns snapshot fields.
        `now` is data time (frames / fs), so replays at any speed track the same way."""
        tp = self.p.tracking
        window = self.recent(max(2, int(tp.motion_window_s * self.fs)))
        dets, db, floor = trk.detect(window, self.background.fast, self.range_axis, self.cfg, tp)
        near_db = trk.near_radar(window, self.background.slow, self.range_axis, tp)
        if self._learn_from is not None:
            # learning the scene: an EMA started from one frame would keep whoever stood there as
            # a ghost, so the background is set to the mean of the learning period instead
            learnt = now - self._learn_from
            if learnt >= tp.learn_s:
                self.background.reset(self.recent(int(learnt * self.fs)))
                self._learn_from = None
            dets = []
        elif trk.scene_changed(db, self.background.slow, self.range_axis, tp):
            # the radar itself moved (bumped, turned): everything "moves" -> learn the scene again
            self.tracker.reset()
            self._scene_reset = self._learn_from = now
            dets = []
        self.tracker.step(trk.cluster(dets, tp.cluster_eps_m, tp.box_min_m, tp.edge_db), now, self._breath_score)
        self._measure_motion(self.tracker.people())
        people = [Person.from_track(t) for t in self.tracker.people()]
        presence = people[0].state if people else EMPTY
        self._motion = (self._motion + [(now, people[0].motion_mm_s if people else float("nan"))])[-MOTION_HISTORY:]
        pts = np.array([d.xyz for d in dets]).reshape(-1, 3)
        return {"points": pts, "point_power_db": np.array([d.power_db for d in dets]), "moving_db": db,
                "threshold_db": floor, "people": people, "person": people[0] if people else None,
                "presence": presence, "near_radar": near_db > tp.near_db, "near_db": near_db,
                "scene_reset_s": self._scene_reset, "motion_history": list(self._motion)}

    def _measure_motion(self, tracks: list) -> None:
        """Update every confirmed track's movement value (body-surface speed, or the track speed
        when the whole body travels), smoothed over a few updates."""
        tp = self.p.tracking
        n = max(8, int(tp.motion_level_s * self.fs))
        for t in tracks:
            bins = trk.surface_bins(t.bin, self.bins)
            surface = trk.surface_speed_mm_s(self.recent(n, slice(*bins)), t.bin, self.fs, self.cfg.wavelength_m,
                                             bins=bins)
            value = trk.motion_speed(surface, t.speed, tp.still_speed_mps)
            t.motion_mm_s += tp.motion_smooth * (value - t.motion_mm_s) if t.motion_mm_s else value

    def _slow_step(self, person: Person, now: float, invalid: str | None) -> None:
        """Slow lane: vital signs every `vitals_every_s`, BP every `bp_every_s`, for the person
        and validity the fast lane saw. Results go to `_slow`, merged into the next snapshot."""
        out = {}
        if person.motion_level not in (trk.MODERATE, trk.STRONG) and now - self._vitals_at >= self.p.vitals_every_s:
            self._vitals_at = now          # rates from a moving body are artefacts: the last ones stay
            out.update(self._vitals(person))
            invalid = invalid or self._bp_invalid(person)            # the body site may just have been decided
        if not invalid and self.bp_model and now - self._bp_at >= self.bp_every_s \
                and self.count >= self.bp_window_s * self.fs:
            self._bp_at = now
            try:
                out.update(self._bp(person))
                if out.get("bp"):
                    self._audit("bp_estimate", sbp=round(out["bp"]["sbp"], 1), dbp=round(out["bp"]["dbp"], 1),
                                heart_bpm=out.get("heart_bpm", self._slow.get("heart_bpm")),
                                range_m=round(person.range_m, 3), motion_mm_s=round(person.motion_mm_s, 1),
                                label=out["bp"]["label"])
            except Exception as exc:
                out["bp_status"] = f"BP pipeline failed: {exc}"
                self._audit("bp_error", error=repr(exc))
        if out:
            with self._slow_lock:
                if self._bp_reason is not None:                      # became invalid meanwhile: no value
                    out.pop("bp", None), out.pop("bp_status", None)
                self._slow.update(out)

    def _slow_run(self) -> None:
        while not self._stop.is_set():
            job, self._slow_job = self._slow_job, None
            if job is None:
                self._stop.wait(0.05)
                continue
            try:
                self._slow_step(*job)
            except Exception as exc:                                 # keep the worker alive, say why
                self.log(f"vital-sign / BP update failed: {exc!r}")

    def _vitals(self, person: Person) -> dict:
        n = int(min(self.p.vitals_s * self.fs, self.count, self.capacity))
        if n < self.p.vitals_min_s * self.fs:
            return {}
        disp = sig.site_signal(self.recent(n, person.bin), self.cfg.wavelength_m)[3]
        v = vitals.breathing_and_heart(disp, self.fs)
        # heart rate: every channel of the body's bins, tracked over the whole history and
        # reported for the last `vitals_s` (dsp.heart_rate; chosen on scripts/bench_vitals_public.py)
        lo, hi = heart_rate.body_bins(person.bin, self.bins)
        heart = heart_rate.estimate(self.recent(self.capacity, slice(lo, hi)), self.fs, self.cfg.wavelength_m,
                                    report_s=self.p.vitals_s, band=heart_rate.RESTING_BAND_HZ)
        self._site = site_type.detect(disp, self.fs, person.range_m)
        return {"breath_bpm": v.breath.bpm, "breath_conf": v.breath.confidence, "heart_bpm": heart.bpm,
                "heart_conf": heart.confidence, "site": self._site}

    def _bp(self, person: Person) -> dict:
        """Run the algorithm's signal stages on the last `bp_window_s`. The tracker already knows
        where the person is, so the pipeline's own search ("locate") is skipped and the site is
        looked for only within +-1.5 bins of the tracked one (it was 11 bins: 4x the work)."""
        from radarpipe.pipeline import bp as bp_pipelines
        from radarpipe.pipeline.stage import run_pipeline
        n = int(min(self.bp_window_s * self.fs, self.count, self.capacity))
        alg = bp_pipelines.ALGORITHMS[self.bp_algorithm]
        res, r = self.cfg.range_resolution_m, float(self.range_axis[person.bin])
        params = {**bp_pipelines.default_params(self.bp_algorithm), "bp_model": self.bp_model,
                  "target_follow_person": False}
        if "target" in params["sites"]:
            params["sites"] = {**params["sites"], "target": (max(res, r - 1.5 * res), r + 1.5 * res)}
        ctx = {"config": self.cfg, "algorithm": self.bp_algorithm, "channels": self.recent(n), "fs": self.fs,
               "range_m": self.range_axis, "time_s": np.arange(n) / self.fs, "params": params,
               "person": {"range_m": r, "azimuth_deg": person.azimuth_deg, "elevation_deg": person.elevation_deg,
                          "side": person.side, "bin": person.bin}}
        stages = [stage for stage in alg.stages[1:] if stage.name != "locate"]
        ctx = run_pipeline(stages, ctx, None, log=lambda _: None)
        bp = ctx["bp"]
        if not bp:
            return {"bp_status": f"{self.bp_algorithm}: no usable window in the last {n / self.fs:.0f} s"}
        raw = np.array([bp["sbp"], bp["dbp"]])
        label = bp["label"]
        raw, label = self._bp_level(raw, label)
        now = self.count / self.fs
        self._bp_history = (self._bp_history + [(now, float(raw[0]), float(raw[1]))])[-BP_HISTORY:]
        reading = self._readings.add(now, float(raw[0]), float(raw[1]))
        if reading is not None:
            self._audit("bp_reading", sbp=round(reading.sbp, 1), dbp=round(reading.dbp, 1), estimates=reading.estimates)
        return {"bp": {"sbp": float(raw[0]), "dbp": float(raw[1]), "label": label},
                "bp_history": list(self._bp_history), "bp_reading": self._readings.completed[-1] if self._readings.completed else None,
                "bp_average": self._readings.average(now),
                "bp_progress_s": self._readings.progress_s(now),
                "bp_status": f"{self.bp_algorithm}, last {n / self.fs:.0f} s: {label}"}

    def _bp_level(self, raw: np.ndarray, label: str) -> tuple[np.ndarray, str]:
        """Where the absolute LEVEL comes from. A population model returns about the same level for
        everybody (its training mean), so the level is taken, in this order, from: a cuff reading
        (first estimate matched to it), else the demographic prior for this person and heart rate
        (model output only adds the changes around its own running median); without a profile the
        prior is the population average shifted by the heart rate; with no prior, the model."""
        if self.cuff is not None:
            if self._bp_offset is None:
                self._bp_offset = np.array(self.cuff) - raw
            return raw + self._bp_offset, (f"1-point calibrated with cuff {self.cuff[0]:.0f}/{self.cuff[1]:.0f} "
                                           f"(offset {self._bp_offset[0]:+.0f}/{self._bp_offset[1]:+.0f})")
        if self.bp_prior is not None:
            from radarpipe.bp import prior
            self._bp_raw = (self._bp_raw + [raw])[-60:]
            level = np.array(prior.predict(self.bp_prior, self.profile, self.snapshot().heart_bpm))
            self._bp_offset = level - np.median(self._bp_raw, axis=0)
            return raw + self._bp_offset, (f"NOT a cuff value: {prior.describe(self.bp_prior, self.profile)}; "
                                           "changes from the radar model")
        return raw, label

    def _audit(self, event: str, **fields) -> None:
        if self.audit is not None:
            self.audit.write(event, data_time_s=round(self.count / self.fs, 2), **fields)

    def _bp_invalid(self, person: Person | None) -> str | None:
        """Why no blood-pressure value may be shown right now (None = conditions are met).
        Risk controls: a value from a moving body or from the wrong body site is not a
        measurement, so it is withheld instead of displayed (hazards H-02, H-03)."""
        if self._loss > self.p.max_data_loss:
            return (f"measurement withheld: {self._loss:.0%} of the radar data is lost on the way to the PC "
                    "(network or PC overloaded); the rates and the pulse shape would be wrong")
        mismatch = self._site_mismatch()
        if mismatch:
            return mismatch
        if person is not None and person.motion_level in (trk.MODERATE, trk.STRONG):
            return (f"measurement withheld: the body is moving ({person.motion_level}, "
                    f"{person.motion_mm_s:.0f} mm/s); sit still")
        return None

    def _site_mismatch(self) -> str | None:
        """Do not run a chest model on a wrist (or the reverse): its output would be meaningless."""
        from radarpipe.pipeline.bp.registry import site_mismatch
        reason = site_mismatch(self.bp_algorithm, self._site)
        return f"{reason}: BP paused" if reason else None

    def _update(self, now: float) -> None:
        """Fast lane, every `update_s`: tracking, movement, validity, publish. The slow work
        (vital signs ~70 ms, a BP forward pass ~0.5 s) runs in its own thread once the engine is
        started, so the picture never freezes; without a running engine (tests, offline replay)
        it runs inline and the behaviour is the same, only synchronous."""
        tracked = self.track(self.count / self.fs)
        person = tracked["person"]
        lost = self._loss > self.p.max_data_loss
        self._loss = self.data_loss()
        if (self._loss > self.p.max_data_loss) != lost:
            self._audit("data_loss" if not lost else "data_loss_end", loss=round(self._loss, 3))
        if person is None or self._loss > self.p.max_data_loss:  # nothing of the last person stays on screen;
                                                                 # with holes in the data no rate is shown either
            with self._slow_lock:
                self._slow.update(breath_bpm=None, breath_conf=None, heart_bpm=None, heart_conf=None, bp=None,
                                  site=None)
            self._site = None
        invalid = self._bp_invalid(person)
        if self._loss > self.p.max_data_loss:
            person_for_vitals = None
        else:
            person_for_vitals = person
        kind = invalid.split("(")[0] if invalid else None         # log a change of cause, not of its numbers
        if kind != self._bp_reason and self.bp_model:
            self._bp_reason = kind
            self._audit("bp_withheld" if invalid else "bp_conditions_ok", reason=invalid)
        if invalid:
            with self._slow_lock:
                self._readings.interrupt()                        # as a monitor aborts when the arm moves
                self._slow.update(bp=None, bp_status=invalid, bp_progress_s=0.0)
        if person_for_vitals is not None:
            if self._slow_thread.is_alive():
                self._slow_job = (person, now, invalid)          # latest wins; the worker picks it up
            else:
                self._slow_step(person, now, invalid)
        with self._slow_lock:
            extra = dict(self._slow)
        self._fps_frames = [(t, c) for t, c in self._fps_frames if now - t < 2.0] + [(now, self.count)]
        t0, c0 = self._fps_frames[0]
        fps = (self.count - c0) / (now - t0) if now > t0 else 0.0
        with self._lock:
            self._snapshot = Snapshot(time_s=self.count / self.fs, frames=self.count, fps=fps,
                                      missing_bytes=self._missing, data_loss=self._loss, range_m=self.range_axis,
                                      **tracked, **extra)
