"""Threads of the Recorder, and the frame source of its review mode.

    source thread (radar: live.stream.RadarSource, UDP -> frames)
        -> writer thread      every frame to disk first, nothing else may delay it
            -> processing thread   a copy of the newest frames -> plots (may fall behind and drop)
                -> GUI             polls the newest snapshot

The radar source is radarpipe's own, unchanged. `FileSource` plays a recorded session from any
position for the review mode. There is no artificial signal in this program: frames come from
the radar or from a file the radar wrote.
"""
from __future__ import annotations

from collections import deque
import queue
import threading
import time

from radarpipe.config import RadarConfig
from radarpipe.io.dca1000 import DCA1000
from radarpipe.io.recording import ADC_FILE, Recording
from radarpipe.live.stream import Frame

STALL_S = 0.5                # no frame for this long: the frame clock runs on the PC clock
DISPLAY_BACKLOG_S = 2.0      # live: frames kept for the plots while processing is busy
BATCH_FRAMES = 256
SNAPSHOT_S, SLOW_S = 0.25, 2.0    # the screen is fed 4 times a second; bin choice and rates every 2 s
PREROLL_S = 21.0             # review: history replayed before the position that was asked for


def _offer(source, frame: Frame) -> None:
    """Put a frame in a source's queue; wait while it is full, give up when the source stops."""
    while not source._stop.is_set():
        try:
            source.queue.put(frame, timeout=0.2)
            return
        except queue.Full:
            pass


class FileSource:
    """A recorded session from any position at `speed` x real time. `seek` first replays the
    seconds before the target as fast as possible so the plots have their history."""

    def __init__(self, recording: Recording, speed: float = 1.0):
        self.recording, self.config = recording, recording.config
        self.total = recording.num_frames
        self.speed, self.paused, self.position = speed, True, 0
        self.queue: queue.Queue[Frame] = queue.Queue(maxsize=BATCH_FRAMES)
        self.label = f"review {recording.path.name} (not live)"
        self._target: int | None = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2)         # the session file is closed when this returns

    @property
    def finished(self) -> bool:
        return False

    def seek(self, frame: int) -> None:
        self._target = max(0, min(int(frame), self.total - 1))

    def _run(self) -> None:
        cfg = self.config
        bpf, fps = cfg.bytes_per_frame, cfg.frame_rate_hz
        due = time.perf_counter()
        with (self.recording.path / ADC_FILE).open("rb") as f:
            while not self._stop.is_set():
                target, self._target = self._target, None
                if target is not None:                           # replay the history, end on the target
                    self.position = max(0, target - int(PREROLL_S * fps))
                    burst = target + 1
                elif self.paused or self.position >= self.total:
                    time.sleep(0.02)
                    due = time.perf_counter()
                    continue
                else:
                    behind = int((time.perf_counter() - due) * fps * self.speed) + 1
                    burst = min(self.total, self.position + max(1, min(behind, BATCH_FRAMES)))
                f.seek(self.position * bpf)
                while self.position < burst and self._target is None and not self._stop.is_set():
                    _offer(self, Frame(self.position, f.read(bpf), 0))
                    self.position += 1
                    due += 1 / (fps * self.speed)
                if target is not None:
                    due = time.perf_counter()
                delay = due - time.perf_counter()
                if delay > 0:
                    time.sleep(min(delay, 0.05))
                elif delay < -1.0:
                    due = time.perf_counter()


def quiet_radar() -> None:
    """After a start that failed half-way: stop the DCA1000 recording and reset the radar.
    Until 2026-10-07 RadarSource.stop() did neither for a stream that had not started, and the
    radar kept streaming and did not answer on its serial port (seen 2026-10-05: the next device
    check said "COM4 open but no reply"). It now sends sensorStop and STOP_RECORD; the reset is
    done only here. Tidying up: an error here is not reported."""
    try:
        with DCA1000() as dca:
            dca.stop_record()
            dca.reset_radar()
    except Exception:
        pass


def stream_test(config: RadarConfig, options=None, seconds: float = 3.0, log=print) -> tuple[bool, str]:
    """The last part of the device check: start the radar, receive raw ADC for a few seconds,
    stop. (passed, what was seen). The connection is only complete when frames really arrive on
    the data port without missing bytes - the other checks do not prove that."""
    from radarpipe.live.stream import RadarSource
    source = RadarSource(config, options, log=log)
    frames = missing = 0
    first = None
    try:
        source.start()
        deadline = time.perf_counter() + seconds + 3.0
        while time.perf_counter() < deadline and (first is None or time.perf_counter() - first < seconds):
            try:
                frame = source.queue.get(timeout=0.2)
            except queue.Empty:
                continue
            first = first or time.perf_counter()
            frames += 1
            missing += frame.missing
    except Exception as exc:
        source.stop()
        quiet_radar()
        return False, f"{type(exc).__name__}: {exc}"
    source.stop()
    want = int(seconds * config.frame_rate_hz)
    return frames >= 0.97 * want and missing == 0, (f"{frames} frames in {seconds:g} s (about {want} expected), "
                                                     f"{missing} bytes missing, firmware {getattr(source, 'firmware', '?')}")


class Engine:
    """Moves frames from a source to the store (if any) and to the processor.

    With a store (a live session) the plots are served from a short backlog and may skip frames; the
    file never does. Without a store (review) nothing is skipped."""

    def __init__(self, source, processor, store=None):
        self.source, self.processor, self.store = source, processor, store
        self.fps = source.config.frame_rate_hz
        self._display: deque = deque(maxlen=None if store is None else int(DISPLAY_BACKLOG_S * self.fps))
        self.latest_frame, self.last_arrival, self._clock = -1, 0.0, 0
        # (frame, PC clock of its first packet) of the newest 30 s of frames that carry one: the frame clock while it runs
        self.recent_arrivals: deque = deque(maxlen=int(30 * self.fps))
        self.snapshot = None
        self.failed: str | None = None          # the writer stopped (disk full ...): nothing more is stored
        self.problem: str | None = None         # the plots failed on a batch; the recording is not affected
        self._stop = threading.Event()
        self._threads = [threading.Thread(target=self._write, daemon=True),
                         threading.Thread(target=self._process, daemon=True)]

    def start(self) -> None:
        """Blocks while the radar boots (a few seconds); raises what the source raises."""
        self.source.start()
        for thread in self._threads:
            thread.start()

    def _write(self) -> None:
        while True:
            try:
                frame = self.source.queue.get(timeout=0.2)
            except queue.Empty:
                if self._stop.is_set():
                    return
                continue
            if self.store is not None and self.failed is None:
                try:
                    self.store.write_frame(frame, time.time())
                except OSError as exc:
                    self.failed = str(exc)
            self._display.append(frame)
            if getattr(frame, "arrival", 0.0):
                self.recent_arrivals.append((frame.index, frame.arrival))
            self.latest_frame, self.last_arrival = frame.index, time.perf_counter()

    def _process(self) -> None:
        next_slow = next_snapshot = 0.0
        while not self._stop.is_set():
            frames = []
            while self._display and len(frames) < BATCH_FRAMES:
                frames.append(self._display.popleft())
            if not frames:
                self._stop.wait(0.02)
                continue
            try:
                self.processor.push(frames)
                now = time.perf_counter()
                if now >= next_slow:
                    self.processor.slow()
                    next_slow = now + SLOW_S
                if now >= next_snapshot and len(self._display) < BATCH_FRAMES:
                    self.snapshot = self.processor.snapshot() or self.snapshot
                    next_snapshot = now + SNAPSHOT_S
                self.problem = None
            except Exception as exc:                             # never let a plot stop the recording
                self.problem = repr(exc)
            if len(self._display) < 8:
                self._stop.wait(0.03)

    def frame_now(self) -> int:
        """The clock for marks: the newest radar frame. While no frame arrives (cable out) it
        runs on at the frame rate by the PC clock, so timers keep going. Never steps back."""
        if self.latest_frame >= 0:
            age = time.perf_counter() - self.last_arrival
            self._clock = max(self._clock, self.latest_frame + (int(age * self.fps) if age > STALL_S else 0))
        return self._clock

    def stop(self) -> None:
        """Stop the source, store what is still queued, close the files."""
        try:
            self.source.stop()
        finally:
            self._stop.set()
            for thread in self._threads:
                if thread.is_alive():
                    thread.join(timeout=10)
            if self.store is not None:
                self.store.close()
