"""Frame sources for real-time processing: the radar through the DCA1000, or a recording replay.

Both push `Frame`s into a queue from a background thread, so the processing engine does not
care where frames come from. The live source runs the radar with numFrames = 0 (endless) and
rebuilds frames from the UDP byte offsets with a small reorder window.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Protocol
import json
from pathlib import Path
import queue
import socket
import threading
import time

import numpy as np

from radarpipe.config import RadarConfig
from radarpipe.io.capture import CaptureOptions, start_stream
from radarpipe.io.dca1000 import DCA1000, open_data_socket, read_data_packet
from radarpipe.io.radar_cli import RadarCLI
from radarpipe.io.recording import ADC_FILE, CFG_FILE, META_FILE, Recording


@dataclass
class Frame:
    index: int
    data: bytes          # raw LVDS bytes of one frame (int16 stream)
    missing: int         # bytes that never arrived (zero-filled)
    arrival: float = 0.0     # radarpipe.timebase.now() when the first UDP packet holding bytes of this frame came;
    #                          0.0 = not known (a frame read from a file)


class FrameSource(Protocol):
    """What the engine needs from a source of raw frames (radar, replay, or a test double)."""
    config: RadarConfig
    queue: "queue.Queue[Frame]"
    label: str

    def start(self) -> None: ...
    def stop(self) -> None: ...

    @property
    def finished(self) -> bool: ...


class FrameAssembler:
    """Rebuild whole frames from UDP payloads keyed by byte offset.

    A ring of `depth` frames absorbs reordering; a frame is emitted once data `lag` frames
    beyond it has arrived (missing bytes are zero-filled and counted). Bytes of frames already
    emitted are dropped (`late_bytes`); a packet that straddles an emitted and a pending frame
    keeps its pending part. A per-byte "received" mask makes duplicated packets harmless, and a
    jump further ahead than the ring clears the slots it skips, so an old frame's bytes can never
    leak into the frame that reuses its slot.
    """

    def __init__(self, bytes_per_frame: int, depth: int = 64, lag: int = 2):
        self.bpf, self.depth, self.lag = bytes_per_frame, depth, lag
        self.buf = np.zeros(depth * bytes_per_frame, dtype=np.uint8)
        self.have = np.zeros(depth * bytes_per_frame, dtype=bool)
        self.next_frame = 0
        self.high = 0                              # highest byte offset seen (end of payload)
        self.late_bytes = 0                        # arrived after their frame was emitted
        self.skipped_frames = 0                    # given up on without emitting (gap > ring)

    def _clear(self, frame: int) -> None:
        slot = frame % self.depth
        self.buf[slot * self.bpf: (slot + 1) * self.bpf] = 0
        self.have[slot * self.bpf: (slot + 1) * self.bpf] = False

    def add(self, offset: int, payload: bytes) -> None:
        end = offset + len(payload)
        if end <= self.next_frame * self.bpf:
            self.late_bytes += len(payload)
            return
        if end > (self.next_frame + self.depth) * self.bpf:    # far ahead: give up on old frames
            new_next = (end - 1) // self.bpf - self.depth + 1
            for frame in range(self.next_frame, min(new_next, self.next_frame + self.depth)):
                self._clear(frame)
            self.skipped_frames += new_next - self.next_frame
            self.next_frame = new_next
        data = np.frombuffer(payload, dtype=np.uint8)
        pos = offset
        while pos < end:
            frame = pos // self.bpf
            stop = min(end, (frame + 1) * self.bpf)
            if frame >= self.next_frame:
                lo = (frame % self.depth) * self.bpf + pos - frame * self.bpf
                self.buf[lo: lo + stop - pos] = data[pos - offset: stop - offset]
                self.have[lo: lo + stop - pos] = True
            else:
                self.late_bytes += stop - pos
            pos = stop
        self.high = max(self.high, end)

    def pop_ready(self, flush: bool = False) -> list[Frame]:
        out = []
        last = self.high // self.bpf - (0 if flush else self.lag)
        while self.next_frame < last:
            slot = self.next_frame % self.depth
            span = slice(slot * self.bpf, (slot + 1) * self.bpf)
            out.append(Frame(self.next_frame, self.buf[span].tobytes(), int(self.bpf - self.have[span].sum())))
            self._clear(self.next_frame)
            self.next_frame += 1
        return out


class FirstPacketClock:
    """When did the first packet holding bytes of each frame arrive? That packet is sent inside the frame's first
    chirp (it needs at most one packet of new bytes), so its arrival is the start of the frame plus a small delay
    that is never negative: what radarpipe.timebase.FrameClock fits the radar's frame clock to. A frame whose first
    packets were lost is stamped by the first packet of it that did come (later: the fit takes the earliest ones); a
    frame of which nothing came gets no stamp."""

    def __init__(self, bytes_per_frame: int):
        self.bpf, self.stamped = bytes_per_frame, -1
        self.first: dict[int, float] = {}

    def packet(self, offset: int, size: int, arrived: float) -> None:
        last = (offset + size - 1) // self.bpf
        if last > self.stamped:
            for frame in range(max(self.stamped + 1, offset // self.bpf), last + 1):
                self.first[frame] = arrived
            self.stamped = last

    def pop(self, frame: int) -> float:
        """The stamp of `frame` (0.0: none); stamps of older frames that were never emitted are dropped."""
        if len(self.first) > 256:
            for old in [k for k in self.first if k < frame]:
                del self.first[old]
        return self.first.pop(frame, 0.0)


class ReplaySource:
    """Feeds a recording in real time (speed 1) or faster; loops if asked."""

    def __init__(self, recording: Recording, speed: float = 1.0, loop: bool = True):
        self.recording, self.config = recording, recording.config
        self.speed, self.loop = speed, loop
        self.queue: queue.Queue[Frame] = queue.Queue(maxsize=4096)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.label = f"replay {recording.path.name}"

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    @property
    def finished(self) -> bool:
        return not self._thread.is_alive()

    def _run(self) -> None:
        cfg, n = self.config, self.recording.num_frames
        if n == 0:
            return
        bpf, period = cfg.bytes_per_frame, 1 / (cfg.frame_rate_hz * self.speed)
        index, t0 = 0, time.perf_counter()
        with (self.recording.path / ADC_FILE).open("rb") as f:
            while not self._stop.is_set():
                k = index % n
                if k == 0 and index and not self.loop:
                    break
                if k == 0:
                    f.seek(0)
                frame = Frame(index, f.read(bpf), 0)
                while not self._stop.is_set():          # never block for ever on a stopped engine
                    try:
                        self.queue.put(frame, timeout=0.2)
                        break
                    except queue.Full:
                        pass
                index += 1
                delay = t0 + index * period - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)


@dataclass
class LiveOptions(CaptureOptions):
    """Capture options plus where to save the live stream."""
    save_root: Path | None = None       # also write the raw stream as a recording


class RadarSource:
    """Endless capture from the radar through the DCA1000 (same bring-up as io.capture)."""

    def __init__(self, config: RadarConfig, options: LiveOptions | None = None, log=print):
        self.config, self.options, self.log = config, options or LiveOptions(), log
        self.commands = config.capture_commands(0)            # numFrames 0 = run until sensorStop
        self.queue: queue.Queue[Frame] = queue.Queue(maxsize=4096)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._receive, daemon=True)
        self.label = "radar (live)"
        self.stats = {"packets": 0, "rejected_packets": 0, "frames": 0, "missing_bytes": 0, "dropped_frames": 0}
        self.failed: str | None = None          # why the receive thread died, if it did
        self._save = None

    def start(self) -> None:
        opts = self.options
        self.sock = open_data_socket()
        self.dca = DCA1000()
        self.cli = RadarCLI(opts.cli_port)
        if opts.save_root:
            self._save = Path(opts.save_root) / datetime.now().strftime("%Y%m%d_%H%M%S")
            self._save.mkdir(parents=True)
            (self._save / CFG_FILE).write_text("\n".join(self.commands) + "\n", encoding="utf-8")
            self._save_file = (self._save / ADC_FILE).open("wb")
        self.firmware = start_stream(self.dca, self.cli, self.sock, self.commands, opts, self.log)
        self.log(f"{self.config.summary()}; sensorStart OK, streaming")
        self._thread.start()

    def _receive(self) -> None:
        """UDP -> frames. Any error (socket closed, disk full while saving) ends the stream with
        a logged reason and `failed` set, instead of a silent thread death."""
        try:
            self._receive_loop()
        except Exception as exc:
            if not self._stop.is_set():
                self.failed = f"{type(exc).__name__}: {exc}"
                self.log(f"radar stream stopped: {self.failed}")

    def _receive_loop(self) -> None:
        asm = FrameAssembler(self.config.bytes_per_frame)
        clock = FirstPacketClock(self.config.bytes_per_frame)
        self.sock.settimeout(0.2)
        while not self._stop.is_set():
            try:
                packet = read_data_packet(self.sock)
            except socket.timeout:
                continue
            arrived = time.perf_counter()                    # the PC clock of every stamp (radarpipe.timebase.now)
            if packet is None:                               # not from the DCA1000 or malformed
                self.stats["rejected_packets"] += 1
                continue
            self.stats["packets"] += 1
            clock.packet(packet[0], len(packet[1]), arrived)
            asm.add(*packet)
            for frame in asm.pop_ready():
                frame.arrival = clock.pop(frame.index)
                self.stats["frames"] += 1
                self.stats["missing_bytes"] += frame.missing
                if self._save:
                    self._save_file.write(frame.data)
                try:
                    self.queue.put_nowait(frame)
                except queue.Full:
                    self.stats["dropped_frames"] += 1

    def stop(self) -> None:
        """Safe after a failed start(): closes only what was opened."""
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=2)
        cli, dca, sock = (getattr(self, k, None) for k in ("cli", "dca", "sock"))
        try:
            if cli and dca:                              # also after a start that failed half-way: it may be streaming
                cli.send("sensorStop", 0.5)
                dca.stop_record()
        except Exception as exc:                         # device already gone (unplugged)
            self.log(f"stop: {exc}")
        finally:
            for closer in (cli and cli.__exit__, dca and dca.close, sock and sock.close):
                if closer:
                    try:
                        closer()
                    except Exception:
                        pass
        if self._save:
            self._save_file.close()
            meta = {**self.stats, "firmware": self.firmware, "live": True,
                    "frames_complete": self.stats["frames"], "config_summary": self.config.summary()}
            (self._save / META_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")
            self.log(f"Saved live stream to {self._save}")

    @property
    def finished(self) -> bool:
        return self.failed is not None
