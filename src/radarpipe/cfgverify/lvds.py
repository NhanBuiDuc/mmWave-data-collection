"""Read the frame rate from the radar's own raw-data stream (DCA1000, any frame rate, nothing sent to the radar).

The radar sends the ADC samples of one frame as a burst (12 chirps of 70 us for v2), then stays silent until the next frame.
So the frame period is the time between the starts of the bursts, and the bytes of one burst are one frame
(samples x RX x chirps x 4 B = 49152 B for v2). Both are produced by the RF front end under the configuration the
firmware loaded at run time, so reading them proves the radar runs that configuration, with no firmware rebuild and
no help from the demo's UART (which is silent at 200 Hz: its processing takes ~7 ms per frame).

What is done to the radar: nothing. The DCA1000 FPGA is set to stream (as the Recorder does) and the packets that
arrive are timed with the PC clock; the radar has to be running already (sensorStart accepted).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import socket
import threading
import time

import numpy as np

from radarpipe.io import dca1000

GAP_FLOOR_S = 1.0e-3            # a pause longer than this (and than 20 x the usual gap inside a burst) ends a burst


@dataclass
class LvdsReport:
    packets: int
    seconds: float
    bursts: int                  # complete frames seen
    frame_rate_hz: float         # where the burst starts repeat (peak of their periodogram)
    period_ms: float             # 1 / frame_rate_hz
    bytes_per_frame: int         # stream bytes between burst starts, per frame (packets do not respect frame edges)
    burst_ms: float              # median time from the first to the last packet of a burst (the chirps)
    data_rate_mb_s: float        # all bytes / time
    lost_packets: int            # holes in the byte offsets of the stream
    coherence: float             # 0..1: how sharply the burst starts repeat at that rate (1 = perfectly regular)
    starts_s: np.ndarray = field(default_factory=lambda: np.zeros(0))   # burst start times, seconds from the first packet
    packet_times_s: np.ndarray = field(default_factory=lambda: np.zeros(0))   # arrival time of every packet (for the picture)

    def lines(self) -> list[str]:
        return [f"raw-data packets            {self.packets} in {self.seconds:.1f} s",
                f"frames (bursts) seen        {self.bursts}",
                f"frame rate                  {self.frame_rate_hz:.3f} Hz   (period {self.period_ms:.4f} ms, "
                f"regularity {self.coherence:.2f})",
                f"bytes per frame             {self.bytes_per_frame}",
                f"burst length                {self.burst_ms:.3f} ms",
                f"data rate                   {self.data_rate_mb_s:.3f} MB/s",
                f"packets lost                {self.lost_packets}"]


def analyse(times: np.ndarray, offsets: np.ndarray, sizes: np.ndarray) -> LvdsReport | None:
    """`times` PC arrival time of each packet (s), `offsets` its byte offset in the stream, `sizes` its payload bytes."""
    n = len(times)
    if n < 20:
        return None
    gaps = np.diff(times)
    threshold = max(GAP_FLOOR_S, 20.0 * float(np.median(gaps)))
    starts = np.concatenate([[0], np.where(gaps > threshold)[0] + 1])        # index of the first packet of each burst
    if len(starts) < 4:
        return None
    # a late packet inside a burst can look like the start of a new one: keep only starts a good part of a period apart
    rough = float(np.median(np.diff(times[starts])))
    kept = [starts[0]]
    for i in starts[1:]:
        if times[i] - times[kept[-1]] > 0.5 * rough:
            kept.append(i)
    starts = np.array(kept)
    if len(starts) < 4:
        return None
    # Frame rate = the frequency at which the burst starts repeat: the peak of |sum exp(2 pi i f t)| around the rough value.
    # Unlike numbering the bursts, this does not care about a burst the PC delivered late, split or missed, and a late
    # arrival (Windows only ever delays a packet, up to ~10 ms) only moves a phase, not the frequency.
    t0 = times[starts[1:-1]]
    if len(t0) < 3:
        return None
    period = np.diff(t0)
    f0 = 1.0 / float(np.median(period))
    grid = f0 * (1.0 + np.linspace(-0.04, 0.04, 8001))
    power = np.abs(np.exp(2j * np.pi * np.outer(grid, t0 - t0[0])).sum(axis=1)) / len(t0)
    i = int(np.argmax(power))
    fine = f0 * (1.0 + np.linspace(grid[i] / f0 - 1 - 1e-4, grid[i] / f0 - 1 + 1e-4, 401))
    fine_power = np.abs(np.exp(2j * np.pi * np.outer(fine, t0 - t0[0])).sum(axis=1)) / len(t0)
    rate = float(fine[int(np.argmax(fine_power))])
    coherence = float(fine_power.max())
    burst_len = np.array([times[b - 1] - times[a] for a, b in zip(starts[1:-1], starts[2:])])
    span = float(times[-1] - times[0])
    bytes_per_frame = float(offsets[-1] + sizes[-1] - offsets[0]) / (span * rate)
    expected_bytes = int(offsets[-1] + sizes[-1] - offsets[0])
    lost = max(0, int(round((expected_bytes - int(sizes.sum())) / max(1, int(np.median(sizes))))))
    return LvdsReport(
        packets=n, seconds=span, bursts=len(t0), frame_rate_hz=rate, period_ms=1e3 / rate,
        bytes_per_frame=int(round(bytes_per_frame)), burst_ms=float(np.median(burst_len)) * 1e3,
        data_rate_mb_s=float(sizes.sum()) / span / 1e6, lost_packets=lost, coherence=coherence,
        starts_s=t0 - times[0], packet_times_s=(times - times[0]).astype(np.float32))


def listen(seconds: float = 3.0) -> LvdsReport | None:
    """Set the DCA1000 to stream, time the packets for `seconds`, stop. None when no raw data arrives."""
    times, offsets, sizes = [], [], []
    with dca1000.DCA1000() as dca:
        sock = dca1000.open_data_socket()
        try:
            dca.configure()
            dca.start_fresh_record(sock)
            sock.settimeout(0.2)
            end = time.perf_counter() + seconds
            while time.perf_counter() < end:
                try:
                    packet = dca1000.read_data_packet(sock)
                except socket.timeout:
                    continue
                if packet is None:
                    continue
                times.append(time.perf_counter())
                offsets.append(packet[0])
                sizes.append(len(packet[1]))
        finally:
            dca.stop_record()
            sock.close()
    return analyse(np.array(times), np.array(offsets), np.array(sizes))


def block_starts(t_ms: np.ndarray) -> np.ndarray:
    """Where the blocks (frames) begin in the packet times (ms) of one picture: a packet after a silence of more than
    1 ms starts a block; a lone late packet inside the silence (Windows) is not a block of its own."""
    t_ms = np.sort(np.asarray(t_ms, dtype=float))
    if len(t_ms) < 2:
        return t_ms[:1]
    starts = t_ms[np.concatenate([[True], np.diff(t_ms) > max(GAP_FLOOR_S * 1e3, 20.0 * float(np.median(np.diff(t_ms))))])]
    if len(starts) < 3:
        return starts
    rough = float(np.median(np.diff(starts)))
    kept = [starts[0]]
    for x in starts[1:]:
        if x - kept[-1] >= 0.7 * rough:
            kept.append(x)
    return np.array(kept)


def scope(times: np.ndarray, window_ms: float = 100.0, bin_ms: float = 0.25) -> tuple[np.ndarray, np.ndarray] | None:
    """The newest full `window_ms` of packets, started at a burst start (like an oscilloscope trigger, so the picture
    does not jump): packets per `bin_ms`, and the block starts counted in it (ms). None when there is not enough yet."""
    if len(times) < 20:
        return None
    gaps = np.diff(times)
    starts = np.concatenate([[0], np.where(gaps > max(GAP_FLOOR_S, 20.0 * float(np.median(gaps))))[0] + 1])
    ready = [i for i in starts if times[i] + window_ms / 1e3 <= times[-1]]
    if not ready:
        return None
    # The PC can only deliver a packet late, never early, so a stall merges two frames into one block and never invents
    # one: of the newest triggers, draw the window in which the most blocks arrived on time.
    bins = np.arange(0.0, window_ms + bin_ms, bin_ms)
    best = None
    for i in ready[-12:]:
        t_ms = (times - times[i]) * 1e3 + 0.05
        t_ms = t_ms[(t_ms >= 0) & (t_ms < window_ms)]
        blocks = block_starts(t_ms)
        if best is None or len(blocks) >= len(best[1]):
            best = (np.histogram(t_ms, bins=bins)[0], blocks)
    return best


class LiveReader:
    """Keeps listening to the raw-data stream and calls `on_view(dict)` about five times a second with the newest
    100 ms (`counts`) and, every half second, the frame rate over the last `keep_s` seconds. Sends nothing to the radar.
    The DCA1000 command socket is only held while the FPGA is started and stopped, so the radar can be reset and
    configured by another window while this runs."""

    def __init__(self, on_view, keep_s: float = 2.5):
        self.on_view = on_view
        self.keep_s = keep_s

    def run(self, stop) -> None:
        """One thread only reads and time-stamps packets (it must never wait for anything else, or the packets queue up
        and get the same time); this thread analyses a snapshot of them."""
        sock = dca1000.open_data_socket()
        try:
            with dca1000.DCA1000() as dca:
                dca.configure()
                dca.start_fresh_record(sock)
            sock.settimeout(0.05)
            buf: list[tuple[float, int, int]] = []
            lock = threading.Lock()

            def read() -> None:
                while not stop.is_set():
                    try:
                        packet = dca1000.read_data_packet(sock)
                    except socket.timeout:
                        continue
                    except OSError:
                        return
                    if packet is None:
                        continue
                    now = time.perf_counter()
                    with lock:
                        buf.append((now, packet[0], len(packet[1])))
                        if buf[0][0] < now - self.keep_s:
                            del buf[:next((i for i, b in enumerate(buf) if b[0] >= now - self.keep_s), len(buf))]

            reader = threading.Thread(target=read, daemon=True)
            reader.start()
            last_rate = 0.0
            rate = coherence = None
            while not stop.wait(0.2):
                with lock:
                    snap = list(buf)
                now = time.perf_counter()
                arr = np.array(snap) if snap else np.zeros((0, 3))
                fresh = len(arr) > 1 and now - arr[-1, 0] < 0.5
                if now - last_rate >= 0.5:
                    last_rate = now
                    rep = analyse(arr[:, 0], arr[:, 1].astype(np.int64), arr[:, 2].astype(np.int64)) if fresh else None
                    rate, coherence = (rep.frame_rate_hz, rep.coherence) if rep else (None, None)
                shown = scope(arr[:, 0]) if fresh else None
                secs = float(arr[-1, 0] - arr[0, 0]) if len(arr) > 1 else 0.0
                self.on_view({"counts": shown[0] if shown else None, "starts_ms": shown[1] if shown else None,
                              "rate_hz": rate if fresh else None, "coherence": coherence, "packets": len(arr),
                              "mb_s": float(arr[:, 2].sum()) / secs / 1e6 if secs > 0 else 0.0})
            reader.join(1.0)
        finally:
            try:
                with dca1000.DCA1000() as dca:
                    dca.stop_record()
            except Exception:                         # noqa: BLE001  the DCA1000 may be gone: nothing left to stop
                pass
            sock.close()
