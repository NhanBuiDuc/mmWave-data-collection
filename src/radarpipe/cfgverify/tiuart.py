"""Data-UART output of the TI mmWave SDK 3.6 xWR68xx MMW Demo: frame headers and the stats TLV.

Format (packages/ti/demo/xwr68xx/mmw/include/mmw_output.h, mss/mss_main.c MmwDemo_transmitProcessedOutput):
    header, 40 bytes little-endian, written for EVERY frame whatever guiMonitor says:
        magicWord      8 bytes  02 01 04 03 06 05 08 07
        version, totalPacketLen, platform, frameNumber, timeCpuCycles, numDetectedObj, numTLVs, subFrameNumber  (uint32)
    then numTLVs x (type uint32, length uint32, payload); the packet is padded to a multiple of 32 bytes
    (totalPacketLen includes the header and the padding).
    frameNumber   = stats->frameStartIntCounter: frame-start interrupts of the RF front end
    timeCpuCycles = Pmu_getCount(0): cycle counter of the MSS R4F, R4F_CLOCK_MHZ = 200 (sys_common_xwr68xx_mss.h);
                    32 bit, wraps every 21.47 s.
TI's Industrial Visualizer reads the same header with struct 'Q8I' (common/parseFrame.py, parseStandardFrame).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import struct

import numpy as np

MAGIC = bytes([2, 1, 4, 3, 6, 5, 8, 7])
HEADER = struct.Struct("<Q8I")
HEADER_LEN = HEADER.size                       # 40
R4F_CLOCK_HZ = 200e6
DATA_BAUD = 921600
TLV_STATS, TLV_TEMPERATURE = 6, 9
STATS = struct.Struct("<6I")
STATS_FIELDS = ("interFrameProcessingTime_us", "transmitOutputTime_us", "interFrameProcessingMargin_us",
                "interChirpProcessingMargin_us", "activeFrameCPULoad_pct", "interFrameCPULoad_pct")
MAX_PACKET = 1 << 20


@dataclass
class Packet:
    version: int
    total_len: int
    platform: int
    frame_number: int
    time_cpu_cycles: int
    num_detected: int
    num_tlvs: int
    subframe: int
    pc_time_s: float                           # PC clock when the packet was complete
    tlvs: dict = field(default_factory=dict)   # type -> payload bytes

    @property
    def stats(self) -> dict | None:
        payload = self.tlvs.get(TLV_STATS)
        if payload is None or len(payload) < STATS.size:
            return None
        return dict(zip(STATS_FIELDS, STATS.unpack_from(payload)))

    @property
    def platform_text(self) -> str:
        return f"{self.platform:x}"            # 0xa6843 = xWR6843

    @property
    def version_text(self) -> str:
        v = self.version
        return f"{v >> 24 & 0xFF}.{v >> 16 & 0xFF}.{v >> 8 & 0xFF}.{v & 0xFF}"


def parse_packet(buf: bytes, pc_time_s: float = 0.0) -> Packet:
    """One complete packet (starting with the magic word) -> Packet."""
    magic, version, total, platform, frame, cycles, ndet, ntlv, sub = HEADER.unpack_from(buf)
    if buf[:8] != MAGIC:
        raise ValueError("no magic word")
    p = Packet(version, total, platform, frame, cycles, ndet, ntlv, sub, pc_time_s)
    pos = HEADER_LEN
    for _ in range(ntlv):
        if pos + 8 > len(buf):
            break
        kind, length = struct.unpack_from("<2I", buf, pos)
        pos += 8
        p.tlvs[kind] = bytes(buf[pos:pos + length])
        pos += length
    return p


class StreamParser:
    """Bytes from the data UART in, complete packets out. Resyncs on the magic word after garbage."""

    def __init__(self):
        self.buf = bytearray()
        self.dropped_bytes = 0

    def feed(self, data: bytes, pc_time_s: float = 0.0) -> list[Packet]:
        self.buf.extend(data)
        out = []
        while True:
            start = self.buf.find(MAGIC)
            if start < 0:
                keep = len(MAGIC) - 1                   # a magic word may be split across reads
                self.dropped_bytes += max(0, len(self.buf) - keep)
                del self.buf[:max(0, len(self.buf) - keep)]
                return out
            if start:
                self.dropped_bytes += start
                del self.buf[:start]
            if len(self.buf) < HEADER_LEN:
                return out
            total = HEADER.unpack_from(self.buf)[2]
            if total < HEADER_LEN or total > MAX_PACKET:  # not a header after all
                self.dropped_bytes += 1
                del self.buf[:1]
                continue
            if len(self.buf) < total:
                return out
            out.append(parse_packet(bytes(self.buf[:total]), pc_time_s))
            del self.buf[:total]


@dataclass
class RateReport:
    packets: int
    frames_counted: int                 # frames the RF front end started between first and last packet
    frames_missing_on_uart: int         # frame numbers with no packet (UART output skipped, radar ran)
    chip_period_ms: float               # median period on the firmware clock
    chip_period_mean_ms: float          # (last - first chip time) / frames, over the whole run
    chip_rate_hz: float
    chip_period_p01_ms: float
    chip_period_p99_ms: float
    pc_rate_hz: float                   # frames / PC seconds (USB-serial jitter, only a cross-check)
    clock_ratio: float                  # chip seconds / PC seconds over the run (1.000 if 200 MHz is right)
    chip_seconds: float

    def lines(self, expected_hz: float | None = None) -> list[str]:
        out = [f"packets received            {self.packets}",
               f"frames counted by firmware  {self.frames_counted}  (frameNumber, last - first + 1)",
               f"frames without a packet     {self.frames_missing_on_uart}",
               f"frame period, chip clock    median {self.chip_period_ms:.4f} ms, mean {self.chip_period_mean_ms:.4f} ms"
               f"  (1st-99th pct {self.chip_period_p01_ms:.4f} .. {self.chip_period_p99_ms:.4f})",
               f"frame rate, chip clock      {self.chip_rate_hz:.3f} Hz",
               f"frame rate, PC clock        {self.pc_rate_hz:.3f} Hz",
               f"chip clock / PC clock       {self.clock_ratio:.5f}  over {self.chip_seconds:.1f} s"]
        if expected_hz:
            out.append(f"cfg says                    {expected_hz:.3f} Hz  ->  difference "
                       f"{(self.chip_rate_hz - expected_hz) / expected_hz * 100:+.3f} %")
        return out


def rate_report(packets: list[Packet]) -> RateReport | None:
    """Frame rate from the packets of one run (subframe 0 only). None with fewer than 3 packets."""
    pk = [p for p in packets if p.subframe == 0]
    # sensorStart restarts frameNumber at 1, and a header of the previous run may still be in the UART buffers:
    # keep the longest stretch where frameNumber only goes up (measured 2026-12-14: a stale frame 101, then 1, 2, ...)
    runs, start = [], 0
    for i in range(1, len(pk) + 1):
        if i == len(pk) or pk[i].frame_number <= pk[i - 1].frame_number:
            runs.append(pk[start:i])
            start = i
    pk = max(runs, key=len) if runs else []
    if len(pk) < 3:
        return None
    frames = np.array([p.frame_number for p in pk], dtype=np.int64)
    cycles = np.array([p.time_cpu_cycles for p in pk], dtype=np.int64)
    pc = np.array([p.pc_time_s for p in pk], dtype=float)
    d_cyc = np.diff(cycles) % (1 << 32)                 # 32-bit counter wraps every 21.47 s
    d_frm = np.diff(frames)
    ok = d_frm > 0
    per_frame_s = d_cyc[ok] / d_frm[ok] / R4F_CLOCK_HZ
    chip_seconds = float(d_cyc.sum() / R4F_CLOCK_HZ)
    n_frames = int(frames[-1] - frames[0])
    mean_period = chip_seconds / n_frames if n_frames else float("nan")
    # PC arrival times: USB-serial delivers in bursts and the first packets wait in buffers, so the PC period is the
    # slope of a straight line through (frameNumber, arrival time), not (last - first) / frames
    pc_period = float(np.polyfit(frames - frames[0], pc - pc[0], 1)[0]) if n_frames else float("nan")
    pc_seconds = pc_period * n_frames
    return RateReport(
        packets=len(pk),
        frames_counted=n_frames + 1,
        frames_missing_on_uart=int(n_frames + 1 - len(pk)),
        chip_period_ms=float(np.median(per_frame_s) * 1e3),
        chip_period_mean_ms=mean_period * 1e3,
        chip_rate_hz=1.0 / mean_period if n_frames else float("nan"),
        chip_period_p01_ms=float(np.percentile(per_frame_s, 1) * 1e3),
        chip_period_p99_ms=float(np.percentile(per_frame_s, 99) * 1e3),
        pc_rate_hz=n_frames / pc_seconds if pc_seconds > 0 else float("nan"),
        clock_ratio=chip_seconds / pc_seconds if pc_seconds > 0 else float("nan"),
        chip_seconds=chip_seconds,
    )


def build_packet(frame_number: int, time_cpu_cycles: int, tlvs: dict | None = None, platform: int = 0xA6843,
                 version: int = 0x03060000, subframe: int = 0) -> bytes:
    """A packet as the firmware writes it (for tests and the demo mode)."""
    body = b"".join(struct.pack("<2I", k, len(v)) + v for k, v in (tlvs or {}).items())
    total = -(-(HEADER_LEN + len(body)) // 32) * 32
    head = HEADER.pack(int.from_bytes(MAGIC, "little"), version, total, platform, frame_number,
                       time_cpu_cycles % (1 << 32), 0, len(tlvs or {}), subframe)
    return (head + body).ljust(total, b"\0")
