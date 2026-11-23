"""DCA1000EVM control and data protocol over UDP (replaces DCA1000EVM_CLI_Control.exe).

Protocol facts from the mmWave Studio DCA1000 reference code (rf_api.h / rf_api.cpp) and
SPRUIJ4A sections 4-5. Command framing idea as in OpenRadar (Apache-2.0), see NOTICE.

Notes from bring-up on this setup:
* The DCA1000 answers commands from UDP source port 1024, not 4096. On Windows the Ethernet
  network must be "Private" (the Public profile had AllowInboundRules = False).
* RESET_AR_DEV really resets the radar through the 60-pin cable (MCU_RSTn).
"""
from __future__ import annotations

from dataclasses import dataclass
import socket
import struct
import time

HEADER, FOOTER = 0xA55A, 0xEEAA

CMD_RESET_FPGA = 0x01
CMD_RESET_AR_DEV = 0x02
CMD_CONFIG_FPGA = 0x03
CMD_START_RECORD = 0x05
CMD_STOP_RECORD = 0x06
CMD_SYSTEM_ALIVENESS = 0x09
CMD_CONFIG_RECORD = 0x0B
CMD_READ_FPGA_VERSION = 0x0E

PC_IP, DCA_IP = "192.168.33.30", "192.168.33.180"
CONFIG_PORT, DATA_PORT = 4096, 4098

# rf_api.h enums
LOG_RAW = 1
LVDS_4_LANE, LVDS_2_LANE = 1, 2
XFER_CAPTURE = 1
CAPTURE_ETH_STREAM = 2
FORMAT_16BIT = 3

MAX_BYTES_PER_PACKET = 1470
DATA_HEADER_SIZE = 10              # sequence number (4 B) + bytes sent before this packet (6 B)
FPGA_CLK_PERIOD_NS = 8


class DCA1000Error(RuntimeError):
    pass


@dataclass(frozen=True)
class FpgaVersion:
    major: int
    minor: int
    playback: bool

    def __str__(self) -> str:
        return f"{self.major}.{self.minor} [{'Playback' if self.playback else 'Record'}]"


def encode_command(cmd: int, payload: bytes = b"") -> bytes:
    return struct.pack("<HHH", HEADER, cmd, len(payload)) + payload + struct.pack("<H", FOOTER)


def decode_response(packet: bytes) -> tuple[int, int] | None:
    """(command, status) of a response packet, or None if it is not a valid response."""
    if len(packet) < 8:
        return None
    header, cmd, status, footer = struct.unpack_from("<HHHH", packet)
    return (cmd, status) if header == HEADER and footer == FOOTER else None


def _bind(sock: socket.socket, port: int, host: str = PC_IP) -> None:
    """Listen only on the Ethernet interface wired to the DCA1000, never on every interface of
    the PC (a datagram from another network cannot reach the socket at all)."""
    try:
        sock.bind((host, port))
    except OSError as exc:
        sock.close()
        raise OSError(f"cannot listen on {host}:{port} ({exc}): the Ethernet adapter must have the static "
                      f"address {host} and the port must be free (run `radarpipe check`)") from exc


class DCA1000:
    """Command channel to the DCA1000. Use as a context manager."""

    def __init__(self, dca_ip: str = DCA_IP, timeout: float = 2.0):
        self.dca_ip = dca_ip
        self.timeout = timeout
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        _bind(self.sock, CONFIG_PORT)

    def __enter__(self) -> "DCA1000":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        self.sock.close()

    def command(self, cmd: int, payload: bytes = b"") -> int | None:
        """Send a command; return its status (0 = success) or None on timeout."""
        self.sock.sendto(encode_command(cmd, payload), (self.dca_ip, CONFIG_PORT))
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            self.sock.settimeout(max(deadline - time.monotonic(), 0.01))
            try:
                packet, _ = self.sock.recvfrom(2048)
            except socket.timeout:
                return None
            response = decode_response(packet)
            if response and response[0] == cmd:
                return response[1]
        return None

    def _require(self, cmd: int, payload: bytes, what: str) -> None:
        status = self.command(cmd, payload)
        if status != 0:
            raise DCA1000Error(f"DCA1000 {what} failed (status={status}); run `radarpipe check`")

    def is_alive(self) -> bool:
        return self.command(CMD_SYSTEM_ALIVENESS) == 0

    def fpga_version(self) -> FpgaVersion | None:
        status = self.command(CMD_READ_FPGA_VERSION)
        if status is None:
            return None
        return FpgaVersion(status & 0x7F, (status >> 7) & 0x7F, bool(status & 0x4000))

    def configure(self, lvds_lanes: int = 2, packet_delay_us: int = 25) -> None:
        """Raw mode, LVDS capture, Ethernet streaming, 16-bit samples."""
        lanes = LVDS_2_LANE if lvds_lanes == 2 else LVDS_4_LANE
        self._require(CMD_CONFIG_FPGA,
                      bytes([LOG_RAW, lanes, XFER_CAPTURE, CAPTURE_ETH_STREAM, FORMAT_16BIT, 30]),
                      "CONFIG_FPGA")
        delay_clocks = packet_delay_us * 1000 // FPGA_CLK_PERIOD_NS
        if not 0 <= delay_clocks <= 0xFFFF:
            raise ValueError(f"packet delay {packet_delay_us} us is outside 0 .. "
                             f"{0xFFFF * FPGA_CLK_PERIOD_NS // 1000} us (16-bit FPGA field)")
        self._require(CMD_CONFIG_RECORD, struct.pack("<HHH", MAX_BYTES_PER_PACKET, delay_clocks, 0),
                      "CONFIG_RECORD")

    def reset_fpga(self) -> None:
        """Return the DCA1000 FPGA to its power-on state (stops any recording left running)."""
        self._require(CMD_RESET_FPGA, b"", "RESET_FPGA")

    def reset_radar(self) -> None:
        self._require(CMD_RESET_AR_DEV, b"", "RESET_AR_DEV")

    def start_record(self) -> None:
        self._require(CMD_START_RECORD, b"", "START_RECORD")

    def stop_record(self) -> None:
        self.command(CMD_STOP_RECORD)

    def start_fresh_record(self, data_sock: socket.socket) -> int:
        """Start a recording whose byte counter begins at 0: stop one left running by an
        interrupted session (cable pulled, process killed), drop its packets still queued in
        `data_sock`, then start. Without this the first packets carry the old session's byte
        offsets and every frame lands in the wrong place. Returns the stale packets dropped."""
        self.stop_record()
        dropped = 0
        timeout = data_sock.gettimeout()
        data_sock.settimeout(0.05)
        try:
            while True:
                data_sock.recv(2048)
                dropped += 1
        except (socket.timeout, BlockingIOError):
            pass
        finally:
            data_sock.settimeout(timeout)
        self.start_record()
        return dropped


def open_data_socket(buffer_bytes: int = 64 * 1024 * 1024) -> socket.socket:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, buffer_bytes)
    _bind(sock, DATA_PORT)
    return sock


def read_data_packet(sock: socket.socket, source_ip: str = DCA_IP) -> tuple[int, bytes] | None:
    """One raw-ADC packet -> (byte offset of its payload in the stream, payload), or None if the
    datagram must be ignored. Raises socket.timeout like recv.

    The data port is an open UDP port, so every datagram is checked before it can reach the
    signal chain (cybersecurity control, malformed-input robustness): it must come from the
    DCA1000's address, carry the 10-byte header and a non-empty payload of whole 16-bit samples
    no longer than the configured packet size."""
    packet, sender = sock.recvfrom(2048)
    payload = len(packet) - DATA_HEADER_SIZE
    if sender[0] != source_ip or payload <= 0 or payload > MAX_BYTES_PER_PACKET or payload % 2:
        return None
    return int.from_bytes(packet[4:DATA_HEADER_SIZE], "little"), packet[DATA_HEADER_SIZE:]


def receive_packets(sock: socket.socket, expected_bytes: int, duration_s: float,
                    idle_timeout_s: float = 2.0) -> dict[int, bytes]:
    """Collect data packets keyed by byte offset until enough bytes, timeout, or silence."""
    chunks: dict[int, bytes] = {}
    received = 0
    last_packet = None
    deadline = time.monotonic() + duration_s
    sock.settimeout(0.2)
    while time.monotonic() < deadline and received < expected_bytes:
        try:
            packet = read_data_packet(sock)
        except socket.timeout:
            if last_packet and time.monotonic() - last_packet > idle_timeout_s:
                break
            continue
        if packet is None:                                   # not from the DCA1000 or malformed
            continue
        last_packet = time.monotonic()
        offset, payload = packet
        if offset not in chunks:
            chunks[offset] = payload
            received += len(payload)
    return chunks


def assemble(chunks: dict[int, bytes]) -> tuple[bytes, int]:
    """Concatenate payloads by byte offset; gaps are zero-filled. Returns (data, missing bytes)."""
    if not chunks:
        return b"", 0
    total = max(offset + len(data) for offset, data in chunks.items())
    buf = bytearray(total)
    for offset, data in chunks.items():
        buf[offset:offset + len(data)] = data
    return bytes(buf), total - sum(len(d) for d in chunks.values())
