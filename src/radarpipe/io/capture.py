"""Record raw ADC from IWR6843AOP through DCA1000, without mmWave Studio.

Sequence (all verified on the bench, 2026-09-28):
  1. DCA1000: raw mode, 2 LVDS lanes, Ethernet stream, 16-bit.
  2. DCA1000 resets the radar through the 60-pin cable; the boot banner names the firmware.
  3. DCA1000 START_RECORD, then the .cfg (with lvdsStreamCfg -1 0 1 0) goes to the CLI.
  4. UDP packets are collected until all frames arrived; sensorStop + STOP_RECORD.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time

from radarpipe.config import RadarConfig
from radarpipe.io.dca1000 import DCA1000, assemble, open_data_socket, receive_packets
from radarpipe.io.radar_cli import RadarCLI, RadarCLIError, boot_banner
from radarpipe.io.recording import Recording


@dataclass
class CaptureOptions:
    cli_port: str = "COM4"
    packet_delay_us: int = 25
    boot_wait_s: float = 3.0


BOOT_ATTEMPTS = 2


def start_stream(dca: DCA1000, cli: RadarCLI, data_sock, commands: list[str], options: "CaptureOptions",
                 log=print) -> str:
    """Bring the radar up and start raw-ADC streaming; returns the firmware banner.

    The one sequence used by `record` and the live source: configure the DCA1000, reset the
    radar through it, wait for the demo's boot banner, start a recording whose byte counter
    begins at 0, then send the radar configuration (which ends with sensorStart)."""
    dca.configure(lvds_lanes=2, packet_delay_us=options.packet_delay_us)
    firmware = None
    for attempt in range(BOOT_ATTEMPTS):                 # the demo occasionally misses a reset pulse
        cli.flush_input()
        dca.reset_radar()
        firmware = boot_banner(cli.read(options.boot_wait_s))
        if firmware:
            break
        log(f"no boot banner after reset (attempt {attempt + 1} of {BOOT_ATTEMPTS})")
    if not firmware:
        raise RadarCLIError("radar did not boot after reset (all EVM switches OFF?)")
    log(f"Radar firmware: {firmware}")
    stale = dca.start_fresh_record(data_sock)
    if stale:
        log(f"Dropped {stale} packets of an earlier, interrupted recording")
    cli.send_config(commands)
    return firmware


def record(config: RadarConfig, frames: int, out_root: Path,
           options: CaptureOptions | None = None, log=print) -> Recording:
    """Capture `frames` frames with `config` and write a Recording under out_root."""
    if frames <= 0:
        raise ValueError("frames must be > 0 (infinite capture is not supported)")
    options = options or CaptureOptions()
    commands = config.capture_commands(frames)
    expected = config.bytes_per_frame * frames
    log(f"Config: {config.summary()}")
    log(f"Capturing {frames} frames = {expected / 1e6:.1f} MB, "
        f"{frames / config.frame_rate_hz:.1f} s")

    data_sock = open_data_socket()
    recording_started = False
    try:                                                 # the next capture of this process needs the port again
        with DCA1000() as dca, RadarCLI(options.cli_port) as cli:
            try:
                recording_started = True                 # stop_record is harmless if it never started
                firmware = start_stream(dca, cli, data_sock, commands, options, log)
                log("sensorStart OK, receiving...")
                started = time.monotonic()
                chunks = receive_packets(data_sock, expected, frames / config.frame_rate_hz + 5.0)
                elapsed = time.monotonic() - started
            finally:
                cli.send("sensorStop", 0.5)
                if recording_started:
                    dca.stop_record()
    finally:
        data_sock.close()

    data, missing = assemble(chunks)
    stats = {"packets": len(chunks), "bytes_missing": missing, "frames_requested": frames,
             "firmware": firmware, "receive_time_s": round(elapsed, 2),
             "packet_delay_us": options.packet_delay_us}
    rec = Recording.create(out_root, config, commands, data, stats)
    log(f"Saved {rec.path}: {len(chunks)} packets, {len(data) / 1e6:.2f} MB, "
        f"{missing} bytes missing, {rec.meta['frames_complete']}/{frames} frames")
    return rec
