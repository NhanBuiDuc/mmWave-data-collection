"""One verification run: send a cfg with radarpipe's RadarCLI, read TI's frame headers on the data UART, write a report.

Folder verify/<YYYYmmdd_HHMMSS>_<cfg name>/:
    cfg_file.cfg        the cfg file as chosen, byte for byte
    commands_sent.cfg   what went to the radar (= config_used.cfg of a Recorder session with this cfg)
    cli_transcript.txt  every command and the firmware's reply to it, plus `version` and `queryDemoStatus`
    uart_data.bin       the raw bytes of the data UART (TI's format; TI's parser can read them too)
    frames.csv          frameNumber, timeCpuCycles, PC time of every packet
    report.txt          cfg numbers, TI-code comparison, measured frame rate, verdict
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import hashlib
from pathlib import Path
import shutil
import threading
import time

import serial

from radarpipe.config import RadarConfig, read_commands
from radarpipe.io.radar_cli import RadarCLI
from radarpipe.cfgverify import ti_reference, tiuart

ROOT = Path(__file__).resolve().parents[3]
STATS_GUI_MONITOR = "guiMonitor -1 0 0 0 0 0 1"      # only the stats/temperature TLVs on the data UART
TOLERANCE_PCT = 0.5                                  # chip-clock frame rate within this of the cfg = PASS
# Below this frame period the MMW Demo's processing chain (range/Doppler FFT, CFAR, AoA: interFrameProcessingTime
# 6.9-7.0 ms in the stats TLV for the v2 chirp) cannot keep up and the data UART stays silent. Measured 2026-12-14 on
# IWR6843AOP / demo 03.06.00.00: 10 ms -> 100.002 Hz with 2.4 ms margin, 7 ms and 5 ms -> no header at all.
DEMO_MIN_PERIOD_MS = 8.0


def describe(cfg: RadarConfig) -> list[str]:
    """What the cfg asks the radar for, computed from its numbers (no radar needed)."""
    chirps = cfg.chirps_per_frame
    active_us = chirps * (cfg.idle_time_us + cfg.ramp_end_us)
    window_us = cfg.num_samples / cfg.sample_rate_ksps * 1e3
    rate = 1e3 / cfg.frame_period_ms
    frame_line = next(c for c in cfg.commands if c.startswith("frameCfg"))
    first, last = frame_line.split()[1:3]
    return [
        f"frameCfg        {frame_line}",
        f"                chirps {first}..{last}"
        f" (TX {'/'.join(map(str, cfg.tx_per_chirp))}) x {cfg.num_loops} loops = {chirps} chirps per frame,"
        f" frames {'endless' if cfg.num_frames == 0 else cfg.num_frames}",
        f"frame period    {cfg.frame_period_ms:g} ms  ->  frame rate {rate:.3f} Hz",
        f"chirp           idle {cfg.idle_time_us:g} + ramp {cfg.ramp_end_us:g} = {cfg.idle_time_us + cfg.ramp_end_us:g} us;"
        f" ADC {cfg.adc_start_us:g} + {window_us:.1f} = {cfg.adc_start_us + window_us:.1f} us of the ramp",
        f"active frame    {chirps} x {cfg.idle_time_us + cfg.ramp_end_us:g} us = {active_us / 1e3:.3f} ms"
        f" of {cfg.frame_period_ms:g} ms ({active_us / 1e3 / cfg.frame_period_ms * 100:.1f} % duty)",
        f"ADC             {cfg.num_samples} samples at {cfg.sample_rate_ksps / 1e3:g} Msps, RX {cfg.rx_channels},"
        f" {'complex' if cfg.complex_output else 'real'}",
        f"LVDS data       {cfg.bytes_per_frame} bytes per frame x {rate:g} Hz = {cfg.bytes_per_frame * rate / 1e6:.3f} MB/s"
        f" (what Wireshark should see on UDP 4098 with the DCA1000)",
        f"range           {cfg.range_resolution_m * 100:.2f} cm per bin, {cfg.num_range_bins} bins,"
        f" slope {cfg.slope_mhz_per_us:g} MHz/us",
    ]


@dataclass
class Result:
    folder: Path | None = None
    firmware: str = ""
    transcript: list[tuple[str, str]] = field(default_factory=list)   # (command, firmware reply)
    cli_error: str = ""
    packets: list = field(default_factory=list)
    report: tiuart.RateReport | None = None
    verdict: str = ""
    stats: dict | None = None


def _commands(cfg_path: Path, stats_on: bool) -> list[str]:
    commands = ti_reference.radarpipe_commands(cfg_path)
    if stats_on:
        commands = [STATS_GUI_MONITOR if c.startswith("guiMonitor") else c for c in commands]
    return commands


def listen(data_port: str = "COM5", seconds: float = 4.0, stop: threading.Event | None = None) -> list[tiuart.Packet]:
    """Read the data UART for `seconds` and return the frame packets the firmware wrote. Sends nothing to the radar:
    what comes back is what the radar itself reports (frame number, chip clock, packet length)."""
    stop = stop or threading.Event()
    parser = tiuart.StreamParser()
    packets: list[tiuart.Packet] = []
    with serial.Serial(data_port, tiuart.DATA_BAUD, timeout=0.05) as data:
        data.reset_input_buffer()
        t_end = time.monotonic() + seconds
        while time.monotonic() < t_end and not stop.is_set():
            chunk = data.read(data.in_waiting or 1)
            if chunk:
                packets += parser.feed(chunk, time.perf_counter())
    return packets


def run(cfg_path: Path, cli_port: str = "COM4", data_port: str = "COM5", seconds: float = 20.0,
        stats_on: bool = False, leave_running: bool = True, out_root: Path = ROOT / "verify",
        log=print, on_packets=None, stop: threading.Event | None = None) -> Result:
    """Send the cfg through RadarCLI.send_config (the Recorder's code), then read the data UART for `seconds`."""
    cfg_path = Path(cfg_path)
    stop = stop or threading.Event()
    cfg = RadarConfig.from_commands(read_commands(cfg_path))
    commands = _commands(cfg_path, stats_on)
    res = Result(folder=out_root / f"{datetime.now():%Y%m%d_%H%M%S}_{cfg_path.stem}")
    parser = tiuart.StreamParser()
    raw = None
    try:
        with serial.Serial(data_port, tiuart.DATA_BAUD, timeout=0.05) as data, RadarCLI(cli_port) as cli:
            res.folder.mkdir(parents=True)                # only once both ports are open
            shutil.copyfile(cfg_path, res.folder / "cfg_file.cfg")
            (res.folder / "commands_sent.cfg").write_text("\n".join(commands) + "\n", encoding="utf-8")
            raw = (res.folder / "uart_data.bin").open("wb")
            log(f"CLI {cli_port} 115200, data {data_port} {tiuart.DATA_BAUD}")
            cli.port.write(b"\n")
            time.sleep(0.2)
            cli.flush_input()
            reply = cli.send("version", 1.5)
            res.transcript.append(("version", reply))
            res.firmware = next((ln.split(":", 1)[1].strip() for ln in reply.splitlines()
                                 if ln.lower().startswith("mmwave sdk version") or ln.startswith("Platform")), "")
            log("firmware: " + " | ".join(ln.strip() for ln in reply.splitlines() if ":" in ln))

            original_send = cli.send                         # record replies without changing the sending code

            def recording_send(command, timeout_s=0.35, until=()):
                answer = original_send(command, timeout_s, until)
                res.transcript.append((command, answer))
                log(f"> {command}\n  {' / '.join(x.strip() for x in answer.splitlines() if x.strip() and x.strip() != command)}")
                return answer

            cli.send = recording_send
            data.reset_input_buffer()
            try:
                cli.send_config(commands)                     # the Recorder's code path
            except Exception as exc:                          # noqa: BLE001  firmware refused a command
                res.cli_error = str(exc)
                log(f"FIRMWARE REFUSED: {exc}")
            cli.send = original_send
            if not res.cli_error:
                t_end = time.monotonic() + seconds
                last_push = 0.0
                while time.monotonic() < t_end and not stop.is_set():
                    chunk = data.read(data.in_waiting or 1)
                    if chunk:
                        raw.write(chunk)
                        now = time.perf_counter()
                        res.packets += parser.feed(chunk, now)
                    if on_packets and time.monotonic() - last_push > 0.5:
                        on_packets(list(res.packets))
                        last_push = time.monotonic()
                status = cli.send("queryDemoStatus", 0.5)
                res.transcript.append(("queryDemoStatus", status))
                if not leave_running:
                    res.transcript.append(("sensorStop", cli.send("sensorStop", 1.0)))
    finally:
        if raw:
            raw.close()
    if on_packets:
        on_packets(list(res.packets))
    res.report = tiuart.rate_report(res.packets)
    res.stats = next((p.stats for p in reversed(res.packets) if p.stats), None)
    expected = 1e3 / cfg.frame_period_ms
    if res.cli_error:
        res.verdict = "FAIL: the firmware refused the cfg (see the transcript)"
    elif res.report is None and cfg.frame_period_ms < DEMO_MIN_PERIOD_MS:
        res.verdict = (f"NO UART: the cfg was accepted (every command 'Done'), but the demo's on-chip processing takes "
                       f"~7 ms per frame and the frame period is {cfg.frame_period_ms:g} ms, so the firmware writes no "
                       f"frame headers on {data_port} (measured 2026-12-14: 10 ms works, 7 and 5 ms do not). The raw-ADC "
                       f"LVDS stream does not need that processing: check this rate on the DCA1000 data instead")
    elif res.report is None:
        res.verdict = (f"FAIL: no frame headers on {data_port} - wrong port, or the radar did not start "
                       f"({len(res.packets)} packets, {parser.dropped_bytes} bytes not understood)")
    else:
        diff = abs(res.report.chip_rate_hz - expected) / expected * 100
        res.verdict = (f"{'PASS' if diff <= TOLERANCE_PCT else 'FAIL'}: firmware clock {res.report.chip_rate_hz:.3f} Hz,"
                       f" cfg {expected:.3f} Hz ({diff:.3f} % apart, limit {TOLERANCE_PCT} %)")
    _write(res, cfg_path, cfg, commands, seconds, stats_on)
    log(res.verdict)
    return res


def _write(res: Result, cfg_path: Path, cfg: RadarConfig, commands, seconds, stats_on) -> None:
    with (res.folder / "cli_transcript.txt").open("w", encoding="utf-8") as f:
        for command, reply in res.transcript:
            f.write(f">>> {command}\n{reply.strip()}\n\n")
    with (res.folder / "frames.csv").open("w", encoding="utf-8") as f:
        f.write("frame_number,time_cpu_cycles,pc_time_s,total_len,num_tlvs\n")
        for p in res.packets:
            f.write(f"{p.frame_number},{p.time_cpu_cycles},{p.pc_time_s:.6f},{p.total_len},{p.num_tlvs}\n")
    config_sha = hashlib.sha256(("\n".join(cfg.capture_commands(0)) + "\n").encode("utf-8")).hexdigest()
    lines = [f"Config Verify  {datetime.now():%Y-%m-%d %H:%M:%S}",
             f"cfg file       {cfg_path}  sha256 {hashlib.sha256(cfg_path.read_bytes()).hexdigest()}",
             f"config_sha256  {config_sha}  (as in meta.json of a Recorder session)",
             f"sent           {len(commands)} commands through radarpipe.io.radar_cli.RadarCLI.send_config"
             + (f"; guiMonitor replaced by '{STATS_GUI_MONITOR}'" if stats_on else ""),
             f"measured       {seconds:g} s on the data UART", "", "== What the cfg asks for", *describe(cfg), ""]
    try:
        lines += ["== radarpipe vs TI's Industrial Visualizer code", *ti_reference.compare(cfg_path).lines(), ""]
    except (FileNotFoundError, LookupError) as exc:
        lines += ["== radarpipe vs TI code: not done - " + str(exc), ""]
    lines += ["== Firmware replies", *(f"{c:<34s} {' / '.join(x.strip() for x in r.splitlines() if x.strip() and x.strip() != c)}"
                                     for c, r in res.transcript), ""]
    lines += ["== Measured on the firmware's frame headers (data UART)"]
    lines += res.report.lines(1e3 / cfg.frame_period_ms) if res.report else ["no packets"]
    if res.stats:
        lines += ["", "== TI stats TLV (last frame)", *(f"{k:<32s} {v}" for k, v in res.stats.items())]
    lines += ["", "VERDICT  " + res.verdict]
    (res.folder / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
