"""What the PC sends to the radar CLI (COM4) and what the board answers, command by command.

The xWR68xx MMW Demo answers every command on the CLI UART:
    accepted                 "<echo>  Done  mmwDemo:/>"
    unknown command          "'<name>' is not recognized as a CLI command"
    wrong number of fields   "Error: Invalid usage of the CLI command  Error -1"
    values the chip refuses  checked when sensorStart programs the RF front end: "sensorStart ... Error -1"
Measured on IWR6843AOP / demo 03.06.00.00, 2026-12-14 (see NEGATIVE_TESTS): a frame period shorter than the chirps
(0.5 ms < 12 x 49 us) and a start frequency of 50 GHz are both accepted line by line ("Done") and refused by
sensorStart, so the board does read and check the numbers, it does not just echo them.
At 200 frames/s the demo's on-chip processing (~7 ms per frame) does not keep up and the CLI answers nothing after
sensorStart; that is not a refusal (the raw-ADC stream runs, see ti_dca).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time

from radarpipe.config import RadarConfig, read_commands
from radarpipe.io.radar_cli import RadarCLI, boot_banner

OK, UNKNOWN, ERROR, SILENT = "Done", "unknown command", "REFUSED", "no reply"


@dataclass
class Row:
    command: str
    sent: bytes                  # the exact bytes written to COM4
    reply: str                   # what the board wrote back (echo removed)
    status: str                  # OK / UNKNOWN / ERROR / SILENT
    ms: float                    # from write to the end of the reply
    note: str = ""


def classify(command: str, raw: str) -> tuple[str, str]:
    lines = [x.strip() for x in raw.replace("\r", "\n").splitlines() if x.strip()]
    lines = [x for x in lines if x != command and x != "mmwDemo:/>"]
    reply = " / ".join(lines)
    if not raw.strip():
        return SILENT, ""
    if "not recognized" in raw:
        return UNKNOWN, reply
    if "rror" in raw or "nvalid" in raw:
        return ERROR, reply
    if "Done" in raw:
        return OK, reply
    return OK if command in ("version", "help", "queryDemoStatus") else SILENT, reply


class Recorder:
    """Wraps RadarCLI.send so that send_config (the Recorder's code, unchanged) leaves a Row per command."""

    def __init__(self, cli: RadarCLI, on_row=None):
        self.cli, self.rows, self.on_row = cli, [], on_row
        self._send = cli.send
        cli.send = self._recording_send

    def _recording_send(self, command, timeout_s=0.35, until=()):
        t0 = time.perf_counter()
        raw = self._send(command, timeout_s, until)
        status, reply = classify(command, raw)
        row = Row(command, (command + "\n").encode("ascii"), reply, status, (time.perf_counter() - t0) * 1e3)
        self.rows.append(row)
        if self.on_row:
            self.on_row(row)
        return raw

    def close(self):
        self.cli.send = self._send


def _wake(cli: RadarCLI) -> None:
    cli.port.write(b"\n")
    time.sleep(0.2)
    cli.flush_input()


def send_cfg(cfg_path: Path, port: str = "COM4", on_row=None) -> tuple[list[Row], str]:
    """Send the cfg exactly as the Recorder does; returns the rows and the error that stopped it ('' if none)."""
    commands = RadarConfig.from_commands(read_commands(cfg_path)).capture_commands(0)
    return send_commands(commands, port, on_row)


def commands_from_text(text: str) -> list[str]:
    """The lines of a cfg text that go to the board (as read_commands: no blank lines, no '%' comments)."""
    return [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("%")]


def send_commands(commands: list[str], port: str = "COM4", on_row=None) -> tuple[list[Row], str]:
    """Send these lines with RadarCLI.send_config (stops at the first refused one). A radar that is running a fast config
    is too busy to answer the first sensorStop: then it is rebooted through the DCA1000 (as the Recorder does) and the
    config is sent again, so a new config can always replace the running one."""
    rows, error = _send_once(commands, port, on_row)
    if rows and rows[0].status == SILENT and rows[0].command == "sensorStop":
        reset = dca_reset(port)
        if reset is not None:
            try:
                reset()
            except Exception as exc:                 # noqa: BLE001  no DCA1000 / port busy
                return rows, f"the radar did not answer and could not be reset: {exc}"
            rows, error = _send_once(commands, port, on_row)
            if rows:
                rows[0].note = "the radar was busy (running a fast config): rebooted it through the DCA1000, then sent"
    return _note_busy(rows, commands), error


def _send_once(commands: list[str], port: str, on_row) -> tuple[list[Row], str]:
    with RadarCLI(port) as cli:
        _wake(cli)
        rec = Recorder(cli, on_row)
        error = ""
        try:
            cli.send_config(commands)
        except Exception as exc:                     # noqa: BLE001  the board refused a command
            error = str(exc)
        rec.close()
    return rec.rows, error


def _note_busy(rows: list[Row], commands: list[str]) -> list[Row]:
    if rows and rows[-1].command == "sensorStart" and rows[-1].status == OK:
        try:
            period = RadarConfig.from_commands(commands).frame_period_ms
        except (IndexError, KeyError, ValueError):
            period = 1e9
        if period < 8:
            rows[-1].note = (f"running at {1e3 / period:g} frames/s: from here on the board is too busy to answer "
                             "commands (its on-chip processing needs ~7 ms per frame); the ADC data keeps flowing")
    return rows


def send_one(command: str, port: str = "COM4") -> Row:
    with RadarCLI(port) as cli:
        _wake(cli)
        rec = Recorder(cli)
        if command == "sensorStart":
            cli.send(command, 5.0, until=("Done", "rror", "nvalid", "not recognized"))
        else:
            cli.send(command, 1.5 if command in ("version", "help", "queryDemoStatus") else 0.5)
        rec.close()
    return rec.rows[-1]


def read_board(port: str = "COM4") -> tuple[dict, list[Row]]:
    """`version` and `queryDemoStatus`: what the board says about itself. ({} if it does not answer)."""
    with RadarCLI(port) as cli:
        _wake(cli)
        rec = Recorder(cli)
        raw = cli.send("version", 1.5)
        info = {}
        for line in raw.replace("\r", "\n").splitlines():
            key, sep, value = line.partition(":")
            if sep and key.strip() and value.strip():
                info[key.strip()] = value.strip()
        status = cli.send("queryDemoStatus", 1.0)
        for line in status.replace("\r", "\n").splitlines():
            key, sep, value = line.partition(":")
            if sep and key.strip() and value.strip():
                info[key.strip()] = value.strip()
        rec.close()
    info = {k: v for k, v in info.items() if not k.startswith("mmwDemo")}     # the prompt "mmwDemo:/>"
    if "Sensor State" in info:                    # MmwDemo_SensorState, mmw_mss.h
        names = {"0": "init (not started)", "1": "opened", "2": "started (running)", "3": "stopped"}
        info["Sensor State"] = f"{info['Sensor State']} = {names.get(info['Sensor State'], '?')}"
    return info, rec.rows


# (name, how the cfg is changed, what the board should answer)
NEGATIVE_TESTS = [
    ("misspelled command", lambda c: ["profileCfgX 0 60"], UNKNOWN),
    ("a number missing", lambda c: ["frameCfg 0 2 4 0 5 1"], ERROR),
    ("frame of 0.5 ms, shorter than its chirps",
     lambda c: [("frameCfg 0 2 4 0 0.5 1 0" if x.startswith("frameCfg") else x) for x in c], ERROR),
    ("start frequency 50 GHz, outside the band",
     lambda c: [(x.replace("profileCfg 0 60 ", "profileCfg 0 50 ", 1) if x.startswith("profileCfg") else x)
                for x in c], ERROR),
]


def negative_tests(cfg_path: Path, port: str = "COM4", reset=None, on_row=None, log=print) -> list[tuple[str, Row, bool]]:
    """Send deliberately wrong commands/values; each must be refused. `reset()` reboots the radar between tests
    (a refused sensorStart leaves the demo in a half-configured state)."""
    base = RadarConfig.from_commands(read_commands(cfg_path)).capture_commands(0)
    out = []
    for name, change, expected in NEGATIVE_TESTS:
        if reset:
            reset()
        commands = change(base)
        log(f"--- try: {name}")
        with RadarCLI(port) as cli:
            _wake(cli)
            rec = Recorder(cli, on_row)
            for command in commands:
                if command == "sensorStart":
                    cli.send(command, 5.0, until=("Done", "rror", "nvalid", "not recognized"))
                else:
                    cli.send(command, 0.35)
            rec.close()
        last = next((r for r in reversed(rec.rows) if r.status != OK), rec.rows[-1])
        passed = last.status == expected
        last.note = f"test '{name}': {'refused, as it should be' if passed else 'NOT refused'}"
        out.append((name, last, passed))
    if reset:
        reset()
    return out


def dca_reset(port: str = "COM4"):
    """A reset() for negative_tests: reboot the radar through the DCA1000 (as the Recorder does). None without one."""
    try:
        from radarpipe.io.dca1000 import DCA1000
    except ImportError:
        return None

    def reset():
        with DCA1000() as dca, RadarCLI(port) as cli:
            cli.flush_input()
            dca.reset_radar()
            boot_banner(cli.read(5.0))
    return reset
