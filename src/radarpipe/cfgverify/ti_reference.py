"""Compare the bytes radarpipe writes to the radar CLI with the bytes TI's own tool writes for the same cfg file.

TI's code is not copied: UARTParser.sendCfg is read from TI's Industrial Visualizer on this PC
(radar_toolbox .../Applications_Visualizer/common/gui_parser.py) and run against a fake serial port, exactly as TI wrote
it (only time.sleep is skipped). The cfg goes in as TI's GUI reads it (gui_core.parseCfg: open(fname).readlines()).
radarpipe's side is RadarCLI.send_config with the commands the Recorder sends (RadarConfig.capture_commands(0)),
against a fake port that answers like the firmware ("<echo>\\nDone\\nmmwDemo:/>").
"""
from __future__ import annotations

import ast
import contextlib
from dataclasses import dataclass
import io
import logging
from pathlib import Path
import types

from radarpipe.config import RadarConfig, read_commands
from radarpipe.io.radar_cli import RadarCLI

TOOLBOX_GLOB = ("C:/ti/radar_toolbox_*/tools/visualizers/Applications_Visualizer/common/gui_parser.py",)


class _FakeRadarPort:
    """A serial port that answers like the MMW Demo: the echo of each line, then "Done" and the prompt.
    Records every byte written in `written`. Used with TI's sendCfg and with radarpipe's RadarCLI."""
    baudrate = 115200

    def __init__(self):
        self.written = bytearray()
        self._line = bytearray()
        self._reply = bytearray()

    def isOpen(self) -> bool:
        return True

    def write(self, data: bytes) -> int:
        self.written += data
        self._line += data
        while b"\n" in self._line:
            line, _, rest = bytes(self._line).partition(b"\n")
            self._line = bytearray(rest)
            command = line.strip().decode("ascii", "replace")
            self._reply += (f"{command}\r\nDone\r\nmmwDemo:/>" if command else "\r\nmmwDemo:/>").encode("ascii")
        return len(data)

    def flush(self) -> None:
        pass

    @property
    def in_waiting(self) -> int:
        return len(self._reply)

    def read(self, n: int = 1) -> bytes:
        chunk, self._reply = bytes(self._reply[:n]), self._reply[n:]
        return chunk

    def readline(self) -> bytes:
        end = self._reply.find(b"\n")
        end = len(self._reply) if end < 0 else end + 1
        return self.read(end)

    def reset_input_buffer(self) -> None:
        self._reply.clear()

    def close(self) -> None:
        pass


_FakeTIPort = _FakeRadarPort


def find_ti_parser() -> Path | None:
    for pattern in TOOLBOX_GLOB:
        hits = sorted(Path(pattern[:3]).glob(pattern[3:]))
        if hits:
            return hits[-1]
    return None


def ti_send_cfg_function(parser_path: Path):
    """UARTParser.sendCfg compiled from TI's source file (a function of (self, cfg))."""
    source = parser_path.read_text(encoding="utf-8", errors="replace")
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "UARTParser":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "sendCfg":
                    module = ast.Module(body=[item], type_ignores=[])
                    fake_time = types.SimpleNamespace(sleep=lambda s: None)
                    ns = {"time": fake_time, "log": logging.getLogger("ti_sendCfg"), "sys": __import__("sys")}
                    exec(compile(module, str(parser_path), "exec"), ns)   # static-ok: TI's own sendCfg, only the function node, run on a fake port
                    return ns["sendCfg"], ast.get_source_segment(source, item)
    raise LookupError(f"UARTParser.sendCfg not found in {parser_path}")


def ti_bytes(cfg_path: Path, parser_path: Path) -> bytes:
    send_cfg, _ = ti_send_cfg_function(parser_path)
    with open(cfg_path, "r") as f:                      # as TI's gui_core.parseCfg reads it
        cfg = f.readlines()
    me = types.SimpleNamespace(cliCom=_FakeTIPort(), isLowPowerDevice=False, comError=0)
    with contextlib.redirect_stdout(io.StringIO()):     # TI prints every acknowledgement
        send_cfg(me, cfg)
    return bytes(me.cliCom.written)


def radarpipe_commands(cfg_path: Path) -> list[str]:
    """What the Recorder sends for this cfg (config_used.cfg)."""
    return RadarConfig.from_commands(read_commands(cfg_path)).capture_commands(0)


def radarpipe_bytes(commands: list[str]) -> bytes:
    cli = RadarCLI.__new__(RadarCLI)
    cli.port = _FakeRadarPort()
    cli.send_config(commands)
    return bytes(cli.port.written)


@dataclass
class Comparison:
    ti_parser: Path
    ti_lines: list[str]
    rp_lines: list[str]
    identical_bytes: bool
    differences: list[tuple[int, str, str]]     # (line number, TI, radarpipe) where the tokens differ

    def lines(self) -> list[str]:
        out = [f"TI code      {self.ti_parser}",
               f"TI writes    {len(self.ti_lines)} lines, radarpipe writes {len(self.rp_lines)} lines"]
        if self.identical_bytes:
            out.append("RESULT       IDENTICAL: radarpipe writes byte for byte what TI's Industrial Visualizer writes")
        elif not self.differences:
            out.append("RESULT       SAME COMMANDS: only whitespace differs (the firmware splits on spaces)")
        else:
            out.append(f"RESULT       {len(self.differences)} line(s) differ:")
            for n, ti, rp in self.differences:
                out.append(f"  line {n:2d}  TI:        {ti or '(none)'}")
                out.append(f"           radarpipe: {rp or '(none)'}")
        return out


def compare(cfg_path: Path, parser_path: Path | None = None) -> Comparison:
    parser_path = parser_path or find_ti_parser()
    if parser_path is None:
        raise FileNotFoundError("TI radar_toolbox not found under C:/ti (Industrial Visualizer gui_parser.py)")
    ti = ti_bytes(cfg_path, parser_path)
    rp = radarpipe_bytes(radarpipe_commands(cfg_path))
    ti_lines = ti.decode("ascii", "replace").splitlines()
    rp_lines = rp.decode("ascii", "replace").splitlines()
    diffs = []
    for i in range(max(len(ti_lines), len(rp_lines))):
        a = ti_lines[i] if i < len(ti_lines) else ""
        b = rp_lines[i] if i < len(rp_lines) else ""
        if a.split() != b.split():
            diffs.append((i + 1, a.strip(), b.strip()))
    return Comparison(parser_path, ti_lines, rp_lines, ti == rp, diffs)
