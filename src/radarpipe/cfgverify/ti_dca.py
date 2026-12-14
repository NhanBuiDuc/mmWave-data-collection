"""Frame rate of the raw-ADC LVDS stream, captured by TI's own DCA1000 CLI (no radarpipe code on the data path).

TI tool: radar_toolbox .../tools/Adc_Data_Capture_Tool_DCA1000_CLI/DCA1000EVM_CLI_Control.exe (doc:
docs/ADC_data_capture_DCA1000_CLI.pdf). Sequence, as TI documents it:
    reset_ar_device  (TI resets the radar through the DCA1000)    fpga    record    start_record
then the cfg goes to the radar through radarpipe's RadarCLI (the Recorder's code), and TI's recorder stops by itself
after `durationToCapture_ms`. TI's log gives packets, losses and the duration; the files give the bytes.
    frames = bytes / bytes_per_frame of the cfg,  rate = frames / duration
Needs Windows Firewall to let DCA1000EVM_CLI_Record.exe receive UDP on the Private network (a block rule made by a
dismissed firewall prompt silently gives 0 packets).
Measured 2026-12-14, cfg v2: 98 220 304 bytes in 10 s = 1998.3 frames = 199.83 Hz (0 packets lost).
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import subprocess
import tempfile
import time

from radarpipe.config import RadarConfig, read_commands
from radarpipe.io.radar_cli import RadarCLI, boot_banner

TOOL_GLOB = "ti/radar_toolbox_*/tools/Adc_Data_Capture_Tool_DCA1000_CLI/DCA1000EVM_CLI_Control.exe"


def find_tool() -> Path | None:
    hits = sorted(Path("C:/").glob(TOOL_GLOB))
    return hits[-1] if hits else None


@dataclass
class DcaResult:
    bytes: int
    duration_s: float
    frames: float
    rate_hz: float
    expected_hz: float
    packets: int
    out_of_sequence: int
    zero_filled_packets: int
    log_text: str
    cfg_file: str = ""

    @property
    def ok(self) -> bool:
        return self.packets > 0 and abs(self.rate_hz - self.expected_hz) / self.expected_hz * 100 <= 0.5

    def lines(self) -> list[str]:
        return [f"cfg                       {self.cfg_file}",
                f"TI DCA1000 CLI captured   {self.bytes} bytes in {self.duration_s:g} s ({self.packets} packets,"
                f" {self.out_of_sequence} out of sequence, {self.zero_filled_packets} zero-filled)",
                f"frames                    {self.frames:.1f}  (bytes / bytes per frame of the cfg)",
                f"frame rate, LVDS stream   {self.rate_hz:.3f} Hz   cfg {self.expected_hz:.3f} Hz   "
                f"({(self.rate_hz - self.expected_hz) / self.expected_hz * 100:+.3f} %)"]


def _value(text: str, label: str) -> int:
    m = re.search(re.escape(label) + r"\s*-\s*(\d+)", text)
    return int(m.group(1)) if m else 0


MAX_TI_PATH = 95        # TI's CLI keeps only ~100 characters of a path (a 121-character one failed, 95 worked)


def _short_json() -> Path:
    """Where TI's CLI reads its json: a short path (TI cuts long ones), not in TI's own folder."""
    return Path(tempfile.gettempdir()) / "radarpipe_ti_dca.json"


def _tool(tool: Path, command: str, cfg_json: Path, log) -> str:
    """Run from TI's folder: the Control exe starts DCA1000EVM_CLI_Record.exe from the working directory."""
    out = subprocess.run([str(tool), command, str(cfg_json)], cwd=str(tool.parent), capture_output=True,
                         text=True, timeout=30).stdout.strip()
    log(f"TI {command}: {out}")
    if "Success" not in out:
        raise RuntimeError(f"TI DCA1000 CLI '{command}' failed: {out}")
    return out


def measure(cfg_path: Path, folder: Path, cli_port: str = "COM4", duration_s: float = 10.0,
            tool: Path | None = None, log=print) -> DcaResult:
    """Record `duration_s` with TI's tool while the radar runs `cfg_path` (sent by RadarCLI.send_config)."""
    tool = tool or find_tool()
    if tool is None:
        raise FileNotFoundError("TI DCA1000 CLI not found under C:/ti/radar_toolbox_*")
    cfg = RadarConfig.from_commands(read_commands(cfg_path))
    folder.mkdir(parents=True, exist_ok=True)
    if len(str(folder.resolve())) > MAX_TI_PATH:
        raise ValueError(f"folder path longer than {MAX_TI_PATH} characters, TI's DCA1000 CLI would cut it: {folder}")
    template = json.loads((tool.parent / "chirp_configs" / "datacard_config.json").read_text())
    dca = template["DCA1000Config"]
    dca.update(lvdsMode=2, dataFormatMode=3)                 # 2 LVDS lanes, 16-bit: what lvdsStreamCfg sends
    dca["captureConfig"].update(fileBasePath=str(folder.resolve()), filePrefix="ti_adc",
                                captureStopMode="duration", durationToCapture_ms=int(duration_s * 1000))
    (folder / "ti_dca1000_cli.json").write_text(json.dumps(template, indent=1), encoding="utf-8")   # kept as evidence
    cfg_json = _short_json()
    cfg_json.write_text(json.dumps(template, indent=1), encoding="utf-8")
    if len(str(cfg_json)) > MAX_TI_PATH:
        raise ValueError(f"temp path longer than {MAX_TI_PATH} characters for TI's DCA1000 CLI: {cfg_json}")

    with RadarCLI(cli_port) as cli:                          # TI resets the radar; we only watch its boot banner
        cli.flush_input()
        _tool(tool, "reset_ar_device", cfg_json, log)
        log(f"radar booted: {boot_banner(cli.read(5.0))}")
    for command in ("fpga", "record", "start_record"):
        _tool(tool, command, cfg_json, log)
    with RadarCLI(cli_port) as cli:
        cli.send_config(cfg.capture_commands(0))              # the Recorder's code path
    log("cfg sent (sensorStart Done); TI records ...")
    log_file = folder / "ti_adc_Raw_LogFile.csv"
    deadline = time.monotonic() + duration_s + 20
    text = ""
    while time.monotonic() < deadline:
        time.sleep(0.5)
        text = log_file.read_text(errors="replace") if log_file.exists() else ""
        if "Duration(sec)" in text:
            break
    else:
        subprocess.run([str(tool), "stop_record", str(cfg_json)], cwd=str(tool.parent), capture_output=True, timeout=30)
        raise TimeoutError("TI's recorder did not finish: no packets? (Windows Firewall blocking "
                           "DCA1000EVM_CLI_Record.exe on the Private network?)")
    total = sum(p.stat().st_size for p in folder.glob("ti_adc_Raw_*.bin"))
    frames = total / cfg.bytes_per_frame
    return DcaResult(bytes=total, duration_s=duration_s, frames=frames, rate_hz=frames / duration_s,
                     expected_hz=1e3 / cfg.frame_period_ms, packets=_value(text, "Number of received packets"),
                     out_of_sequence=_value(text, "Out of sequence count"),
                     zero_filled_packets=_value(text, "Number of zero filled packets"), log_text=text,
                     cfg_file=str(cfg_path))
