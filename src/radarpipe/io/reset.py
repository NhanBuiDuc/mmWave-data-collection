"""Bring radar + DCA1000 back to a clean state without Administrator rights.

Steps (each returns a CheckResult, nothing prints):
  1. stop processes that hold the ports: mmWave Studio, DCA1000 CLI tools, UniFlash / DSLite,
     other `radarpipe live|record` runs
  2. make sure the radar COM ports can be opened
  3. network: report what an Administrator must fix (IP, Private profile) -> scripts/reset_admin.ps1
  4. DCA1000: FPGA reset, stop a stale recording, reconfigure
  5. radar: reset through the 60-pin cable, read the firmware banner, sensorStop

Changing network profiles, firewall rules or USB devices needs Administrator rights and is left
to scripts/reset_admin.ps1, which the user runs (it asks for UAC itself).
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import time

import serial

from radarpipe.io.dca1000 import DCA1000, DCA1000Error
from radarpipe.io.diagnostics import FAIL, PASS, WARN, CheckResult, _powershell_json, check_ethernet, check_usb
from radarpipe.io.radar_cli import RadarCLI, boot_banner

# executables that keep the COM ports or UDP 4096/4098 open
BLOCKING = ("mmWaveStudio", "DCA1000EVM_CLI_Control", "DCA1000EVM_CLI_Record", "RtttNetClientController",
            "uniflash", "dslite", "DebugServer")


def stop_blockers() -> CheckResult:
    """Terminate processes that hold the radar ports (never this process)."""
    me = os.getpid()
    rows = _powershell_json(
        "Get-CimInstance Win32_Process | Select-Object ProcessId, Name, CommandLine")
    victims = []
    for r in rows:
        name, cmd, pid = r.get("Name") or "", r.get("CommandLine") or "", int(r["ProcessId"])
        if pid == me:
            continue
        blocking = any(b.lower() in name.lower() for b in BLOCKING)
        other_capture = "radarpipe" in cmd and any(f" {c}" in cmd for c in ("live", "record")) \
            and "--replay" not in cmd
        if blocking or other_capture:
            victims.append((pid, name))
    for pid, _ in victims:
        subprocess.run(["taskkill", "/PID", str(pid), "/F", "/T"], capture_output=True)
    if victims:
        time.sleep(1.0)                                   # let Windows release the handles
        return CheckResult("Stop blocking processes", PASS, "stopped " + ", ".join(f"{n} ({p})" for p, n in victims))
    return CheckResult("Stop blocking processes", PASS, "none running")


def ports_free(ports: list[str]) -> CheckResult:
    busy = []
    for port in ports:
        try:
            serial.Serial(port, 115200, timeout=0.1).close()
        except serial.SerialException as exc:
            busy.append(f"{port}: {exc}")
    if busy:
        return CheckResult("Radar COM ports", FAIL, "; ".join(busy),
                           "Unplug/replug the radar USB, or run scripts\\reset_admin.ps1 (restarts the USB device).")
    return CheckResult("Radar COM ports", PASS, f"{', '.join(ports)} free")


def reset_hardware(cli_port: str, boot_wait_s: float = 4.0) -> list[CheckResult]:
    """DCA1000 FPGA reset + reconfigure, then radar reset through the 60-pin cable."""
    out = []
    try:
        dca = DCA1000()
    except OSError as exc:
        return [CheckResult("DCA1000 reset", FAIL, f"cannot bind UDP 4096: {exc}",
                            "Another program uses the DCA1000 ports; run reset again after closing it.")]
    with dca:
        if not dca.is_alive():
            return [CheckResult("DCA1000 reset", FAIL, "no reply from 192.168.33.180",
                                "Network/firewall: run scripts\\reset_admin.ps1 (Private profile + UDP rule).")]
        dca.stop_record()                                 # harmless if nothing was recording
        try:
            dca.reset_fpga()
            time.sleep(1.0)
            dca.configure()
            out.append(CheckResult("DCA1000 reset", PASS, f"FPGA reset, FPGA {dca.fpga_version()}"))
        except DCA1000Error as exc:
            return [CheckResult("DCA1000 reset", FAIL, str(exc), "Power-cycle the DCA1000 (5 V jack).")]
        with RadarCLI(cli_port) as cli:
            cli.flush_input()
            dca.reset_radar()
            banner = boot_banner(cli.read(boot_wait_s))
            reply = cli.send("sensorStop", 0.5)
        if not banner:
            out.append(CheckResult("Radar reset", FAIL, "no boot banner after the 60-pin reset",
                                   "EVM switches S1.1/S1.3/S1.4/S2.1/S3 must be OFF; press the EVM reset button."))
        elif "MMW Demo" not in banner:
            out.append(CheckResult("Radar reset", WARN, f"booted {banner}",
                                   "No raw-ADC streaming in this firmware: flash xwr68xx_mmw_demo.bin."))
        else:
            out.append(CheckResult("Radar reset", PASS, f"{banner}; CLI answers ({reply.strip()[:20]!r})"))
    return out


ADMIN_SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "reset_admin.ps1"


def run_admin_script(wait_s: float = 120.0) -> CheckResult:
    """Launch scripts/reset_admin.ps1 elevated. Windows shows the UAC prompt; the user decides.
    Then wait until the Ethernet profile is no longer Public."""
    subprocess.run(["powershell", "-NoProfile", "-Command",
                    f"Start-Process powershell.exe -Verb RunAs -ArgumentList "
                    f"'-NoProfile','-ExecutionPolicy','Bypass','-File','\"{ADMIN_SCRIPT}\"'"],
                   capture_output=True, timeout=60)
    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline:
        net = check_ethernet()
        if net.status == PASS:
            return CheckResult("Admin fix (UAC)", PASS, "network profile fixed by reset_admin.ps1")
        time.sleep(2.0)
    return CheckResult("Admin fix (UAC)", FAIL, f"profile still Public after {wait_s:.0f} s",
                       "The UAC prompt was declined or is hidden behind other windows.")


def run_reset(admin: bool = False) -> list[CheckResult]:
    results = [stop_blockers()]
    usb, cli_port = check_usb()
    results += usb
    ports = [p for p in (cli_port,) if p]
    results.append(ports_free(ports) if ports else CheckResult("Radar COM ports", FAIL, "radar not enumerated"))
    net = check_ethernet()
    if net.status == FAIL and admin:
        results.append(run_admin_script())
        net = check_ethernet()
    if net.status == FAIL:
        net.hint = (net.hint + " | or run: powershell -ExecutionPolicy Bypass -File scripts\\reset_admin.ps1").strip(" |")
    results.append(net)
    ports_ok = any(r.name == "Radar COM ports" and r.status == PASS for r in results)
    if cli_port and ports_ok and net.status == PASS:
        results += reset_hardware(cli_port)
    else:
        results.append(CheckResult("Hardware reset", WARN, "skipped until the steps above pass"))
    return results
