"""Connection checks: USB, radar CLI, Ethernet, DCA1000, and the 60-pin control path.

Each check returns a CheckResult; nothing here prints, so checks can be reused by a GUI or tests.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import subprocess

from radarpipe.io.dca1000 import DCA1000, DCA_IP, PC_IP
from radarpipe.io.radar_cli import RadarCLI, boot_banner

PASS, WARN, FAIL = "PASS", "WARN", "FAIL"


@dataclass
class CheckResult:
    name: str
    status: str
    detail: str
    hint: str = ""


def _powershell_json(command: str) -> list[dict]:
    """Objects of one PowerShell pipeline (`command`) as dicts; [] when it printed nothing.

    PowerShell writes text to a pipe in the console's code page (437, 1252 ...), which Python cannot
    decode under `-X utf8` once a name holds a non-ASCII character (a Vietnamese file name in a command
    line). So the JSON leaves PowerShell as UTF-8 bytes on its raw output stream - the code page of the
    console is not changed - and is decoded here; a byte that still is not UTF-8 becomes U+FFFD."""
    script = (f"$json = {command} | ConvertTo-Json -Depth 3; $bytes = [System.Text.Encoding]::UTF8.GetBytes([string]$json); "
              "$out = [Console]::OpenStandardOutput(); $out.Write($bytes, 0, $bytes.Length); $out.Flush()")
    proc = subprocess.run(["powershell", "-NoProfile", "-Command", script], capture_output=True, timeout=30)
    text = (proc.stdout or b"").decode("utf-8-sig", errors="replace").strip()
    if not text:
        return []
    data = json.loads(text)
    return data if isinstance(data, list) else [data]


def check_usb() -> tuple[list[CheckResult], str | None]:
    """DCA1000 FTDI channels A-D and the radar CP2105 ports; returns the CLI (Enhanced) port."""
    devices = _powershell_json(
        "Get-PnpDevice -PresentOnly | Where-Object { $_.FriendlyName -match "
        "'AR-DevPack-EVM-012|CP2105|Unknown USB Device' } | Select-Object FriendlyName, Status")
    results = []
    channels = [d for d in devices if d["FriendlyName"].startswith("AR-DevPack-EVM-012 ")
                and "(COM" not in d["FriendlyName"]]
    bad = [d["FriendlyName"] for d in channels if d["Status"] != "OK"]
    if len(channels) == 4 and not bad:
        results.append(CheckResult("USB DCA1000", PASS, "FTDI channels A-D OK"))
    else:
        # radarpipe drives the DCA1000 over Ethernet; the FTDI channels only matter for mmWave Studio,
        # so a missing / failed channel is a warning, not a reason to refuse a capture
        results.append(CheckResult("USB DCA1000", WARN, f"{len(channels)}/4 channels, errors: {bad}",
                                   "Not used by radarpipe (Ethernet control). For mmWave Studio: use the "
                                   "RADAR_FTDI port (not FPGA_JTAG), replug or try another cable/port."))

    cli_port, ports = None, {}
    for d in devices:
        name = d["FriendlyName"]
        if "CP2105" in name and "(COM" in name:
            ports["Enhanced" if "Enhanced" in name else "Standard"] = name[name.rindex("(") + 1:-1]
    if "Enhanced" in ports:
        cli_port = ports["Enhanced"]
        results.append(CheckResult("USB radar", PASS, f"CLI {cli_port}, data {ports.get('Standard', '?')}"))
    else:
        results.append(CheckResult("USB radar", FAIL, "no CP2105 Enhanced COM port",
                                   "Connect micro-USB J5 on the EVM; install the CP210x driver."))
    return results, cli_port


def check_radar_cli(port: str | None) -> CheckResult:
    if not port:
        return CheckResult("Radar CLI", FAIL, "no CLI port")
    try:
        with RadarCLI(port) as cli:
            info = cli.version()
    except Exception as exc:  # serial errors: port busy, missing
        return CheckResult("Radar CLI", FAIL, f"cannot open {port}: {exc}",
                           "Close mmWave Studio / UniFlash / other scripts using the port.")
    if info:
        return CheckResult("Radar CLI", PASS,
                           f"SDK {info.get('mmWave SDK Version', '?')}, {info.get('Device Info', '?')}")
    return CheckResult("Radar CLI", WARN, f"{port} open but no reply",
                       "Normal in flashing/development mode. Run with --reset-test to reboot the radar.")


def check_ethernet() -> CheckResult:
    rows = _powershell_json(
        f"Get-NetIPAddress -AddressFamily IPv4 -IPAddress {PC_IP} -ErrorAction SilentlyContinue | "
        "ForEach-Object { $a = Get-NetAdapter -InterfaceIndex $_.InterfaceIndex; "
        "$p = Get-NetConnectionProfile -InterfaceIndex $_.InterfaceIndex -ErrorAction SilentlyContinue; "
        "[pscustomobject]@{Alias=$a.Name; Status=$a.Status; Speed=$a.LinkSpeed; Category=\"$($p.NetworkCategory)\"} }")
    if not rows:
        return CheckResult("Ethernet", FAIL, f"no adapter has {PC_IP}",
                           f"Admin: New-NetIPAddress -InterfaceAlias Ethernet -IPAddress {PC_IP} -PrefixLength 24")
    nic = rows[0]
    detail = f"{nic['Alias']} {nic['Status']} {nic['Speed']}, network {nic['Category'] or '?'}"
    if nic["Status"] != "Up":
        return CheckResult("Ethernet", FAIL, detail, "No link: check J6 cable, SW3 and 5 V power of the DCA1000.")
    if nic["Category"] == "Public":
        return CheckResult("Ethernet", FAIL, detail,
                           "Public profile blocks DCA1000 replies. Admin: "
                           f"Set-NetConnectionProfile -InterfaceAlias {nic['Alias']} -NetworkCategory Private")
    return CheckResult("Ethernet", PASS, detail)


def check_dca1000(reset_test: bool = False, cli_port: str | None = None) -> list[CheckResult]:
    try:
        dca = DCA1000()
    except OSError as exc:
        return [CheckResult("DCA1000", FAIL, f"cannot bind UDP 4096: {exc}",
                            "Close mmWave Studio / DCA1000 CLI tools.")]
    with dca:
        if not dca.is_alive():
            return [CheckResult("DCA1000", FAIL, f"no reply from {DCA_IP}",
                                "Firewall: allow UDP from 192.168.33.180 to ports 4096/4098 and use a "
                                "Private network profile; DCA1000 SW2.5 = SW_CONFIG.")]
        version = dca.fpga_version()
        results = [CheckResult("DCA1000", PASS if version and not version.playback else WARN,
                               f"alive, FPGA {version}")]
        if reset_test:
            results.append(_reset_test(dca, cli_port))
        return results


def _reset_test(dca: DCA1000, cli_port: str | None) -> CheckResult:
    """DCA1000 resets the radar via MCU_RSTn on the 60-pin cable; the demo prints its banner."""
    name = "60-pin cable (reset)"
    if not cli_port:
        return CheckResult(name, FAIL, "no CLI port to observe the reboot")
    with RadarCLI(cli_port) as cli:
        cli.flush_input()
        dca.reset_radar()
        banner = boot_banner(cli.read(4.0))
    if not banner:
        return CheckResult(name, WARN, "no boot banner after reset",
                           "Radar must be in functional mode (EVM S1.3/S1.4/S3 OFF).")
    if "MMW Demo" not in banner:
        return CheckResult(name, WARN, f"cable OK, firmware: {banner}",
                           "This firmware has no lvdsStreamCfg; flash xwr68xx_mmw_demo.bin for raw ADC.")
    return CheckResult(name, PASS, f"radar rebooted by DCA1000, firmware: {banner}")


def run_all(reset_test: bool = False) -> list[CheckResult]:
    usb, cli_port = check_usb()
    return [*usb, check_radar_cli(cli_port), check_ethernet(),
            *check_dca1000(reset_test=reset_test, cli_port=cli_port)]
