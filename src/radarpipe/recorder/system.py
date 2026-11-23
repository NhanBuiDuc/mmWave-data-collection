"""What Windows does to the radar stream, and the few switches that stop it.

The raw-ADC stream is 9.8 MB/s of UDP (200 frames/s; 4.9 MB/s with the cfg used until 2026-10-05, when
the numbers below were measured). Three things on this laptop have cut it:

* the Ethernet adapter back on the Public firewall profile after every re-plug (nothing arrives);
* a limiter that lets through 1 MiB of the stream per clock second and drops the rest (measured
  2026-10-05: 1 048 190, 1 039 394, 1 056 986 ... payload bytes in consecutive seconds, data only
  in the first 0.2 s of each second, one hole of 97 frames per second; the IP layer delivers every
  packet, the UDP socket gets a quarter, no UDP receive error is counted - so it is dropped by a
  filter between the two). The only such filter running was FBNetFilter, the driver of Lenovo
  Vantage "Network Boost", which was switched on with a list of four other programs. Stopping it
  is the fix this module offers; it had not yet been confirmed on the device when this was written;
* UDP receive offload (URO): ruled out, the loss was the same with it disabled.

Reading a state needs no rights. Changing one needs Administrator rights: `run_elevated` hands a
single command to Windows, which shows the UAC prompt - the operator decides there, every time.
Every function returns `CheckResult`s so the window shows them like the device check.
"""
from __future__ import annotations

import ctypes
import subprocess
import sys
import time

from radarpipe.io.diagnostics import FAIL, PASS, WARN, CheckResult, check_ethernet

ETHERNET_ALIAS = "Ethernet"                 # the adapter the DCA1000 is plugged into
BOOST_DRIVER = "FBNetFilter"                # Lenovo Vantage Network Boost (FBNetFlt.sys)
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
HIGH_PRIORITY_CLASS, PROCESS_POWER_THROTTLING = 0x80, 4


def _run(*command: str, timeout: float = 30.0) -> str:
    done = subprocess.run(list(command), capture_output=True, text=True, timeout=timeout, creationflags=NO_WINDOW)
    return done.stdout + done.stderr


def run_elevated(command: str, wait_s: float = 120.0) -> bool:
    """One PowerShell command as Administrator, behind the UAC prompt. False when the prompt was
    declined (or Windows could not start it); the caller reads the resulting state itself."""
    inner = command.replace("'", "''")
    done = subprocess.run(["powershell", "-NoProfile", "-Command",
                           "try { Start-Process powershell.exe -Verb RunAs -WindowStyle Hidden -Wait -ArgumentList "
                           f"'-NoProfile','-Command','{inner}'; exit 0 }} catch {{ exit 1 }}"],
                          capture_output=True, timeout=wait_s, creationflags=NO_WINDOW)
    return done.returncode == 0


def _switch(read, command: str, declined_hint: str, settled=lambda result: result.status == PASS) -> list[CheckResult]:
    """Read a state; when it is not PASS run `command` elevated and read it again, waiting up to
    15 s for Windows to get there (`settled` says when there is nothing more to wait for)."""
    result = read()
    if result.status != PASS:
        allowed = run_elevated(command)
        result = read()
        for _ in range(10 if allowed else 0):
            if settled(result):
                break
            time.sleep(1.5)
            result = read()
        if not allowed:
            result.hint = declined_hint
    return [result]


# ---------------------------------------------------------------------- Ethernet profile
def set_private(declined_hint: str = "") -> list[CheckResult]:
    """After every re-plug: Set-NetConnectionProfile -InterfaceAlias Ethernet -NetworkCategory Private."""
    return _switch(check_ethernet, f"Set-NetConnectionProfile -InterfaceAlias {ETHERNET_ALIAS} -NetworkCategory Private",
                   declined_hint)


# ---------------------------------------------------------------------- UDP receive offload
def uro_check() -> CheckResult:
    text = _run("netsh", "int", "udp", "show", "global")
    line = next((x for x in text.splitlines() if "Receive Offload" in x), "")
    if not line:
        return CheckResult("UDP receive offload", PASS, "not present on this Windows")
    off = "disabled" in line.lower()
    return CheckResult("UDP receive offload", PASS if off else WARN, "disabled" if off else "enabled",
                       "" if off else "A suspect for lost radar packets, not proven: it can be switched off.")


def disable_uro(declined_hint: str = "") -> list[CheckResult]:
    """netsh int udp set global uro=disabled (undo: uro=enabled)."""
    return _switch(uro_check, "netsh int udp set global uro=disabled", declined_hint)


# ---------------------------------------------------------------------- Lenovo Network Boost
def boost_check(running_hint: str = "", later_hint: str = "") -> CheckResult:
    """The Lenovo Network Boost filter driver. It limits programs that are not on the Network
    Boost list (this one is not) to 1 MiB per second. Confirmed 2026-10-05: with Network Boost
    switched off a session lost no frame, with it on about half.

    PASS only when the driver cannot come back: Lenovo Vantage switches Network Boost on again by
    itself, and its component only opens and starts the existing service (OpenService,
    StartService - it neither creates nor reconfigures it), so a service whose start type is
    'disabled' stays off whatever the switch in Lenovo Vantage says."""
    name = "Lenovo Network Boost"
    state, config = _run("sc.exe", "query", BOOST_DRIVER), _run("sc.exe", "qc", BOOST_DRIVER)
    if "STATE" not in state:
        return CheckResult(name, PASS, "not installed on this PC")
    disabled = "DISABLED" in config
    if "RUNNING" in state:
        return CheckResult(name, WARN, f"filter driver {BOOST_DRIVER} is running"
                           + (" (disabled: it will not load after the next restart of Windows)" if disabled else ""),
                           running_hint)
    if not disabled:
        return CheckResult(name, WARN, "off now, but Lenovo Vantage can start it again by itself", later_hint)
    return CheckResult(name, PASS, "disabled for good" + (" (unloads completely at the next restart of Windows)"
                                                          if "STOP_PENDING" in state else ""))


def stop_boost(running_hint: str = "", declined_hint: str = "") -> list[CheckResult]:
    """Switch the filter driver off for good: start type 'disabled', then stop it
    (undo: sc config FBNetFilter start= demand). FAIL when it could not even be disabled; WARN
    when it is disabled but still loaded because Lenovo Vantage holds it open."""
    results = _switch(lambda: boost_check(running_hint),
                      f"sc.exe config {BOOST_DRIVER} start= disabled; sc.exe stop {BOOST_DRIVER}", declined_hint,
                      settled=lambda result: "disabled" in result.detail)
    if results[0].status != PASS and "disabled" not in results[0].detail:
        results[0].status = FAIL
    return results


# ---------------------------------------------------------------------- this process
def boost_process() -> str:
    """What a normal user may give this program while it records: HIGH priority class, no Windows
    power throttling (a window in the background is otherwise slowed down), 1 ms timer. Returns
    what was set, for the log."""
    if sys.platform != "win32":
        return ""
    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
    kernel.SetProcessInformation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong]
    handle = kernel.GetCurrentProcess()
    done = []
    if kernel.SetPriorityClass(handle, HIGH_PRIORITY_CLASS):
        done.append("high priority")
    state = (ctypes.c_ulong * 3)(1, 1, 0)        # version 1, control EXECUTION_SPEED, state 0 = never throttle
    if kernel.SetProcessInformation(handle, PROCESS_POWER_THROTTLING, ctypes.byref(state), ctypes.sizeof(state)):
        done.append("no power throttling")
    if ctypes.windll.winmm.timeBeginPeriod(1) == 0:
        done.append("1 ms timer")
    return ", ".join(done)
