"""CLI UART of the TI mmWave SDK out-of-box demo (CP2105 Enhanced COM port, 115200 baud)."""
from __future__ import annotations

import time

import serial


START_TIMEOUT_S = 5.0                                         # sensorStart normally answers within 0.2 s
START_ANSWERS = ("Done", "rror", "nvalid", "not recognized")  # what ends the reply to sensorStart


class RadarCLIError(RuntimeError):
    pass


class RadarCLI:
    """Line-oriented access to the demo CLI. Use as a context manager."""

    def __init__(self, port: str = "COM4", baud: int = 115200):
        self.port = serial.Serial(port, baud, timeout=0.1, xonxoff=False, rtscts=False, dsrdtr=False)

    def __enter__(self) -> "RadarCLI":
        return self

    def __exit__(self, *exc) -> None:
        self.port.close()

    def read(self, timeout_s: float, idle_s: float = 0.05, until: tuple[str, ...] = ()) -> str:
        """Read until timeout, or until the reply has been idle for idle_s after data arrived.
        With `until`, a pause does not end the read: only one of these texts (or the timeout) does."""
        deadline = time.monotonic() + timeout_s
        reply = bytearray()
        idle_deadline = None
        while time.monotonic() < deadline:
            chunk = self.port.read(self.port.in_waiting or 1)
            if chunk:
                reply.extend(chunk)
                idle_deadline = time.monotonic() + idle_s
            elif reply and time.monotonic() >= idle_deadline \
                    and (not until or any(text.encode("ascii") in reply for text in until)):
                break
        return reply.decode("utf-8", errors="replace")

    def flush_input(self) -> None:
        self.port.reset_input_buffer()

    def send(self, command: str, timeout_s: float = 0.35, until: tuple[str, ...] = ()) -> str:
        self.port.write((command + "\n").encode("ascii"))
        self.port.flush()
        return self.read(timeout_s, until=until)

    def send_config(self, commands: list[str]) -> None:
        """Send a configuration; stop at the first command the firmware rejects.

        sensorStart answers in two parts: the echo at once, then "Done" after the RF calibration
        (measured 2026-10-05: echo at 2 ms, "Init Calibration Status" at 104 ms, "Done" at 124 ms).
        A read that stops at the first 50 ms pause sees only the echo and reports a start that
        in fact succeeded, so this one command waits for its final word."""
        self.flush_input()
        for command in commands:
            reply = self.send(command, START_TIMEOUT_S, until=START_ANSWERS) if command == "sensorStart" \
                else self.send(command, 0.35)
            if "not recognized" in reply:
                hint = (" The firmware cannot stream ADC over LVDS; flash xwr68xx_mmw_demo.bin."
                        if command.startswith("lvdsStreamCfg") else "")
                raise RadarCLIError(f"firmware does not know {command!r}.{hint}")
            if "error" in reply.lower() or "invalid" in reply.lower():
                raise RadarCLIError(f"{command!r} failed:\n{reply.strip()}")
            if not reply:
                raise RadarCLIError(f"no reply to {command!r} (wrong port or radar not in functional mode)")
            if command == "sensorStart" and "Done" not in reply:
                raise RadarCLIError(f"sensorStart did not complete:\n{reply.strip()}")

    def version(self) -> dict[str, str]:
        """Parse the `version` command output into key/value pairs (empty if no demo is running)."""
        self.flush_input()
        self.port.write(b"\n")
        time.sleep(0.3)
        text = self.send("version", 2.0)
        info = {}
        for line in text.splitlines():
            key, sep, value = line.partition(":")
            if sep:
                info[key.strip()] = value.strip()
        return info


def boot_banner(text: str) -> str | None:
    """Firmware name printed at boot, e.g. 'xWR68xx MMW Demo 03.06.00.00'."""
    lines = [line.strip() for line in text.splitlines() if line.strip() and "*" not in line]
    return lines[0] if lines else None
