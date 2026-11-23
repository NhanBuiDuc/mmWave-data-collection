"""Bluetooth link to one Polar H10 for its HEART RATE only: find it, listen to the Heart Rate Measurement packets
(heart rate, electrode contact, RR intervals), hand every packet on with the PC clock of its arrival, come back when the
link drops. No ECG and no acceleration are asked for.

Adapted on 2026-10-14 from H10Polar/h10 (discovery.py, session.py, collector.py). Kept: the search (the address used
last, else a scan scored by the Heart Rate service and the name; 'Polar mobile ...' is the phone app, not a sensor),
the watchdog (connected but nothing arrives: reconnect) and the reconnection with a growing pause. Left out: the PMD
streams (ECG, acceleration) and everything that served them. Changed: nothing is printed, decoded or written here; a
packet is handed on as it came, stamped with radarpipe.timebase.now() as the first thing its callback does; messages
go to `on_event`; the link ends when asked.

bleak is imported when the link runs, so everything else of radarpipe.h10 works without it.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
from pathlib import Path
import time

from radarpipe.h10.constants import (BATTERY_LEVEL_UUID, DEVICE_INFO_UUIDS, DEVICE_NAME_KEYWORD, HR_MEASUREMENT_UUID,
                                     HR_SERVICE_UUID)
from radarpipe.timebase import now

DEFAULT_CACHE = Path.home() / ".h10_device.json"         # the file H10Polar keeps: the strap that worked last
BLUETOOTH_HINT = "Bluetooth is off or this PC has no adapter: turn Bluetooth on (Windows: Settings > Bluetooth & devices)"


@dataclass
class LinkOptions:
    address: str | None = None       # BLE address; None: the one that worked last, else a scan
    name: str = DEVICE_NAME_KEYWORD
    pair: bool = False               # bond when connecting (the Heart Rate service does not need it)
    cache: Path | None = DEFAULT_CACHE
    scan_timeout: float = 10.0
    connect_timeout: float = 20.0
    retry_delay: float = 3.0
    max_retry_delay: float = 30.0
    stale_timeout: float = 10.0      # connected but no packet for this long: reconnect
    battery_interval: float = 300.0


def bluetooth_unavailable(exc: BaseException) -> bool:
    text = str(exc).lower()
    return (type(exc).__name__ == "BleakBluetoothNotAvailableError" or "bluetooth adapter" in text
            or "no bluetooth" in text or "not available" in text or "not powered" in text)


class H10Link:
    """`await run(stop)` until `stop` is set. on_packet("hr", data, pc_perf_s) for every Heart Rate packet;
    on_event(kind, detail) for everything else. `state` and `device` say where it stands. `client_class` and `find`
    replace bleak in tests."""

    def __init__(self, options: LinkOptions, on_packet, on_event, client_class=None, find=None):
        self.options, self.on_packet, self.on_event = options, on_packet, on_event
        self._client_class, self._find_device = client_class, find or self._find
        self.state, self.device = "off", {}
        self._known, self._blacklist, self._quick_fails = options.address or self._cached(), set(), 0
        self._need_pair = options.pair
        self._disconnected: asyncio.Event | None = None
        self._packets, self._last_data = 0, 0.0

    # ------------------------------------------------------------------ the strap that worked last
    def _cached(self) -> str | None:
        path = self.options.cache
        try:
            return json.loads(Path(path).read_text(encoding="utf-8")).get("address") if path else None
        except (OSError, ValueError):
            return None

    def _remember(self, device) -> None:
        self._known, self._quick_fails = device.address, 0
        if self.options.cache:
            try:
                Path(self.options.cache).write_text(json.dumps(
                    {"address": device.address, "name": getattr(device, "name", None),
                     "last_seen": time.strftime("%Y-%m-%dT%H:%M:%S")}, ensure_ascii=False, indent=2), encoding="utf-8")
            except OSError:
                pass

    def _set(self, state: str, detail: str = "") -> None:
        if state != self.state:
            self.state = state
            self.on_event("state", f"{state}{': ' + detail if detail else ''}")

    # ------------------------------------------------------------------ find
    async def _find(self):
        from bleak import BleakScanner
        opts = self.options
        address = opts.address or self._known
        if address and self._quick_fails < 3:
            found = await BleakScanner.find_device_by_address(address, timeout=opts.scan_timeout if opts.address else min(opts.scan_timeout, 6.0))
            if found is not None:
                self._quick_fails = 0
                return found
            self._quick_fails += 1
            if opts.address:                             # an address that was asked for: no other strap is taken
                return None
        found = await BleakScanner.discover(timeout=opts.scan_timeout, return_adv=True)
        candidates = []
        for device, adv in found.values():
            name = device.name or adv.local_name or ""
            has_hr = HR_SERVICE_UUID in [u.lower() for u in (adv.service_uuids or [])]
            if device.address in self._blacklist or "mobile" in name.lower():
                continue
            if has_hr or opts.name.lower() in name.lower():
                candidates.append(((2 if has_hr else 0) + (1 if "h10" in name.lower() else 0), adv.rssi or -999, device))
        if not candidates:
            return None
        candidates.sort(key=lambda c: (c[0], c[1]), reverse=True)
        return candidates[0][2]

    # ------------------------------------------------------------------ the loop that never gives up
    async def run(self, stop: asyncio.Event) -> None:
        opts, pause = self.options, self.options.retry_delay

        async def wait(seconds: float) -> None:
            try:
                await asyncio.wait_for(stop.wait(), timeout=seconds)
            except asyncio.TimeoutError:
                pass

        while not stop.is_set():
            if self.state not in ("bluetooth-off", "not-found"):     # while it keeps failing the same way, it is said once
                self._set("searching")
            try:
                device = await self._find_device()
            except Exception as exc:
                device = None
                if bluetooth_unavailable(exc):
                    self._set("bluetooth-off", BLUETOOTH_HINT)
                else:
                    self.on_event("error", f"search: {type(exc).__name__}: {exc}")
            if device is None:
                if self.state != "bluetooth-off":
                    self._set("not-found", "no H10 advertises: wear the strap, wet the electrodes")
                await wait(pause)
                pause = min(pause * 1.5, opts.max_retry_delay)
                continue
            before = self._packets
            try:
                reason = await self._session(device, stop)
            except Exception as exc:
                if "authentication" in str(exc).lower() and not self._need_pair:
                    self.on_event("pair", "authentication is missing: the next connection asks to pair")
                    self._need_pair = True
                    continue
                self.on_event("error", f"{type(exc).__name__}: {exc}")
                reason = "error"
            if self._packets > before:                   # only a connection that brought packets confirms the strap
                self._remember(device)
            if reason == "wrong-device":
                self.on_event("wrong-device", f"{device.address} has no Heart Rate characteristic: not an H10, not tried again")
                self._blacklist.add(device.address)
                self._known = None if self._known == device.address else self._known
                continue
            if stop.is_set():
                break
            self._set("reconnecting", reason)
            if reason == "error":
                await wait(pause)
                pause = min(pause * 1.5, opts.max_retry_delay)
            else:
                pause = opts.retry_delay
                await wait(opts.retry_delay)
        self._set("off")

    # ------------------------------------------------------------------ one connection
    def _on_hr(self, _sender, data) -> None:
        t = now()
        self._last_data = t
        self._packets += 1
        self.on_packet("hr", bytes(data), t)

    async def _read_device(self, client, device) -> None:
        info = {"address": device.address, "name": getattr(device, "name", None)}
        for key, uuid in DEVICE_INFO_UUIDS.items():
            try:
                info[key] = bytes(await client.read_gatt_char(uuid)).decode("utf-8", "replace").strip("\x00").strip()
            except Exception:
                pass
        try:
            info["battery_pct"] = bytes(await client.read_gatt_char(BATTERY_LEVEL_UUID))[0]
        except Exception:
            pass
        self.device = info
        self.on_event("device", json.dumps(info, ensure_ascii=False))

    async def _session(self, device, stop: asyncio.Event) -> str:
        opts = self.options
        client_class = self._client_class
        if client_class is None:
            from bleak import BleakClient as client_class
        self._disconnected = asyncio.Event()
        self._set("connecting", device.address)
        client = client_class(device, disconnected_callback=lambda _c: self._disconnected.set(),
                              timeout=opts.connect_timeout, pair=self._need_pair)
        await client.connect()
        self._last_data, first = now(), self._packets
        self.on_event("connect", device.address)
        notifying, reason = False, "disconnected"
        try:
            try:
                await client.start_notify(HR_MEASUREMENT_UUID, self._on_hr)
            except Exception as exc:
                if "NotFound" in type(exc).__name__:     # still connected and no such characteristic: another device
                    reason = "wrong-device" if client.is_connected else "disconnected"
                    return reason
                raise
            notifying = True
            self._set("connected", "waiting for the first heart rate packet")
            try:
                await self._read_device(client, device)
            except Exception as exc:
                self.on_event("error", f"device information: {exc}")
            battery_at = time.monotonic()
            while True:
                if stop.is_set():
                    reason = "stopped"
                    break
                if self._disconnected.is_set():
                    self.on_event("disconnect", "the link dropped")
                    reason = "disconnected"
                    break
                await asyncio.sleep(0.25)
                if self._packets > first:
                    self._set("streaming", "heart rate packets arrive")
                if now() - self._last_data > opts.stale_timeout:
                    self.on_event("stale", f"no packet for {opts.stale_timeout:.0f} s: reconnecting")
                    reason = "stale"
                    break
                if opts.battery_interval > 0 and time.monotonic() - battery_at > opts.battery_interval:
                    battery_at = time.monotonic()
                    try:
                        self.device["battery_pct"] = bytes(await client.read_gatt_char(BATTERY_LEVEL_UUID))[0]
                        self.on_event("battery", f"{self.device['battery_pct']} %")
                    except Exception:
                        pass
            return reason
        finally:
            if client.is_connected:
                if notifying:
                    try:
                        await client.stop_notify(HR_MEASUREMENT_UUID)
                    except Exception:
                        pass
                try:
                    await client.disconnect()
                except Exception:
                    pass
            self.on_event("closed", reason)
