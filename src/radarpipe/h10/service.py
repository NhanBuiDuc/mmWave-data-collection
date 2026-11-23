"""A Polar H10 belt beside a recording program: its HEART RATE, kept whenever it comes.

    service = H10Service(log=...)        service.start()            link in a background thread; it searches, connects and
                                                                    reconnects by itself for as long as the program runs
    service.text()                       one line for a status label (state, H10 heart rate, contact, battery, age)
    service.check(10.0, frame_clock)     what arrived in the last 10 s and on which clock: the check behind the button
    service.attach(folder)               the packets of the last PRE_ROLL_S seconds, then every packet as it comes,
                                         go to <folder>/h10/raw.csv (flushed every second), events to events.csv
    service.detach(folder, done=...)     POST_ROLL_S seconds later: files closed, capture.json written, hr.csv and
                                         sync.json built (h10.sync.build), done(sync) called from a worker thread
    service.stop()                       finish what is attached at once, disconnect

The belt is not a steady source: with dry electrodes it sends nothing, and the link may drop. So nothing waits for it and
nothing is refused because of it: a recording runs with or without packets, every packet that does come is written with
the PC clock of its arrival (radarpipe.timebase.now(), the clock the radar's frames are stamped with), and the stretches
without packets are listed afterwards. The packets after the recording are kept because the belt reports a beat about
2.3 s late; those before it cost nothing and show how the belt was doing when the radar started. More than one folder can
be attached at a time (the next recording may start while the last one still waits for its post-roll).
"""
from __future__ import annotations

import asyncio
from collections import deque
import csv
from dataclasses import asdict
import json
from pathlib import Path
import threading

from radarpipe import __version__
from radarpipe.h10 import sync
from radarpipe.h10.link import H10Link, LinkOptions
from radarpipe.h10.protocol import parse_hr
from radarpipe.timebase import PC_CLOCK, anchor, iso, now

PRE_ROLL_S, POST_ROLL_S = 30.0, 5.0
KEEP_S = 300.0                   # packets kept in memory: the pre-roll of the next recording, the check
FRESH_S = 3.0                    # heart rate counts as arriving when the newest packet is younger than this
CHECK_S = 10.0
QUIET_EVENTS = ("device", "battery", "closed", "state")


class _Attachment:
    """The files of one recording while it is attached."""

    def __init__(self, folder: Path, packets, events, device: dict, state: str, options: LinkOptions):
        self.folder, self.path = Path(folder), Path(folder) / sync.H10_DIR
        self.path.mkdir(parents=True, exist_ok=True)
        self.anchor = anchor()
        self.shift = self.anchor["epoch_minus_perf_s"]
        self.count = 0
        self.first = self.last = None
        self.info = {"software": f"radarpipe {__version__} h10", "source": "Polar H10 belt, Heart Rate Measurement packets",
                     "pc_perf_s": PC_CLOCK, "epoch_s": "pc_perf_s + anchor.epoch_minus_perf_s", "anchor": self.anchor,
                     "attached": self._at(now()), "pre_roll_s": PRE_ROLL_S, "post_roll_s": POST_ROLL_S,
                     "link_when_attached": state, "device": dict(device),
                     "options": {k: (str(v) if isinstance(v, Path) else v) for k, v in asdict(options).items()}}
        self._raw = (self.path / sync.RAW_FILE).open("w", encoding="utf-8", newline="")
        self._events = (self.path / sync.EVENTS_FILE).open("w", encoding="utf-8", newline="")
        self._raw_rows, self._event_rows = csv.writer(self._raw), csv.writer(self._events)
        self._raw_rows.writerow(sync.RAW_COLUMNS)
        self._event_rows.writerow(sync.EVENT_COLUMNS)
        self._flushed = now()
        start = self.info["attached"]["pc_perf_s"] - PRE_ROLL_S
        for perf, kind, detail in events:
            if perf >= start:
                self.event(perf, kind, detail)
        for perf, source, data in packets:
            if perf >= start:
                self.packet(perf, source, data)
        self.event(now(), "attached", f"{self.count} packets of the {PRE_ROLL_S:g} s before; link {state}")
        self.flush()

    def _at(self, perf: float) -> dict:
        return {"pc_perf_s": round(perf, 6), "epoch_s": round(perf + self.shift, 6), "time": iso(perf + self.shift)}

    def packet(self, perf: float, source: str, data: bytes) -> None:
        self._raw_rows.writerow((f"{perf:.6f}", f"{perf + self.shift:.6f}", source, data.hex()))
        self.count += 1
        self.first = perf if self.first is None else self.first
        self.last = perf
        if perf - self._flushed >= 1.0:
            self.flush()

    def event(self, perf: float, kind: str, detail: str) -> None:
        self._event_rows.writerow((f"{perf:.6f}", f"{perf + self.shift:.6f}", iso(perf + self.shift), kind, detail))
        self._events.flush()

    def flush(self) -> None:
        self._raw.flush()
        self._flushed = now()

    def close(self, device: dict) -> None:
        self.event(now(), "detached", f"{self.count} heart rate packets")
        for f in (self._raw, self._events):
            f.close()
        self.info.update({"detached": self._at(now()), "device": dict(device) or self.info["device"], "packets": self.count,
                          "first_packet_pc_perf_s": self.first, "last_packet_pc_perf_s": self.last})
        (self.path / sync.CAPTURE_FILE).write_text(json.dumps(self.info, indent=1, ensure_ascii=False), encoding="utf-8")


class H10Service:
    """`link`: a callable (on_packet, on_event) -> an object with `async run(stop)`, `state`, `device`; tests give one
    that needs no Bluetooth."""

    def __init__(self, options: LinkOptions | None = None, log=None, link=None):
        self.options = options or LinkOptions()
        self.log = log or (lambda text: None)
        self._make_link = link or (lambda on_packet, on_event: H10Link(self.options, on_packet, on_event))
        self.link = None
        self._lock = threading.RLock()
        self._packets: deque = deque()                   # (pc_perf_s, source, bytes) of the last KEEP_S
        self._events: deque = deque(maxlen=2000)
        self._attached: list[_Attachment] = []
        self._timers: dict = {}
        self._thread = self._loop = self._stop = None
        self.hr = self.contact = None                    # of the newest packet
        self.packets, self.newest = 0, 0.0

    # ------------------------------------------------------------------ the link's thread
    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.running:
            return
        self._thread = threading.Thread(target=self._main, name="h10-link", daemon=True)
        self._thread.start()

    def _main(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop, self._stop = loop, asyncio.Event()
        self.link = self._make_link(self._on_packet, self._on_event)
        try:
            loop.run_until_complete(self.link.run(self._stop))
        except Exception as exc:                         # bleak missing, a fault in the link: say it, the program goes on
            self._on_event("error", f"the H10 link ended: {type(exc).__name__}: {exc}")
        finally:
            loop.close()

    def stop(self, wait_s: float = 20.0) -> None:
        """Finish every attached folder now (its post-roll is cut short), then end the link: at most `wait_s` for it to
        disconnect (a search that is under way takes up to its scan time to notice)."""
        for timer in list(self._timers.values()):
            timer.cancel()
        self._timers.clear()
        for attachment in list(self._attached):
            self._finish(attachment, None)
        if self.running:
            loop, stop = self._loop, self._stop
            if loop is not None and stop is not None and not loop.is_closed():
                loop.call_soon_threadsafe(stop.set)
            self._thread.join(timeout=wait_s)

    # ------------------------------------------------------------------ packets and events, from the link's thread
    def _on_packet(self, source: str, data: bytes, perf: float) -> None:
        with self._lock:
            self._packets.append((perf, source, data))
            while self._packets and perf - self._packets[0][0] > KEEP_S:
                self._packets.popleft()
            for attachment in self._attached:
                attachment.packet(perf, source, data)
        self.packets, self.newest = self.packets + 1, perf
        try:
            self.hr, contact, _ = parse_hr(data)
        except Exception:
            return
        if contact != self.contact:
            if self.contact is not None or contact == "no":
                self._on_event("contact", f"{self.contact} -> {contact}")
            self.contact = contact

    def _on_event(self, kind: str, detail: str = "") -> None:
        perf = now()
        with self._lock:
            self._events.append((perf, kind, detail))
            for attachment in self._attached:
                attachment.event(perf, kind, detail)
        if kind not in QUIET_EVENTS or (kind == "state" and not detail.startswith(("searching", "connecting", "connected"))):
            self.log(f"H10 belt {kind}: {detail}" if kind != "state" else f"H10 belt {detail}")

    # ------------------------------------------------------------------ what a window shows
    def status(self) -> dict:
        link = self.link
        device = dict(link.device) if link else {}
        age = now() - self.newest if self.newest else None
        return {"running": self.running, "state": link.state if link and self.running else "off", "device": device,
                "name": device.get("name") or "", "address": device.get("address") or "", "battery_pct": device.get("battery_pct"),
                "h10_hr_bpm": self.hr if age is not None and age < FRESH_S else None, "contact": self.contact,
                "packet_age_s": age, "packets": self.packets, "attached": [str(a.folder) for a in self._attached]}

    def ready(self) -> tuple[bool, str]:
        """(True, "") when Heart Rate packets arrive now; else (False, what is the matter). Nothing depends on it: it
        only says what a recording started now would get."""
        s = self.status()
        if not s["running"]:
            return False, "the H10 link is not running"
        if s["packet_age_s"] is None:
            return False, f"no Heart Rate packet yet (link: {s['state']})"
        if s["packet_age_s"] > FRESH_S:
            return False, f"no Heart Rate packet for {s['packet_age_s']:.0f} s (link: {s['state']}; dry electrodes send nothing)"
        return True, ""

    def text(self) -> str:
        """One line for a status label."""
        s = self.status()
        if not s["running"]:
            return "H10 belt: not connected"
        who = f"H10 belt {s['name'].replace('Polar H10', '').strip() or s['address']}".strip()
        ok, why = self.ready()
        if not ok:
            return f"{who}: {why}"
        parts = [f"{who}: H10 heart rate {s['h10_hr_bpm']} /min", f"contact {s['contact'] or '?'}"]
        if s["battery_pct"] is not None:
            parts.append(f"battery {s['battery_pct']} %")
        parts.append(f"packet {s['packet_age_s']:.1f} s ago")
        return " · ".join(parts)

    def check(self, seconds: float = CHECK_S, frame_clock=None) -> dict:
        """What arrived in the last `seconds` and how it is timed. `frame_clock` (radarpipe.timebase.FrameClock of the
        recording that runs, or None): where on the radar's frames the newest packet lies. See sync.check_lines."""
        t = now()
        with self._lock:
            recent = [p for p in self._packets if t - p[0] <= seconds]
        hr, _ = sync.decode(recent)
        arrival = [p[0] for p in hr]
        pauses = [b - a for a, b in zip(arrival[:-1], arrival[1:])]
        ordered = sorted(pauses)
        out = {"seconds": seconds, "state": self.status()["state"], "device": self.status()["device"], "packets": len(hr),
               "interval_s": {"median": ordered[len(ordered) // 2], "min": ordered[0], "max": ordered[-1]} if pauses else None,
               "pauses_longer_than_gap": sum(1 for p in pauses if p > sync.HR_PACKET_GAP_S),
               "h10_hr_bpm": {"min": min(p[1] for p in hr), "max": max(p[1] for p in hr)} if hr else None,
               "contact": sorted({p[2] for p in hr}), "rr_intervals": sum(len(p[3]) for p in hr),
               "newest_packet_pc_perf_s": arrival[-1] if hr else None, "newest_packet_age_s": t - arrival[-1] if hr else None,
               "anchor": anchor(), "radar": None}
        if hr and frame_clock is not None:
            frame = float(frame_clock.frame_at(arrival[-1]))
            out["radar"] = {"frame_of_newest_packet": frame, "t_s_of_newest_packet": frame * frame_clock.period_s,
                            "frames_stamped": int(len(frame_clock.frames)),
                            "delay_above_smallest_us": frame_clock.env.delay(1e6, 1)}
        return out

    # ------------------------------------------------------------------ a recording
    def attach(self, folder: Path) -> dict:
        """Start keeping the packets in <folder>/h10. Returns what meta.json of the recording says of it."""
        with self._lock:
            link = self.link
            attachment = _Attachment(Path(folder), list(self._packets), list(self._events), dict(link.device) if link else {},
                                     link.state if link else "off", self.options)
            self._attached.append(attachment)
        return {"attached": True, "what": "Polar H10 belt, Heart Rate packets (not measured by the radar)",
                "folder": sync.H10_DIR, "raw": f"{sync.H10_DIR}/{sync.RAW_FILE}", "table": f"{sync.H10_DIR}/{sync.HR_FILE}",
                "sync": f"{sync.H10_DIR}/{sync.SYNC_FILE}", "at": attachment.info["attached"],
                "link_when_attached": attachment.info["link_when_attached"],
                "device": {k: attachment.info["device"].get(k) for k in ("name", "address", "serial", "firmware", "battery_pct")}}

    def detach(self, folder: Path, done=None, post_s: float = POST_ROLL_S) -> None:
        """`post_s` seconds from now: close the files of `folder`, build hr.csv and sync.json, call done(sync dict)."""
        folder = Path(folder)
        attachment = next((a for a in self._attached if a.folder == folder), None)
        if attachment is None:
            return
        timer = threading.Timer(post_s, self._finish, args=(attachment, done))
        timer.daemon = True
        self._timers[folder] = timer
        timer.start()

    def _finish(self, attachment: _Attachment, done) -> None:
        with self._lock:
            if attachment not in self._attached:
                return
            self._attached.remove(attachment)
            self._timers.pop(attachment.folder, None)
            attachment.close(dict(self.link.device) if self.link else {})
        try:
            result = sync.build(attachment.folder)
        except Exception as exc:                         # the raw packets are on disk whatever happens here
            result = {"error": f"hr.csv and sync.json were not built ({type(exc).__name__}: {exc}); raw.csv is complete, "
                               "run `radarpipe h10 sync <folder>`"}
        self.log(sync.describe(result))
        if done is not None:
            done(result)
