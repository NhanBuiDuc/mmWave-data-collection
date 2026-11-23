"""Polar H10 belt beside a radar recording: its HEART RATE on the radar's time axis (radarpipe.timebase, radarpipe.h10).
No belt and no radar here.

A made belt and a made radar with KNOWN clocks (Heart Rate packets once a second that report a beat about 2.3 s late,
stretches in which the belt sends nothing, a dropped link; radar frames with their own drift, late and lost first
packets) are pushed through the real service, and the real tables are built. Every packet must land on the radar frame
it truly arrived at, whatever was missing, and what was missing must be listed. The Bluetooth link is run against a made
BleakClient, the Data Recorder window against a made link and made frames.
"""
from __future__ import annotations

import asyncio
import csv
import json
import math
import os
from pathlib import Path
import tempfile
import threading
import time
import types
import unittest

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from radarpipe import timebase
from radarpipe.config import RadarConfig
from radarpipe.datarec import app as datarec_app
from radarpipe.datarec.store import DataStore
from radarpipe.h10 import service as service_module, sync
from radarpipe.h10.constants import BATTERY_LEVEL_UUID, DEVICE_INFO_UUIDS, HR_MEASUREMENT_UUID
from radarpipe.h10.link import H10Link, LinkOptions
from radarpipe.h10.protocol import encode_hr, parse_hr
from radarpipe.h10.service import H10Service
from radarpipe.io.recording import CFG_FILE
from radarpipe.live.stream import FirstPacketClock, Frame
from tests import synthetic
from tests.test_datarec import PacedSource, app, frames_of

V2 = synthetic.CONFIGS / "IWR6843AOP_BP_RawADC_v2_candidate.cfg"
RADAR_FLOOR_S = 0.0002           # the smallest delay of the made radar's first packets
REPORT_S = 1.8                   # the made belt reports a beat in the first packet sent this long after it: 1.8 .. 2.8 s, median 2.3


class Made:
    """A belt and a radar with known clocks. Times `t` are the PC clock (seconds); nothing here is a recording."""

    def __init__(self, seed=7, seconds=110.0, radar_from=35.0, radar_s=60.0, radar_ppm=22.0, silent=(), link_down=(),
                 radar_lost=(3000, 3050)):
        rng = np.random.default_rng(seed)
        self.t0, self.period = 1000.0, 0.005
        self.radar0, self.radar_period = self.t0 + radar_from, self.period * (1 + radar_ppm * 1e-6)
        self.radar_frames = int(radar_s / self.period)
        beats, t = [], self.t0 + 0.4
        while t < self.t0 + seconds + 2:
            beats.append(t)
            t += max(0.4, 0.85 * (1 + 0.05 * math.sin(2 * math.pi * 0.25 * t)) + rng.normal(0, 0.008))
        self.beats = np.array(beats)
        quiet = lambda t: any(a <= t - self.t0 < b for a, b in (*silent, *link_down))
        self.packets, told, recent = [], 1, []                   # (arrival, "hr", bytes); beats whose RR interval was dealt with
        for k in range(1, int(seconds / 0.99)):
            sent = self.t0 + 0.99 * k
            due = [i for i in range(told, len(self.beats)) if self.beats[i] <= sent - REPORT_S]
            told = due[-1] + 1 if due else told
            if quiet(sent):                                      # dry electrodes or no link: these beats are never reported
                continue
            rr = [round((self.beats[i] - self.beats[i - 1]) * 1e3, 1) for i in due]
            recent = (recent + rr)[-5:]
            self.packets.append((sent + 0.02 + rng.uniform(0, 0.03), "hr", encode_hr(int(round(60000 / np.mean(recent or [850]))), rr)))
        self.link_down = link_down
        self.radar = []                                          # arrival of the first packet of every frame
        for k in range(self.radar_frames):
            if radar_lost and radar_lost[0] <= k < radar_lost[1]:
                continue
            late = rng.uniform(0.003, 0.02) if rng.random() < 0.002 else 0.0
            self.radar.append((k, self.radar0 + k * self.radar_period + RADAR_FLOOR_S + rng.exponential(0.0002) + late))

    def frame_at(self, t):
        """The frame the made radar was at (its first packet at its earliest)."""
        return (np.asarray(t) - self.radar0 - RADAR_FLOOR_S) / self.radar_period

    def true_hr(self, lo: float, hi: float) -> float:
        """Heart rate of the beats that happened lo .. hi seconds after the radar started."""
        ends = np.flatnonzero((self.beats > self.radar0 + lo) & (self.beats <= self.radar0 + hi))
        return float(60 / np.mean(self.beats[ends] - self.beats[ends - 1]))

    def record(self, folder: Path) -> dict:
        """Push everything through H10Service as a recording program does: attach when the radar starts, detach when it
        ends, the service's clock being the made one. Returns sync.json."""
        cfg = RadarConfig.from_file(V2)
        (folder / CFG_FILE).write_text("\n".join(cfg.capture_commands(0)) + "\n", encoding="utf-8")
        clock = [self.t0]
        real, service_module.now = service_module.now, lambda: clock[0]
        try:
            svc = H10Service()
            log = timebase.FrameClockLog(folder)
            for k, arrival in self.radar:
                log.add(k, arrival, 0)
            self.frame_clock = log.close(self.period)
            radar_end = self.radar0 + self.radar_frames * self.radar_period
            attached, done, result = False, threading.Event(), {}
            drops = [(self.t0 + a, "disconnect", "the link dropped") for a, _ in self.link_down]
            for arrival, source, data in self.packets:
                if arrival > radar_end + service_module.POST_ROLL_S:
                    break
                while drops and drops[0][0] <= arrival:
                    clock[0] = drops[0][0]
                    svc._on_event(drops[0][1], drops.pop(0)[2])
                if not attached and arrival >= self.radar0:
                    clock[0] = self.radar0
                    svc.attach(folder)
                    attached = True
                clock[0] = arrival
                svc._on_packet(source, data, arrival)
            svc.detach(folder, done=lambda r: (result.update(r), done.set()), post_s=0.01)
            assert done.wait(60), "the tables were not built"
            return result
        finally:
            service_module.now = real


def table(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class ClockTest(unittest.TestCase):
    def test_the_envelope_is_the_smallest_delay_whatever_the_late_points_do(self):
        rng = np.random.default_rng(3)
        x = np.sort(rng.uniform(0, 600, 4000))
        slope = np.where(x < 300, 20e-6, 26e-6)                              # the drift changes half-way (two crystals warming)
        floor = 5.0 + np.cumsum(np.r_[0, np.diff(x)] * slope)
        y = floor + rng.exponential(0.004, len(x)) + (rng.random(len(x)) < 0.02) * rng.uniform(0.1, 1.0, len(x))
        env = timebase.Envelope(x, y, cell=0.0)
        inner = (x > 20) & (x < 580)
        self.assertLess(np.abs(env(x) - floor)[inner].max(), 0.0012)        # within about a millisecond of the true floor
        self.assertLess(abs(env.drift_ppm - 23), 4)
        np.testing.assert_allclose(env.inverse(env.forward(x)), x, atol=1e-9)

    def test_a_short_or_single_stretch_gives_a_constant_or_one_line(self):
        self.assertIn("constant", timebase.Envelope([0.0, 1.0], [3.0, 2.5]).kind)
        x = np.linspace(0, 40, 300)
        env = timebase.Envelope(x, 2.0 + 1e-5 * x + np.abs(np.sin(x * 37)) * 1e-3, cell=0.0)
        self.assertEqual(env.kind, "one line")
        self.assertLess(abs(env.drift_ppm - 10), 3)

    def test_first_packet_stamps_follow_the_frames_through_lost_packets(self):
        clock = FirstPacketClock(1000)
        clock.packet(0, 400, 1.0)                    # frame 0
        clock.packet(400, 400, 1.1)
        clock.packet(800, 400, 1.2)                  # the packet that straddles frames 0 and 1: the first of frame 1
        clock.packet(1200, 400, 1.3)
        clock.packet(3600, 400, 2.0)                 # everything of frame 2 and the start of frame 3 was lost
        self.assertEqual([clock.pop(k) for k in range(4)], [1.0, 1.2, 0.0, 2.0])

    def test_the_frame_clock_file_and_its_fit(self):
        with tempfile.TemporaryDirectory() as tmp:
            rng = np.random.default_rng(5)
            log = timebase.FrameClockLog(Path(tmp))
            period = 0.005 * (1 + 30e-6)
            for k in range(12000):
                if k % 97:                                                    # some frames never came
                    log.add(k, 500.0 + k * period + 0.0002 + rng.exponential(0.0003), 0)
            info = log.close(0.005)
            self.assertEqual(info["frames_stamped"], 12000 - len(range(0, 12000, 97)))
            self.assertAlmostEqual(info["frame0_pc_perf_s"], 500.0002, delta=0.0001)
            self.assertAlmostEqual(info["radar_minus_pc_ppm"], -30, delta=3)
            clock = timebase.FrameClock.load(Path(tmp), 0.005)
            self.assertAlmostEqual(float(clock.frame_at(500.0002 + 6000 * period)), 6000, delta=0.03)
            self.assertAlmostEqual(float(clock.time_of(97 * 5)), 500.0002 + 485 * period, delta=0.0001)      # a frame without a row
            (Path(tmp) / "other").mkdir()
            empty = timebase.FrameClockLog(Path(tmp) / "other")
            empty.add(0, 0.0, 0)                                              # a frame from a file: no clock
            self.assertIsNone(empty.close(0.005)["file"])
            self.assertFalse(empty.path.exists())

    def test_the_data_recorder_store_writes_the_clock_of_its_frames(self):
        cfg = RadarConfig.from_file(V2)
        with tempfile.TemporaryDirectory() as tmp:
            store = DataStore(Path(tmp), V2, cfg, "clock")
            for k in range(400):
                store.write_frame(Frame(k, bytes(cfg.bytes_per_frame), 0, 77.0 + k * 0.005 + 0.0003), 100.0 + k / 200)
            store.close()
            meta = json.loads((store.path / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual((meta["frame_clock"]["file"], meta["frame_clock"]["frames_stamped"]), ("frame_clock.csv", 400))
            self.assertAlmostEqual(meta["frame_clock"]["frame0_pc_perf_s"], 77.0003, delta=1e-5)
            self.assertEqual(meta["h10"], {"attached": False})
            self.assertEqual(len(table(store.path / "frame_clock.csv")), 400)


class HeartRateOnTheRadarAxisTest(unittest.TestCase):
    """The whole way: packets -> service -> raw.csv -> hr.csv, sync.json."""

    def check_rows(self, made: Made, folder: Path):
        rows = table(folder / "h10" / "hr.csv")
        arrival = np.array([float(r["pc_perf_s"]) for r in rows])
        kept = [p for p in made.packets if arrival[0] - 1e-6 <= p[0] <= arrival[-1] + 1e-6]
        np.testing.assert_allclose(arrival, [p[0] for p in kept], atol=1e-6)            # every packet, at the time it arrived
        self.assertEqual([int(r["h10_hr_bpm"]) for r in rows], [parse_hr(p[2])[0] for p in kept])
        self.assertEqual([r["h10_rr_ms"] for r in rows], [" ".join(f"{v:.1f}" for v in parse_hr(p[2])[2]) for p in kept])
        return rows, arrival

    def test_every_packet_lands_on_the_radar_frame_it_arrived_at(self):
        made = Made(radar_lost=())
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            result = made.record(folder)
            rows, arrival = self.check_rows(made, folder)
            frame = np.array([float(r["radar_frame"]) for r in rows])
            self.assertLess(float(np.abs(frame - made.frame_at(arrival)).max()), 0.1)   # 0.1 frame = 0.5 ms, before and after the recording too
            np.testing.assert_allclose([float(r["radar_t_s"]) for r in rows], frame * 0.005, atol=1e-4)
            self.assertEqual([r["in_recording"] for r in rows], ["1" if 0 <= f <= made.radar_frames - 1 else "0" for f in frame])
            # the packets of the 30 s before the radar started and of the 5 s after it are kept
            self.assertLess(arrival[0], made.radar0 - 28.5)
            self.assertGreater(arrival[-1], made.radar0 + made.radar_frames * made.radar_period + 3.9)
            span = result["recording_span"]
            self.assertEqual((span["missing_stretches"], span["link_drops"], span["packets_without_contact"]), ([], [], 0))
            self.assertEqual(span["seconds_with_packets_percent"], 100.0)
            self.assertAlmostEqual(span["h10_packets"], 60 / 0.99, delta=1.5)
            self.assertEqual(result["facts"], {"h10_packets_in_the_recording": True, "radar_frame_clock": True,
                                               "no_missing_stretch": True, "no_link_drop": True,
                                               "electrode_contact_in_every_packet": True})
            self.assertAlmostEqual(result["radar"]["radar_minus_pc_ppm"], -22, delta=4)
            # the H10 heart rate of every 10 s: with the report delay taken off it is that of the beats inside the window
            windows = result["h10_hr"]["windows"]
            self.assertEqual((len(windows), result["h10_hr"]["windows_with_a_value"], result["h10_hr"]["windows_complete"]), (6, 6, 6))
            for w in windows:
                truth = made.true_hr(w["from_s"], w["to_s"])
                self.assertAlmostEqual(w["delay_removed"]["h10_hr_bpm_from_rr"], truth, delta=1.0)
                self.assertAlmostEqual(w["delay_removed"]["h10_hr_bpm_belt"], truth, delta=3.0)     # the belt's own running average
                earlier = made.true_hr(w["from_s"] - 2.3, w["to_s"] - 2.3) if w["from_s"] else None
                if earlier:                                                    # by arrival: the beats of 2.3 s earlier
                    self.assertAlmostEqual(w["by_arrival"]["h10_hr_bpm_from_rr"], earlier, delta=1.0)
            self.assertEqual(result["report_delay"]["seconds"], 2.3)

    def test_what_the_belt_did_not_send_is_a_hole_and_moves_nothing(self):
        made = Made(seed=11, silent=((50.0, 58.5),), link_down=((70.0, 74.0),))       # dry electrodes 8.5 s; link down 4 s
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            result = made.record(folder)
            rows, arrival = self.check_rows(made, folder)
            frame = np.array([float(r["radar_frame"]) for r in rows])
            self.assertLess(float(np.abs(frame - made.frame_at(arrival)).max()), 0.1)   # the packets that came are where they came
            # the two pauses of the made belt: from its last packet before to its first packet after
            pauses = [(a, b) for a, b in zip(arrival[:-1], arrival[1:]) if b - a > 1.6]
            self.assertEqual(len(pauses), 2)
            self.assertAlmostEqual(pauses[0][1] - pauses[0][0], 8.5 + 0.99, delta=1.0)
            self.assertAlmostEqual(pauses[1][1] - pauses[1][0], 4.0 + 0.99, delta=1.0)
            marked = [(float(r["pc_perf_s"]), float(r["missing_before_s"])) for r in rows if r["missing_before_s"]]
            np.testing.assert_allclose(marked, [(b, b - a) for a, b in pauses], atol=1e-3)     # marked at the packet that ended each
            span = result["recording_span"]
            holes = [(h["from_pc_perf_s"], h["to_pc_perf_s"]) for h in span["missing_stretches"]]
            np.testing.assert_allclose(holes, pauses, atol=1e-5)
            np.testing.assert_allclose([(h["from_radar_t_s"], h["to_radar_t_s"]) for h in span["missing_stretches"]],
                                       made.frame_at(np.array(pauses)) * 0.005, atol=2e-3)       # ... and where that is for the radar
            self.assertAlmostEqual(span["seconds_without_packets"], sum(b - a for a, b in pauses), delta=1e-3)
            self.assertAlmostEqual(span["seconds_with_packets_percent"], 100 * (1 - sum(b - a for a, b in pauses) / span["seconds"]), delta=0.01)
            self.assertEqual([d["event"] for d in span["link_drops"]], ["disconnect"])
            self.assertAlmostEqual(span["link_drops"][0]["radar_t_s"], 35.0, delta=0.01)
            self.assertEqual(result["facts"]["no_missing_stretch"], False)
            # the windows say which of them have everything; the others still have a value where packets came
            windows = result["h10_hr"]["windows"]
            self.assertEqual([w["delay_removed"]["complete"] for w in windows], [True, False, False, False, True, True])
            self.assertEqual(result["h10_hr"]["windows_with_a_value"], 6)
            for w in windows:
                if w["delay_removed"]["complete"]:
                    self.assertAlmostEqual(w["delay_removed"]["h10_hr_bpm_from_rr"], made.true_hr(w["from_s"], w["to_s"]), delta=1.0)
            # 50 radar frames never came: they have no row and still have a time
            self.assertEqual(result["radar"]["frames_without_a_stamp"], 50)
            # built again from what is on disk it comes out the same
            before = (folder / "h10" / "hr.csv").read_text(encoding="utf-8")
            again = sync.build(folder)
            self.assertEqual((folder / "h10" / "hr.csv").read_text(encoding="utf-8"), before)
            self.assertEqual(again["recording_span"], result["recording_span"])

    def test_a_belt_that_sends_nothing_at_all_still_leaves_a_recording_that_says_so(self):
        made = Made(silent=((0.0, 200.0),))
        with tempfile.TemporaryDirectory() as tmp:
            made.radar = made.radar[:2000]
            cfg = RadarConfig.from_file(V2)
            (Path(tmp) / CFG_FILE).write_text("\n".join(cfg.capture_commands(0)) + "\n", encoding="utf-8")
            log = timebase.FrameClockLog(Path(tmp))
            for k, arrival in made.radar:
                log.add(k, arrival, 0)
            log.close(0.005)
            svc = H10Service()
            svc.attach(Path(tmp))
            done, result = threading.Event(), {}
            svc.detach(Path(tmp), done=lambda r: (result.update(r), done.set()), post_s=0.01)
            self.assertTrue(done.wait(30))
            self.assertEqual(result["packets"]["hr"], 0)
            self.assertEqual(table(Path(tmp) / "h10" / "hr.csv"), [])
            self.assertIn("no Heart Rate packet", sync.describe(result))

    def test_without_a_radar_clock_the_belts_table_is_still_written(self):
        made = Made(seconds=50.0, radar_from=32.0, radar_s=10.0, radar_lost=())
        made.radar = []
        with tempfile.TemporaryDirectory() as tmp:
            result = made.record(Path(tmp))
            rows = table(Path(tmp) / "h10" / "hr.csv")
            self.assertGreater(len(rows), 30)
            self.assertEqual({r["radar_frame"] for r in rows}, {""})
            self.assertEqual(result["facts"]["radar_frame_clock"], False)
            self.assertIn("no radar frame clock", sync.describe(result))


# ---------------------------------------------------------------------- the Bluetooth link against a made BleakClient
class FakeClient:
    """Enough of BleakClient for H10Link: a belt that sends a Heart Rate packet every `every` seconds."""
    scenario: dict = {}
    made: list = []

    def __init__(self, device, disconnected_callback=None, timeout=None, pair=False, **kw):
        self.device, self.on_disconnect, self.pair = device, disconnected_callback, pair
        self.is_connected, self.notifies, self.writes, self.stopped, self.disconnects = False, {}, [], [], 0
        FakeClient.made.append(self)

    async def connect(self):
        self.is_connected = True
        self._pump = asyncio.ensure_future(self._send())

    async def _send(self):
        began = time.monotonic()
        while True:
            await asyncio.sleep(self.scenario.get("every", 0.05))
            quiet = self.scenario.get("silent_after")
            if HR_MEASUREMENT_UUID in self.notifies and not (quiet is not None and time.monotonic() - began > quiet):
                self.notifies[HR_MEASUREMENT_UUID](None, bytearray(encode_hr(70, [857.4])))

    async def disconnect(self):
        self.disconnects += 1
        self.is_connected = False
        self._pump.cancel()

    async def start_notify(self, uuid, callback, **kw):
        if uuid == HR_MEASUREMENT_UUID and self.scenario.get("no_hr"):
            raise type("BleakCharacteristicNotFoundError", (Exception,), {})(uuid)
        self.notifies[uuid] = callback

    async def stop_notify(self, uuid):
        self.stopped.append(uuid)
        self.notifies.pop(uuid, None)

    async def read_gatt_char(self, uuid):
        if uuid == BATTERY_LEVEL_UUID:
            return bytearray([88])
        if uuid == DEVICE_INFO_UUIDS["model"]:
            return bytearray(b"Polar H10")
        if uuid == DEVICE_INFO_UUIDS["serial"]:
            return bytearray(b"1CC77038")
        raise OSError("not readable")

    async def write_gatt_char(self, uuid, data, response=None):
        self.writes.append(bytes(data).hex())


def made_link(scenario: dict | None = None, **options):
    """(link factory for H10Service, the device the made search finds)."""
    FakeClient.scenario, FakeClient.made = scenario or {}, []
    device = types.SimpleNamespace(address="24:AC:AC:1C:C7:70", name="Polar H10 1CC77038")

    def factory(on_packet, on_event):
        holder = {}

        async def find():                                # as the real search: a device that was ruled out is not found again
            return None if scenario and scenario.get("nothing_found") or device.address in holder["link"]._blacklist else device

        holder["link"] = H10Link(LinkOptions(cache=None, retry_delay=0.05, max_retry_delay=0.1, **options), on_packet, on_event,
                                 client_class=FakeClient, find=find)
        return holder["link"]
    return factory


class LinkTest(unittest.TestCase):
    def run_link(self, seconds: float, scenario: dict | None = None, **options):
        packets, events = [], []
        link = made_link(scenario, **options)(lambda s, d, t: packets.append((s, d, t)), lambda k, d="": events.append((k, d)))

        async def go():
            stop = asyncio.Event()
            task = asyncio.ensure_future(link.run(stop))
            await asyncio.sleep(seconds)
            stop.set()
            await asyncio.wait_for(task, 5)

        asyncio.run(go())
        return link, packets, events

    def test_heart_rate_only_every_packet_carries_the_pc_clock_and_stop_tidies_up(self):
        before = time.perf_counter()
        link, packets, events = self.run_link(1.0)
        client = FakeClient.made[0]
        self.assertGreater(len(packets), 10)
        self.assertEqual({p[0] for p in packets}, {"hr"})
        stamps = [p[2] for p in packets]
        self.assertTrue(before < stamps[0] <= stamps[-1] < time.perf_counter())      # timebase.now(), in order
        self.assertEqual(parse_hr(packets[0][1]), (70, "yes", [857.421875]))
        self.assertEqual(client.writes, [])                                          # nothing is asked of the belt: no ECG, no acceleration
        self.assertEqual(set(client.notifies) | set(client.stopped), {HR_MEASUREMENT_UUID})
        self.assertEqual((link.device["model"], link.device["serial"], link.device["battery_pct"]), ("Polar H10", "1CC77038", 88))
        self.assertIn(("state", "streaming: heart rate packets arrive"), events)
        self.assertEqual((client.disconnects, link.state, len(FakeClient.made)), (1, "off", 1))

    def test_a_belt_that_falls_silent_is_connected_to_again(self):
        _, packets, events = self.run_link(1.6, {"silent_after": 0.3}, stale_timeout=0.4)
        self.assertIn("stale", [e[0] for e in events])
        self.assertGreaterEqual(len(FakeClient.made), 2)
        self.assertGreater(len(packets), 3)                                           # those that came were handed on

    def test_a_device_without_the_heart_rate_characteristic_is_not_tried_again(self):
        _, _, events = self.run_link(0.6, {"no_hr": True})
        self.assertIn("wrong-device", [e[0] for e in events])
        self.assertEqual(len(FakeClient.made), 1)


class ServiceTest(unittest.TestCase):
    def test_status_check_and_a_recording_folder(self):
        lines = []
        svc = H10Service(log=lines.append, link=made_link())
        self.assertEqual(svc.ready(), (False, "the H10 link is not running"))
        self.assertEqual(svc.text(), "H10 belt: not connected")
        svc.start()
        try:
            end = time.time() + 5
            while time.time() < end and not svc.ready()[0]:
                time.sleep(0.05)
            self.assertEqual(svc.ready(), (True, ""))
            self.assertIn("H10 belt 1CC77038: H10 heart rate 70 /min", svc.text())
            self.assertIn("battery 88 %", svc.text())
            time.sleep(0.6)
            check = svc.check(0.5)
            self.assertGreater(check["packets"], 5)
            self.assertAlmostEqual(check["interval_s"]["median"], 0.05, delta=0.03)
            self.assertEqual((check["h10_hr_bpm"], check["contact"], check["radar"]), ({"min": 70, "max": 70}, ["yes"], None))
            text = "\n".join(sync.check_lines(check))
            self.assertIn("Heart Rate packets in 0.5 s", text)
            self.assertIn("stamped on arrival with the PC clock", text)
            self.assertIn("radar: not running now", text)
            clock = timebase.FrameClock(np.arange(2000), time.perf_counter() - 10 + np.arange(2000) * 0.005, 0.005)
            radar = svc.check(0.5, clock)["radar"]
            self.assertAlmostEqual(radar["frame_of_newest_packet"], 2000, delta=40)       # the belt's newest packet is 'now'
            with tempfile.TemporaryDirectory() as tmp:
                info = svc.attach(Path(tmp))
                self.assertEqual((info["attached"], info["raw"], info["table"], info["device"]["serial"]),
                                 (True, "h10/raw.csv", "h10/hr.csv", "1CC77038"))
                time.sleep(0.4)
                done = threading.Event()
                svc.detach(Path(tmp), done=lambda r: done.set(), post_s=0.2)
                self.assertTrue(done.wait(20))
                capture = json.loads((Path(tmp) / "h10" / "capture.json").read_text(encoding="utf-8"))
                self.assertGreater(capture["packets"], 10)
                self.assertEqual(capture["device"]["serial"], "1CC77038")
                self.assertEqual([r["event"] for r in table(Path(tmp) / "h10" / "events.csv")][-2:], ["attached", "detached"])
                self.assertGreater(len(table(Path(tmp) / "h10" / "hr.csv")), 10)
                self.assertTrue((Path(tmp) / "h10" / "sync.json").exists())
        finally:
            svc.stop()
        self.assertFalse(svc.running)
        self.assertEqual(FakeClient.made[0].disconnects, 1)

    def test_no_packet_is_said_plainly(self):
        svc = H10Service(link=made_link({"nothing_found": True}))
        svc.start()
        try:
            time.sleep(0.3)
            self.assertEqual(svc.ready()[0], False)
            self.assertIn("no Heart Rate packet yet", svc.text())
            self.assertIn("no Heart Rate packet in the last", sync.check_lines(svc.check(0.2))[0])
        finally:
            svc.stop()


# ---------------------------------------------------------------------- the Data Recorder window
class ClockedSource(PacedSource):
    """Prepared frames at the frame rate, each stamped as the radar source stamps the first packet of a frame."""

    def _run(self):
        began = time.perf_counter()
        for f in self._frames:
            if self._stop.is_set():
                return
            time.sleep(max(0.0, began + f.index / self.config.frame_rate_hz - time.perf_counter()))
            self.queue.put(Frame(f.index, f.data, f.missing, time.perf_counter()))
        self.done = True
        self._stop.wait()


class WindowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = RadarConfig.from_file(V2)
        cls.frames = frames_of(cls.cfg, 6.0)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.args = type("A", (), {"cfg": str(V2), "out": self.tmp.name, "port": "COM4", "packet_delay": 25, "seconds": 0,
                                   "note": "", "autostart": False, "close_when_done": False, "range_min_cm": 45.0,
                                   "range_max_cm": 50.0, "tol_deg": 3.0})()
        self.old = (datarec_app.RadarSource, datarec_app.H10Service, datarec_app.CHECK_S, datarec_app.H10_WAIT_S)
        datarec_app.RadarSource = lambda config, opts, log=None: ClockedSource(config, self.frames)
        datarec_app.CHECK_S, datarec_app.H10_WAIT_S = 1.0, 1.5

    def tearDown(self):
        datarec_app.RadarSource, datarec_app.H10Service, datarec_app.CHECK_S, datarec_app.H10_WAIT_S = self.old
        self.tmp.cleanup()

    def pump(self, seconds, until=lambda: False):
        end = time.time() + seconds
        while time.time() < end and not until():
            app.processEvents()
            time.sleep(0.02)

    def window(self, scenario=None):
        datarec_app.H10Service = lambda log=None: H10Service(log=log, link=made_link(scenario))
        w = datarec_app.DataRecorderWindow(self.args)
        self.remembered = w.settings.value("h10", "")
        w.combo.setCurrentIndex(max(0, w.combo.findText(V2.name)))
        return w

    def close(self, w):
        w.disconnect_h10()
        w.settings.setValue("h10", self.remembered)              # the test leaves the person's own setting as it was
        self.pump(0.3)

    def test_the_button_connects_checks_and_a_recording_keeps_what_the_belt_sends(self):
        w = self.window({"every": 0.25})
        try:
            self.assertEqual((w.h10_label.text(), w.h10_button.text(), w.h10_off.isEnabled()),
                             ("H10 belt: not connected", "Connect + check H10", False))
            w.connect_h10()
            self.pump(6, lambda: any(line.endswith("ago") and "H10 check:" in line for line in w.lines))
            said = "\n".join(w.lines)
            self.assertIn("H10 check: ", said)
            self.assertIn("Heart Rate packets in 1 s", said)
            self.assertIn("H10 HR 70-70, contact yes", said)
            self.pump(0.5)
            self.assertIn("radar: not running now", "\n".join(w.lines))
            self.assertIn("H10 heart rate 70 /min", w.h10_label.text())
            self.assertEqual((w.h10_button.text(), w.h10_off.isEnabled()), ("Check H10 sync again", True))
            on_frames = lambda: sum("arrived at radar frame" in line for line in w.lines)
            # 'Align' runs the radar without recording: the check then says on which radar frame the belt's packets arrive
            w.toggle_align()
            self.pump(10, lambda: w.engine is not None)
            self.pump(1.5)
            w.connect_h10()
            self.pump(4, lambda: on_frames() == 1)
            self.assertEqual(on_frames(), 1)
            w.toggle_align()
            self.pump(10, lambda: w.engine is None)
            self.assertEqual([p.name for p in Path(self.tmp.name).iterdir()], [])   # an alignment writes nothing, of the belt neither
            w.start()
            self.pump(10, lambda: w.engine is not None)
            self.pump(0.3)
            self.assertFalse(w.h10_off.isEnabled())                              # not disconnected during a recording
            self.assertEqual(w.store.h10["attached"], True)
            self.pump(2.5)
            w.connect_h10()                                                      # the check again, now during the recording
            self.pump(4, lambda: on_frames() == 2)
            self.assertIn("frames are stamped with the same clock; the newest H10 packet arrived at radar frame", "\n".join(w.lines))
            folder = w.store.path
            w.stop()
            self.pump(10, lambda: w.engine is None)
            self.assertTrue(w.h10_off.isEnabled())
            self.pump(service_module.POST_ROLL_S + 5, lambda: (folder / "h10" / "sync.json").exists())
            self.pump(0.5)
            meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual((meta["h10"]["attached"], meta["h10"]["table"], meta["h10"]["device"]["serial"]), (True, "h10/hr.csv", "1CC77038"))
            self.assertGreater(meta["frame_clock"]["frames_stamped"], 400)
            result = json.loads((folder / "h10" / "sync.json").read_text(encoding="utf-8"))
            rows = table(folder / "h10" / "hr.csv")
            inside = [r for r in rows if r["in_recording"] == "1"]
            self.assertEqual(len(inside), result["recording_span"]["h10_packets"])
            self.assertAlmostEqual(len(inside), result["recording_span"]["seconds"] / 0.25, delta=4)
            last = meta["frame_clock"]["last_frame"]
            self.assertTrue(all(0 <= float(r["radar_frame"]) <= last for r in inside))
            self.assertTrue(any(float(r["radar_frame"]) < 0 for r in rows))       # packets from before the radar started
            self.assertIn("H10 belt:", (folder / "messages.txt").read_text(encoding="utf-8").splitlines()[-1])
        finally:
            self.close(w)

    def test_a_recording_starts_without_the_belt_and_says_so(self):
        w = self.window({"nothing_found": True})
        try:
            w.connect_h10()
            self.pump(3, lambda: any("H10 check: no Heart Rate packet" in line for line in w.lines))
            self.assertIn("H10 check: no Heart Rate packet in the last 1 s", "\n".join(w.lines))
            w.start()
            self.pump(10, lambda: w.engine is not None)
            self.assertIsNotNone(w.engine)                                       # not refused
            self.assertIn("The recording starts all the same", "\n".join(w.lines))
            self.pump(1.0)
            folder = w.store.path
            w.stop()
            self.pump(10, lambda: w.engine is None)
            self.pump(service_module.POST_ROLL_S + 5, lambda: (folder / "h10" / "sync.json").exists())
            self.assertEqual(table(folder / "h10" / "hr.csv"), [])
            self.assertEqual(json.loads((folder / "h10" / "sync.json").read_text(encoding="utf-8"))["packets"]["hr"], 0)
            self.assertGreater((folder / "adc_data.bin").stat().st_size, 0)
        finally:
            self.close(w)

    def test_without_the_button_nothing_of_the_belt_is_touched(self):
        w = self.window()
        w.start()
        self.pump(10, lambda: w.engine is not None)
        self.pump(0.6)
        folder = w.store.path
        w.stop()
        self.pump(10, lambda: w.engine is None)
        self.assertIsNone(w.h10)
        self.assertFalse((folder / "h10").exists())
        self.assertEqual(json.loads((folder / "meta.json").read_text(encoding="utf-8"))["h10"], {"attached": False})


if __name__ == "__main__":
    unittest.main()
