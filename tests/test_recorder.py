"""Radar BP Recorder without the radar: plan logic on a virtual frame clock, the session folder,
the signal chain and the window driven offscreen.

The program itself contains no artificial signal. The frames used here are made by the project's
test helper (tests/synthetic.py): a point reflector 0.5 m away that moves like a chest, so the
right answers are known.

Also here (implementation plan A1-A6, 2026-10-08): the settings file and the list of allowed radar
configurations, the phase calibration a session names, what meta.json and bp_readings.csv say of
a session, the plan with the calibration readings C1 and C2 and its labels through
train_RF-BP/make_labels.py, and the QC of a radar step right after it. Every file is written into a
temporary folder; the window tests name their own settings file and calibration folder there."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
import os
import queue
import shutil
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PyQt5 import QtCore, QtTest, QtWidgets

from radarpipe import calibration, cli
from radarpipe.bp import prepare
from radarpipe.bp.phase_calibration import PhaseCalibration
from radarpipe.config import RadarConfig
from radarpipe.io.diagnostics import CheckResult
from radarpipe.live.stream import Frame
from radarpipe.recorder import load_session, plan as P, qc as Q, settings as S, system
from radarpipe.recorder.app import CFG_CHECK, STREAM_CHECK, PointGrid, RecorderWindow, _number
from radarpipe.recorder.engine import Engine, FileSource
from radarpipe.recorder.process import VIEWS, Processor
from radarpipe.recorder.store import QC_COLUMNS, SessionStore, config_sha256, folder_name, recorder_version
from radarpipe.recorder.strings import texts
from tests import synthetic

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "configs" / synthetic.BASE
WAVEBP_CFG = ROOT / "configs" / synthetic.WAVEBP
# the two decided radar configurations: what a session of each carries in meta.json (tests/test_cfg_lit.py pins them)
SHA_BASE = "9935c165521ff091abaf45de783085bebd9d1b4ca834d1fdabae6a603de1258d"
SHA_WAVEBP = "3e88fcf81907d2275140d1e1b566ead516557e74f22f77d8992ca2c2b66b0576"
FILE_SHA_BASE = "e5605a5bc4fae24ccbf60ec7b33d52196c8765d66a64f0e52bbc7e4003500950"
FILE_SHA_WAVEBP = "38fd1fc40be04d064ca63dbc70e942ec22fff8ce1871d167f1d9891ab0d296af"
FPS = 200
app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def settings_file(folder: Path, *allowed: str, name: str = "recorder_settings.json") -> Path:
    """A settings file inside a test's folder: these radar configurations allowed (default: the
    two decided ones), phase calibrations looked for in <folder>/calibration, no pause in the QC."""
    path = Path(folder) / name
    path.write_text(json.dumps({S.ALLOWED_KEY: {sha: "allowed in this test" for sha in allowed or (SHA_BASE, SHA_WAVEBP)},
                                S.CALIB_DIR_KEY: str(Path(folder) / "calibration"), S.THROTTLE_KEY: 0}), encoding="utf-8")
    return path


def recorder_args(folder: Path, *words) -> argparse.Namespace:
    """The namespace of `radarpipe recorder` for a window test: no device check, no sound, session
    folders and the settings file inside `folder`, the baseline cfg; `words` add to or replace that."""
    parser = argparse.ArgumentParser()
    cli.COMMANDS["recorder"].arguments(parser)
    return parser.parse_args(["--no-check", "--no-sound", "--out", str(Path(folder) / "sessions"), "--cfg", str(CFG),
                              "--settings", str(settings_file(folder)), "--h10", "off", *map(str, words)])


def calibration_file(folder: Path, calib_id: str, sha: str, created: str) -> Path:
    """A phase-calibration file as `radarpipe bp calibrate` writes it, for the radar configuration `sha`."""
    return PhaseCalibration(calib_id, sha, 1.0, 23, np.ones(12, complex), np.zeros(12), created=created).save(
        Path(folder) / f"{calib_id}.json")


def wait_until(condition, seconds: float = 25.0) -> bool:
    """Let the window run until `condition()` holds; False when it does not within `seconds`."""
    deadline = time.time() + seconds
    while not condition() and time.time() < deadline:
        QtTest.QTest.qWait(40)
    return bool(condition())


def scene_frames(cfg, first: int, count: int, movers) -> list:
    """Frames first .. first+count-1 of a scene of point reflectors: (range m, displacement mm as a
    function of the time in seconds) each."""
    start = first / cfg.frame_rate_hz
    cube = sum(synthetic.adc_cube(cfg, count, range_m=r, displacement_mm=lambda t, move=move: move(t + start), seed=first + k)
               for k, (r, move) in enumerate(movers))
    data, bpf = synthetic.encode_2lane(cube, cfg.sample_swap == 1), cfg.bytes_per_frame
    return [Frame(first + k, data[k * bpf:(k + 1) * bpf], 0) for k in range(count)]


def watch(cfg, movers, seconds: float = 12.0) -> tuple:
    """Run the tracking on a scene as the engine does (a snapshot every 0.25 s, slow() every 2 s):
    (processor, last snapshot, whether somebody else was reported at any time)."""
    processor, reported = Processor(cfg), False
    processor.active = True
    for block, first in enumerate(range(0, int(seconds * FPS), 50)):
        processor.push(scene_frames(cfg, first, 50, movers))
        if block % 8 == 7:
            processor.slow()
        snap = processor.snapshot()
        reported = reported or snap.intruder
    return processor, snap, reported


def breathing(t):
    return 4.0 * np.sin(2 * np.pi * 0.25 * t) + 0.25 * np.sin(2 * np.pi * 1.2 * t)


def chest_frames(cfg, first: int, count: int) -> list:
    """Frames first .. first+count-1 of the known test chest: 0.5 m away, breathing 15 /min with
    +-4 mm, heart 72 /min with +-0.25 mm."""
    start = first / cfg.frame_rate_hz
    chest = lambda t: 4.0 * np.sin(2 * np.pi * 0.25 * (t + start)) + 0.25 * np.sin(2 * np.pi * 1.2 * (t + start))
    cube = synthetic.adc_cube(cfg, count, range_m=0.5, displacement_mm=chest, seed=first)
    data, bpf = synthetic.encode_2lane(cube, cfg.sample_swap == 1), cfg.bytes_per_frame
    return [Frame(first + k, data[k * bpf:(k + 1) * bpf], 0) for k in range(count)]


def placed_frames(cfg, first: int, count: int, range_m: float, azimuth_deg: float = 0.0, elevation_deg: float = 0.0) -> list:
    """The test chest at a chosen distance and direction. Make them while no board calibration is
    active: the helper builds the antenna phases with whatever calibration is in force."""
    start = first / cfg.frame_rate_hz
    cube = synthetic.adc_cube(cfg, count, range_m=range_m, az_deg=azimuth_deg, el_deg=elevation_deg,
                              displacement_mm=lambda t: breathing(t + start), seed=first)
    data, bpf = synthetic.encode_2lane(cube, cfg.sample_swap == 1), cfg.bytes_per_frame
    return [Frame(first + k, data[k * bpf:(k + 1) * bpf], 0) for k in range(count)]


class ListSource:
    """A frame source for tests: prepared frames, as fast as they are taken or (`loop`) again and
    again in real time with rising frame numbers."""

    def __init__(self, cfg, frames: list, loop: bool = False):
        self.config, self.label, self.firmware = cfg, "test frames", "none"
        self.queue: queue.Queue = queue.Queue(maxsize=4096)
        self._frames, self._loop = frames, loop
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    @property
    def finished(self) -> bool:
        return self._thread.ident is not None and not self._thread.is_alive()

    def _run(self) -> None:
        began, index = time.perf_counter(), 0
        while not self._stop.is_set() and (self._loop or index < len(self._frames)):
            frame = self._frames[index % len(self._frames)]
            try:
                self.queue.put(Frame(index, frame.data, 0), timeout=0.2)
            except queue.Full:
                continue
            index += 1
            delay = began + index / self.config.frame_rate_hz - time.perf_counter()
            if self._loop and delay > 0:
                time.sleep(delay)


class StampedSource(ListSource):
    """ListSource whose frames carry the PC clock of their arrival, as the radar's do."""

    def _run(self) -> None:
        began, index = time.perf_counter(), 0
        while not self._stop.is_set():
            frame = self._frames[index % len(self._frames)]
            try:
                self.queue.put(Frame(index, frame.data, 0, time.perf_counter()), timeout=0.2)
            except queue.Full:
                continue
            index += 1
            delay = began + index / self.config.frame_rate_hz - time.perf_counter()
            if delay > 0:
                time.sleep(delay)


class FakeH10:
    """The Polar H10 service without Bluetooth: always ready, keeps what the window asks of it."""

    def __init__(self, log):
        self.log, self.calls, self.attached = log, [], []

    def start(self) -> None:
        self.calls.append("start")

    def stop(self, wait_s: float = 20.0) -> None:
        self.calls.append("stop")

    def ready(self) -> tuple[bool, str]:
        return True, ""

    def text(self) -> str:
        return "H10 belt test: H10 heart rate 70 /min"

    def attach(self, folder: Path) -> dict:
        self.attached.append(Path(folder))
        return {"attached": True, "folder": "h10", "link_when_attached": "connected"}

    def detach(self, folder: Path, done=None, post_s: float = 5.0) -> None:
        self.calls.append(("detach", Path(folder)))
        done({"error": "a test belt builds no tables"})


class Log:
    """A sink that keeps everything the plan runner reports."""

    def __init__(self):
        self.events, self.steps, self.readings, self.cues = [], [], [], []

    def event(self, kind, frame, value="", step=0):
        self.events.append((kind, frame, value, step))

    def step_done(self, row):
        self.steps.append(row)

    def reading(self, row):
        self.readings.append(row)

    def cue(self, name):
        self.cues.append(name)

    def frames(self, kind):
        return [frame for k, frame, _, _ in self.events if k == kind]


def runner(*steps):
    log = Log()
    return P.PlanRunner([P.Step(i, *s) for i, s in enumerate(steps, 1)], FPS, log), log


class StoreSink:
    """The plan runner's rows straight into a session folder, as the window's sink writes them; no sound."""

    def __init__(self, store: SessionStore):
        self.event, self.step_done, self.reading, self.cue = store.event, store.step_done, store.reading, lambda name: None


def run_plan(run: P.PlanRunner, readings) -> int:
    """A whole plan on a virtual frame clock, as an operator would run it: every rest and exercise
    to its end, every radar step from Space to its end, every Omron step with 45 s between the two
    Spaces and the next of `readings` (SBP, DBP, PR). Returns the last frame."""
    readings, frame = iter(readings), 0
    run.start(frame)
    while run.phase != P.DONE:
        step = run.step
        if step.type == P.CUFF:
            run.space(frame)
            run.space(frame + 45 * FPS)
            frame += 50 * FPS
            run.save_reading(frame, *next(readings))
        elif step.type == P.POSITION:
            run.position_ok(frame, "in position")
        else:
            if step.type == P.RADAR:
                run.space(frame)
            while run.step is step:
                frame += FPS // 2
                run.tick(frame)
        frame += 2 * FPS
    return frame


def plan_file(folder: Path, *steps) -> Path:
    """plan.csv in a test's folder from (name, type, seconds) rows."""
    P.write_plan(Path(folder) / "plan.csv", [P.Step(i, *s) for i, s in enumerate(steps, 1)])
    return Path(folder) / "plan.csv"


class PlanTest(unittest.TestCase):
    def test_radar_segment_has_exactly_its_length(self):
        run, log = runner(("Radar S1", P.RADAR, 60.0), ("Cuff B1", P.CUFF, 60.0))
        run.start(1000)
        run.tick(1500)
        self.assertEqual(run.phase, P.WAIT)                       # a radar step waits for Space
        run.space(2003)
        for frame in range(2003, 2003 + 64 * FPS, 7):             # ticks do not fall on the marks
            run.tick(frame)
        (start,), (end,) = log.frames("record_start"), log.frames("record_end")
        self.assertEqual(start, 2003 + 3 * FPS)                   # 3-2-1, then recording
        self.assertEqual(end - start, 60 * FPS)
        self.assertEqual(log.cues.count("tick"), 3 + 5)           # 3-2-1 in, 5-4-3-2-1 out
        self.assertEqual((log.steps[0]["frame_start"], log.steps[0]["frame_end"], log.steps[0]["status"]),
                         (start, end, "done"))
        self.assertEqual(run.step.name, "Cuff B1")

    def test_rest_step_counts_down_chimes_and_moves_on(self):
        run, log = runner(("Rest", P.REST, 30.0), ("Radar S1", P.RADAR, 10.0))
        run.start(0)
        self.assertEqual(run.view(10 * FPS)["clock_s"], 20.0)
        ticks = range(0, 31 * FPS, 13)
        for frame in ticks:
            run.tick(frame)
        self.assertEqual(log.frames("reminder"), [next(f for f in ticks if f >= 20 * FPS)])    # 10 s left
        self.assertEqual(log.steps[0]["frame_end"], 30 * FPS)
        self.assertEqual((run.index, run.phase), (1, P.WAIT))

    def test_cuff_reading_is_checked_and_stored_on_the_frame_clock(self):
        run, log = runner(("Rest", P.REST, 1.0), ("Step", P.INTERVENTION, 1.0), ("Cuff R1", P.CUFF, 60.0))
        run.start(0)
        for frame in (300, 600):
            run.tick(frame)
        self.assertEqual(run.save_reading(700, 120, 80, 60), "err_phase")       # START not pressed yet
        run.space(1000)
        run.space(9000)
        self.assertEqual(run.phase, P.ENTRY)
        self.assertEqual(run.save_reading(9100, 80, 120, 60), "err_order")
        self.assertEqual(run.save_reading(9100, 230, 120, 60), "warn_unusual")
        self.assertEqual(log.readings, [])
        self.assertTrue(run.retry(9200))                                       # Omron error: failed attempt kept
        run.space(9300)
        run.space(17000)
        self.assertEqual(run.save_reading(17100, 132, 84, 71, note="radar_hr=70"), "")
        failed, good = log.readings
        self.assertEqual((failed["sbp"], failed["note"]), ("", "failed"))
        self.assertEqual((good["frame_start"], good["frame_end"], good["sbp"], good["dbp"], good["pr"]),
                         (9300, 17000, 132, 84, 71))
        self.assertEqual(good["condition"], "recovery")                        # after the intervention
        self.assertEqual(run.phase, P.DONE)

    def test_unusual_reading_needs_a_second_enter(self):
        run, log = runner(("Cuff B1", P.CUFF, 60.0))
        run.start(0)
        run.space(10)
        self.assertEqual(run.save_reading(500, 210, 100, 60), "warn_unusual")
        self.assertEqual(run.save_reading(600, 210, 100, 60, confirmed=True), "")
        self.assertIn("confirmed unusual", log.readings[0]["note"])

    def test_skip_back_and_pause(self):
        run, log = runner(("Rest", P.REST, 10.0), ("Radar S1", P.RADAR, 10.0), ("Cuff B1", P.CUFF, 60.0))
        run.start(0)
        self.assertTrue(run.pause(2 * FPS))
        run.tick(50 * FPS)                                        # paused: no time passes
        self.assertEqual(run.index, 0)
        run.pause(52 * FPS)
        run.tick(59 * FPS)
        self.assertEqual(run.index, 0)                            # 9 s of 10 used
        run.tick(60 * FPS)
        self.assertEqual(run.index, 1)
        run.space(61 * FPS)
        self.assertFalse(run.pause(62 * FPS))                     # not while a segment is counted in
        run.skip(63 * FPS)
        self.assertEqual((run.index, run.status[1]), (2, "skipped"))
        run.back(64 * FPS)
        run.space(65 * FPS)
        for frame in range(65 * FPS, 80 * FPS, 20):
            run.tick(frame)
        self.assertEqual([row["status"] for row in log.steps], ["done", "skipped", "skipped", "repeated"])
        run.finish(81 * FPS)
        self.assertEqual(run.phase, P.DONE)

    def test_plan_file_round_trip_and_builtin_plans(self):
        steps = P.builtin_plan("step", texts("vi"))
        self.assertEqual(len(steps), 14)
        self.assertEqual([s.type for s in steps].count(P.CUFF), 7)
        self.assertEqual(len(P.builtin_plan("rest", texts("en"))), 8)
        with tempfile.TemporaryDirectory() as tmp:
            P.write_plan(Path(tmp) / "plan.csv", steps)
            self.assertEqual(P.read_plan(Path(tmp) / "plan.csv"), steps)
            (Path(tmp) / "bad.csv").write_text("step,name,type,duration_s,prompt\n1,X,nap,10,\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                P.read_plan(Path(tmp) / "bad.csv")


    def test_the_set_up_check_is_a_step_that_waits_for_the_window(self):
        run, log = runner(("Position", P.POSITION, 30.0), ("Rest", P.REST, 300.0))
        run.start(100)
        self.assertEqual((run.step.type, run.phase), (P.POSITION, P.WAIT))
        run.tick(100 + 600 * FPS)                                 # it never runs out by itself
        self.assertEqual(run.space(5000), P.WAIT)                 # and Space alone does not pass it
        run.pause(5100)
        self.assertFalse(run.position_ok(5200, "x"))              # not while paused
        run.pause(5300)
        self.assertTrue(run.position_ok(6000, "45.0 cm"))         # the window says: in position
        self.assertEqual((run.step.name, run.phase), ("Rest", P.RUN))
        self.assertEqual((log.steps[0]["type"], log.steps[0]["status"]), (P.POSITION, "done"))
        self.assertEqual([value for kind, _, value, _ in log.events if kind == "position_ok"], ["45.0 cm"])
        self.assertFalse(run.position_ok(6100))                   # only a position step can be passed this way
        steps = P.builtin_plan("step", texts("en"), True)
        self.assertEqual((len(steps), steps[0].type, steps[1].type), (15, P.POSITION, P.REST))
        self.assertEqual(len(P.builtin_plan("step", texts("en"))), 14)

    def test_five_minutes_with_the_omron_numbers_on_paper(self):
        steps = P.builtin_plan("5min", texts("vi"))
        self.assertEqual([(s.name, s.type, s.duration_s) for s in steps],
                         [("Omron 1", P.CUFF, 60), ("Radar 5 phút", P.RADAR, 300), ("Omron 2", P.CUFF, 60)])
        self.assertEqual(P.protocol("5min"), "omron_radar5min_v1")
        self.assertEqual(P.builtin_plan("5min", texts("vi"), position=True)[0].type, P.POSITION)
        log = Log()
        run = P.PlanRunner(steps, FPS, log, entry_later=True)
        run.start(0)
        run.space(1000)                                            # START pressed on the Omron
        self.assertEqual(run.phase, P.INFLATE)
        run.space(1000 + 38 * FPS)                                 # the Omron shows its numbers: written on paper
        end = 1000 + 38 * FPS
        self.assertEqual((run.step.name, run.phase), ("Radar 5 phút", P.COUNT))     # no typing, no Space for the radar
        self.assertEqual(log.readings[0] | {"condition": ""}, {
            "reading_id": 1, "step": 1, "name": "Omron 1", "t_start_s": 5.0, "t_end_s": 43.0, "frame_start": 1000,
            "frame_end": end, "sbp": "", "dbp": "", "pr": "", "condition": "", "note": "to be typed after the session"})
        frame = end
        while run.step is not None and run.step.type == P.RADAR:
            frame += 7                                             # ticks do not fall on the marks
            run.tick(frame)
        self.assertEqual(log.frames("record_start"), [end + int(P.CUFF_GUARD_S * FPS)])   # exactly 5 s after the numbers
        radar = log.steps[1]
        self.assertEqual((radar["frame_start"], radar["frame_end"] - radar["frame_start"]),
                         (end + 5 * FPS, 300 * FPS))
        self.assertEqual(run.step.name, "Omron 2")
        self.assertEqual(run.phase, P.WAIT)                        # the second reading waits for its own Space
        run.retry(frame)                                           # nothing to retry before START
        run.space(frame + FPS)
        self.assertTrue(run.retry(frame + 10 * FPS))               # the Omron showed an error
        run.space(frame + 12 * FPS)
        run.space(frame + 50 * FPS)
        self.assertEqual(run.phase, P.DONE)
        self.assertEqual([(r["name"], r["note"]) for r in log.readings],
                         [("Omron 1", "to be typed after the session"), ("Omron 2", "failed"),
                          ("Omron 2", "to be typed after the session")])
        self.assertEqual(log.readings[2]["frame_end"], frame + 50 * FPS)
        # the old way: a radar step after a reading still waits for Space
        run, log = runner(("Cuff", P.CUFF, 60), ("Radar", P.RADAR, 10))
        run.start(0)
        run.space(10)
        run.space(20)
        self.assertEqual(run.phase, P.ENTRY)

    def test_b1_records_the_nine_positions_in_an_order_drawn_for_each_participant(self):
        order = P.b1_order(12345)
        self.assertEqual(sorted(order), sorted(P.B1_POINTS))                     # every position exactly once
        self.assertEqual(order, P.b1_order(12345))                               # the seed in meta.json makes it again
        self.assertGreater(len({tuple(P.b1_order(seed)) for seed in range(20)}), 1)
        steps = P.builtin_plan("b1", texts("vi"), position=True, order=order)    # never with the set-up check
        self.assertEqual([s.type for s in steps], [P.CUFF, P.RADAR] * 9 + [P.CUFF])
        self.assertEqual([s.name for s in steps[:2]] + [steps[-1].name], ["Omron 1", f"Radar 1 · {order[0]}", "Omron 10"])
        self.assertEqual([P.b1_point(s) for s in steps if s.type == P.RADAR], order)
        self.assertEqual({s.duration_s for s in steps if s.type == P.RADAR}, {P.B1_RADAR_S})
        self.assertEqual(P.B1_RADAR_S, 240)
        self.assertIn(order[0], steps[0].prompt)                                 # the Omron step says where the radar goes
        self.assertEqual(P.b1_point(steps[0]), "")
        self.assertEqual(P.protocol("b1"), "b1_nine_positions_v1")
        self.assertEqual([P.b1_point(s) for s in P.builtin_plan("b1", texts("en")) if s.type == P.RADAR], list(P.B1_POINTS))
        log = Log()                                                              # Omron as in the 5-minute plan, at every position
        run = P.PlanRunner(steps, FPS, log, entry_later=True)
        run.start(0)
        frame = 0
        for k, point in enumerate(order, 1):
            run.space(frame + FPS)                                               # START pressed on the Omron
            frame += 40 * FPS
            run.space(frame)                                                     # its numbers: on paper
            self.assertEqual((run.step.name, run.phase), (f"Radar {k} · {point}", P.COUNT))   # no Space for the radar
            while run.step.type == P.RADAR:
                frame += 7
                run.tick(frame)
        self.assertEqual((run.step.name, run.phase), ("Omron 10", P.WAIT))
        run.space(frame + FPS)
        run.space(frame + 40 * FPS)
        self.assertEqual(run.phase, P.DONE)
        self.assertEqual([r["name"] for r in log.readings], [f"Omron {k}" for k in range(1, 11)])
        radar = [row for row in log.steps if row["type"] == P.RADAR]
        self.assertEqual([row["frame_end"] - row["frame_start"] for row in radar], [240 * FPS] * 9)
        self.assertEqual(log.frames("record_start")[0], 40 * FPS + int(P.CUFF_GUARD_S * FPS))

    def test_the_numbers_on_paper_are_put_into_the_rows_after_the_session(self):
        with tempfile.TemporaryDirectory() as tmp:
            steps = P.builtin_plan("5min", texts("en"))
            store = SessionStore(Path(tmp), "five", RadarConfig.from_file(CFG), {"subject": "S050"}, steps, {"screen_hidden": False})
            run = P.PlanRunner(steps, FPS, StoreSink(store), entry_later=True)
            run.start(0)
            run.space(100)
            run.space(100 + 40 * FPS)
            frame = 100 + 40 * FPS
            while run.step.type == P.RADAR:
                frame += FPS
                run.tick(frame)
            second = frame + FPS
            run.space(second)
            run.space(second + 40 * FPS)
            self.assertEqual(run.phase, P.DONE)
            store.close()
            self.assertEqual([r["sbp"] for r in load_session(store.path).readings], ["", ""])
            rows = store.fill_readings({1: (121, 79, 66), 2: (118, 77, 64)})     # after close
            self.assertTrue(all(r["entered"] for r in rows))
            session = load_session(store.path)
            self.assertEqual([(r["sbp"], r["dbp"], r["pr"], r["frame_start"], r["screen_hidden"]) for r in session.readings],
                             [(121, 79, 66, 100, 0), (118, 77, 64, second, 0)])
            self.assertFalse((store.path / "bp_readings.csv.tmp").exists())

    def test_the_plan_with_c1_and_c2_is_the_first_one_and_the_older_plans_are_as_they_were(self):
        self.assertEqual(P.BUILTIN_PLANS, ("calib", "step", "rest", "handgrip", "5min", "b1"))      # the first is what the window offers
        self.assertEqual(P.BUILTIN_PLANS, cli.BUILTIN_PLAN_NAMES)
        en, vi = P.builtin_plan("calib", texts("en")), P.builtin_plan("calib", texts("vi"))
        self.assertEqual([s.name for s in en],
                         ["Rest", "Cuff C1", "Rest 1 min", "Cuff C2", "Rest after C2", "Radar S1", "Cuff B1", "Radar S2", "Cuff B2",
                          "Step test", "Cuff R1", "Radar S3", "Cuff R2", "Radar S4", "Cuff R3", "Radar S5", "Cuff R4"])
        self.assertEqual([(s.type, s.duration_s) for s in en[:6]],
                         [(P.REST, 300), (P.CUFF, 60), (P.REST, 60), (P.CUFF, 60), (P.REST, 60), (P.RADAR, 60)])   # C1, a minute, C2, a minute
        self.assertEqual({en[0].prompt, en[2].prompt, en[4].prompt}, {texts("en")["prompt_rest"]})   # the same words at every rest
        self.assertEqual((en[9].type, en[9].duration_s), (P.INTERVENTION, 180))
        self.assertEqual([s.type for s in en].count(P.RADAR), 5)
        self.assertEqual((vi[0].name, vi[2].name, vi[4].name, vi[9].name),
                         ("Nghỉ", "Nghỉ 1 phút", "Nghỉ sau C2", "Bước bục"))                 # its own name in both languages
        self.assertEqual([s.name for s in vi if s.type in (P.CUFF, P.RADAR)], [s.name for s in en if s.type in (P.CUFF, P.RADAR)])
        placed = P.builtin_plan("calib", texts("en"), True)
        self.assertEqual((len(placed), placed[0].type, [s.name for s in placed[1:]]), (18, P.POSITION, [s.name for s in en]))
        self.assertEqual((P.protocol("calib"), P.protocol("step"), P.protocol("my_plan.csv")),
                         ("wavebp_sbpdbp_v1", "step", "my_plan.csv"))
        tail = ["Cuff R1", "Radar S3", "Cuff R2", "Radar S4", "Cuff R3", "Radar S5", "Cuff R4"]
        head = ["Rest", "Cuff B1", "Radar S1", "Cuff B2", "Radar S2", "Cuff B3"]
        self.assertEqual([s.name for s in P.builtin_plan("step", texts("en"))], head + ["Step test"] + tail)
        self.assertEqual([s.name for s in P.builtin_plan("handgrip", texts("en"))], head + ["Hand grip"] + tail)
        self.assertEqual([s.name for s in P.builtin_plan("rest", texts("en"))], head + ["Radar S3", "Cuff B4"])
        self.assertEqual([s.duration_s for s in P.builtin_plan("handgrip", texts("en"))], [300, 60, 60, 60, 60, 60, 120] + [60] * 7)


class SettingsTest(unittest.TestCase):
    """Implementation plan A1 / A2: which radar configurations may be recorded, and which phase
    calibration a session names."""

    def test_the_project_settings_allow_the_two_decided_configurations(self):
        settings = S.load(ROOT / "recorder_settings.json")
        sha_v2 = "fa96862d718139eaf582cc17b86cbae8a9d2fef9fe723c741fcd2d3ec0493d4f"     # configs/IWR6843AOP_BP_RawADC_v2_candidate.cfg, 2026-10-14
        self.assertEqual(set(settings.allowed), {SHA_BASE, SHA_WAVEBP, sha_v2})
        self.assertEqual(config_sha256(RadarConfig.from_file(ROOT / "configs" / "IWR6843AOP_BP_RawADC_v2_candidate.cfg")), sha_v2)
        for path, sha in ((CFG, SHA_BASE), (WAVEBP_CFG, SHA_WAVEBP)):
            cfg = RadarConfig.from_file(path)
            self.assertEqual((config_sha256(cfg), prepare.config_sha256(cfg)), (sha, sha))     # one name in both parts
            self.assertTrue(settings.allows(sha))
        self.assertFalse(settings.allows(config_sha256(synthetic.config("old", 0))))        # the chirp of 2026-10-05
        parser = argparse.ArgumentParser()
        cli.COMMANDS["recorder"].arguments(parser)
        self.assertEqual((parser.get_default("settings"), parser.get_default("phase_calib"), parser.get_default("no_live_qc")),
                         (S.DEFAULT_FILE, None, False))
        self.assertTrue((ROOT / S.DEFAULT_FILE).exists())

    def test_a_settings_file_that_cannot_be_used_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "settings.json"
            with self.assertRaisesRegex(S.SettingsError, "No such file"):
                S.load(path)
            for text in ("{", "[]", "{}", json.dumps({S.ALLOWED_KEY: {}}), json.dumps({S.ALLOWED_KEY: [SHA_BASE]}),
                         json.dumps({S.ALLOWED_KEY: {"3e88fcf8": "a short hash"}}),
                         json.dumps({S.ALLOWED_KEY: {SHA_BASE.upper(): "upper case"}}),
                         json.dumps({S.ALLOWED_KEY: {SHA_BASE: ""}, S.THROTTLE_KEY: -1}),
                         json.dumps({S.ALLOWED_KEY: {SHA_BASE: ""}, S.CALIB_DIR_KEY: 3})):
                path.write_text(text, encoding="utf-8")
                with self.assertRaises(S.SettingsError, msg=text):
                    S.load(path)
            path.write_text(json.dumps({S.ALLOWED_KEY: {SHA_BASE: "the baseline"}}), encoding="utf-8")
            settings = S.load(path)
            self.assertEqual((settings.allowed, settings.calib_dir, settings.qc_throttle_s),
                             ({SHA_BASE: "the baseline"}, None, Q.THROTTLE_S))
            self.assertEqual((settings.allows(SHA_BASE), settings.allows(SHA_WAVEBP)), (True, False))
        self.assertTrue(S.load(None).allows(SHA_WAVEBP))             # a program without a settings file: no list

    def test_the_phase_calibration_a_session_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "calibration"
            self.assertEqual(S.choose_calibration(SHA_WAVEBP, folder=folder), (None, None, folder))      # no folder yet
            old = calibration_file(folder, "calib_20261001_1", SHA_WAVEBP, "2026-10-01T09:00:00")
            new = calibration_file(folder, "calib_20261008_1", SHA_WAVEBP, "2026-10-08T09:00:00")
            base = calibration_file(folder, "calib_20261009_1", SHA_BASE, "2026-10-09T09:00:00")
            (folder / "notes.json").write_text('{"about": "not a calibration"}', encoding="utf-8")
            os.utime(old, (time.time() + 60, time.time() + 60))      # touched last: the time in the file decides
            self.assertEqual(S.choose_calibration(SHA_WAVEBP, folder=folder), (new.as_posix(), "calib_20261008_1", folder))
            self.assertEqual(S.choose_calibration(SHA_BASE, folder=folder), (base.as_posix(), "calib_20261009_1", folder))
            self.assertEqual(S.choose_calibration("0" * 64, folder=folder), (None, None, folder))        # none of this cfg
            self.assertEqual(S.choose_calibration(SHA_WAVEBP, old, folder)[:2], (old.as_posix(), "calib_20261001_1"))
            with self.assertRaisesRegex(ValueError, "is for radar configuration 9935c165"):
                S.choose_calibration(SHA_WAVEBP, base, folder)       # --phase-calib of another configuration
            for bad in (folder / "none.json", folder / "notes.json"):
                with self.assertRaises(ValueError, msg=bad.name):
                    S.choose_calibration(SHA_WAVEBP, bad, folder)


class ProtocolTest(unittest.TestCase):
    """Implementation plan A4 / A5: a session of the plan with C1 and C2, as train_RF-BP/make_labels.py reads it."""
    # C1, C2, B1, B2, R1, R2, R3, R4
    READINGS = [(118, 76, 64), (122, 78, 66), (120, 80, 65), (121, 79, 66), (140, 82, 96), (131, 80, 84), (126, 79, 76),
                (122, 78, 70)]

    def test_a_session_of_the_calib_plan_gives_its_calibration_reading_and_labels(self):
        make_labels = prepare.make_labels_module()                    # the sibling folder's file, imported, not copied
        steps, gap, after = P.builtin_plan("calib", texts("en")), texts("en")["step_gap"], texts("en")["step_after_c2"]
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(Path(tmp), "20261008_S020_lan1", RadarConfig.from_file(WAVEBP_CFG), {"subject": "S020"}, steps,
                                 {"screen_hidden": True})
            store.last_index = run_plan(P.PlanRunner(steps, FPS, StoreSink(store)), self.READINGS)
            store.close()                                             # labels need no radar frame, only how many there were
            (store.path / "adc_data.bin").unlink()
            header = (store.path / "bp_readings.csv").read_text(encoding="utf-8").splitlines()[0]
            tables, rows = make_labels.read(store.path), make_labels.pieces(store.path)
        self.assertTrue(header.endswith(",condition,note,screen_hidden,entered"), header)       # one more column, at the end
        self.assertEqual([(r["reading_id"], r["name"], r["screen_hidden"]) for _, r in tables.readings],
                         [(i, f"Cuff {name}", 1) for i, name in enumerate(("C1", "C2", "B1", "B2", "R1", "R2", "R3", "R4"), 1)])
        self.assertEqual(make_labels.calibration(tables), (120.0, 77.0, ("1", "2")))    # C = mean of C1 and C2
        by_name = {row["name"]: row for row in rows}
        self.assertEqual([row["name"] for row in rows],
                         [f"Rest m{k}" for k in range(1, 6)] + [f"{gap} m1", f"{after} m1"]
                         + [f"Radar S{k}" for k in range(1, 6)])
        between = by_name[f"{gap} m1"]                                # the minute between C1 and C2: one piece
        self.assertEqual((between["part"], between["frame_end"] - between["frame_start"], between["readings_used"],
                          between["uses_first_reading"], between["tier"]), ("rest", 60 * FPS, "1;2", 1, "B"))
        s_cal = by_name[f"{after} m1"]                                # the minute right after C2 (S_cal): C2 before, B1 after
        self.assertEqual((s_cal["part"], s_cal["frame_end"] - s_cal["frame_start"], s_cal["readings_used"],
                          s_cal["uses_first_reading"], s_cal["tier"]), ("rest", 60 * FPS, "2;3", 0, "A"))
        first = by_name["Radar S1"]                                   # ... and the first radar step has C2 before it
        self.assertEqual((first["sbp_head"], first["dbp_head"], first["pr_head"], first["sbp_tail"], first["readings_used"],
                          first["uses_first_reading"], first["tier"], first["part"]), (122, 78, 66, 120, "2;3", 0, "A", "baseline"))
        self.assertEqual((by_name["Radar S2"]["readings_used"], by_name["Radar S3"]["readings_used"],
                          by_name["Radar S3"]["part"], by_name["Radar S3"]["dynamic"]), ("3;4", "5;6", "recovery", 1))
        self.assertEqual(tables.meta["recorder_version"], recorder_version())
        self.assertRegex(recorder_version(), r"^radarpipe \d+\.\d+\.\d+\+[0-9a-f]{12}$")


class DataTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = RadarConfig.from_file(CFG)
        cls.blocks = [chest_frames(cls.cfg, first, 40) for first in range(0, 24 * FPS, 40)]       # 24 s, made once

    def test_the_review_puts_radar_omron_and_h10_on_one_time_axis(self):
        from radarpipe.h10 import sync
        from radarpipe.recorder import timeline as T
        from radarpipe.recorder.review import ReviewWindow
        steps = [P.Step(1, "Omron 1", P.CUFF, 60), P.Step(2, "Radar", P.RADAR, 18), P.Step(3, "Omron 2", P.CUFF, 60)]
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(Path(tmp), "rv", self.cfg, {"subject": "S060", "operator": "Nhan"}, steps, {"screen_hidden": False})
            run = P.PlanRunner(steps, FPS, StoreSink(store), entry_later=True)
            run.start(0)
            run.space(10)
            run.space(110)                                         # the radar records from 110 + 5 s
            for frame in (f for block in self.blocks for f in block):    # 24 s of the test chest
                store.write_frame(frame, 1000.0 + frame.index / FPS)
                run.tick(frame.index)
                if frame.index in (4720, 4790):                    # Omron 2, after the radar's end at 4710
                    run.space(frame.index)
            self.assertEqual(run.phase, P.DONE)
            store.close()
            store.fill_readings({1: (120, 80, 70)})
            (store.path / "h10").mkdir()
            with (store.path / "h10" / "hr.csv").open("w", newline="", encoding="utf-8") as f:
                out = csv.DictWriter(f, fieldnames=sync.HR_COLUMNS)
                out.writeheader()
                out.writerow({"packet": 1, "radar_t_s": 10.0, "h10_hr_bpm": 71})
            session = load_session(store.path)
            rows = T.omron_rows(session)
            self.assertEqual([(r["name"], r["typed"]) for r in rows], [("Omron 1", True), ("Omron 2", False)])
            self.assertEqual((rows[0]["to_radar_s"], rows[1]["from_radar_s"]), (5.0, 10 / FPS))
            self.assertAlmostEqual(rows[0]["reading_s"], 110 / FPS - T.OMRON_S / 2)         # make_labels' reading time
            t_h10, hr_h10 = T.h10_series(store.path)
            self.assertEqual((list(t_h10), list(hr_h10)), ([10.0 - sync.REPORT_DELAY_S], [71.0]))
            timeline = T.compute(session)
            self.assertAlmostEqual(float(timeline["chest_m"]), 0.5, delta=0.05)
            self.assertAlmostEqual(float(np.ptp(timeline["disp_mm"])), 8.0, delta=1.5)      # the test chest breathes +-4 mm
            self.assertEqual(len(timeline["t_rate_s"]), 1)                     # one 20 s window in 24 s
            self.assertAlmostEqual(float(timeline["radar_hr_bpm"][0]), 72.0, delta=3.0)
            self.assertAlmostEqual(float(timeline["radar_rr_bpm"][0]), 15.0, delta=2.0)
            self.assertTrue((store.path / T.CACHE).exists())
            with mock.patch.object(T, "chest_channels", side_effect=AssertionError("not cached")):
                self.assertEqual(float(T.compute(session)["chest_m"]), float(timeline["chest_m"]))
            channels, first, lost = T.chest_channels(session)
            lost[1000:1200] = True                                 # 5 % of the window never came: no rates there
            with mock.patch.object(T, "chest_channels", return_value=(channels, first, lost)):
                gappy = T.compute(session, use_cache=False)
            self.assertTrue(np.isnan(gappy["radar_hr_bpm"][0]) and np.isnan(gappy["radar_rr_bpm"][0]))
            self.assertEqual((T.summary(session)["operator"], T.summary(session)["readings_typed"]), ("Nhan", 1))
            args = argparse.Namespace(out=str(tmp), lang="vi", session=str(store.path))
            window = ReviewWindow(args, confirm=lambda question: True)
            try:
                self.assertTrue(wait_until(lambda: window.timeline is not None, 30))
                self.assertIn("chưa nhập số Omron (1)", window.list.item(0).text())
                self.assertEqual(window.list.currentRow(), 0)                     # the open session is the chosen row
                self.assertEqual(window.table.rowCount(), 2)
                for column, value in zip((4, 5, 6), ("118", "76", "68")):
                    window.table.item(1, column).setText(value)
                window.save()
                self.assertNotIn("chưa nhập", window.list.item(0).text())
            finally:
                window.close()
            self.assertEqual([(r["sbp"], r["dbp"], r["pr"], r["frame_start"]) for r in load_session(store.path).readings],
                             [(120, 80, 70, 10), (118, 76, 68, 4720)])

    def test_synthetic_chest_gives_its_rates_distance_and_stillness(self):
        processor = Processor(self.cfg)
        processor.active = processor.want_rates = True            # as during a radar / Omron step
        for block in self.blocks:
            processor.push(block)
        processor.slow()
        snap = processor.snapshot()
        self.assertAlmostEqual(processor.breath_bpm, 15.0, delta=2.0)
        self.assertAlmostEqual(processor.heart_bpm, 72.0, delta=2.0)
        self.assertAlmostEqual(snap.range_cm, 50.0, delta=5.0)
        self.assertGreater(snap.confidence, 0.8)                  # one moving reflector: nearly all moving power
        self.assertAlmostEqual(snap.disp_pp_mm, 8.0, delta=2.0)   # the test chest breathes +-4 mm
        self.assertEqual(snap.motion, "still")
        self.assertEqual(snap.saturation, 0.0)
        self.assertEqual(processor.events.get()[0], "bin_change")
        self.assertFalse(hasattr(snap, "sbp"))                    # the Recorder never estimates blood pressure
        self.assertAlmostEqual(snap.peak_fs, max(snap.i_peak, snap.q_peak) / 32768)
        self.assertTrue(0.05 < snap.peak_fs < 0.5 and snap.rms > 1000)
        self.assertTrue(snap.tracking and snap.view is None and snap.data is None)       # no step open: no picture
        processor.lock_bin(snap.bin + 2)                          # the operator moves the chest bin by hand
        processor.slow()
        moved = processor.snapshot()
        self.assertEqual((moved.bin, moved.locked), (snap.bin + 2, True))

    def test_distance_and_direction_of_the_chest_and_setting_the_zero(self):
        self.addCleanup(calibration.use, None)
        calibration.use(None)
        places = ((0.45, 0.0, 0.0), (0.47, 10.0, -6.0), (0.60, -20.0, 15.0))
        scenes = {place: [placed_frames(self.cfg, first, 50, *place) for first in range(0, 4 * FPS, 50)] for place in places}

        def read(blocks, zero: bool = False):
            processor = Processor(self.cfg)
            processor.active = True
            for i, block in enumerate(blocks):
                processor.push(block)
                processor.zero_wanted = processor.zero_wanted or (zero and i == 8)     # the operator's button, 2 s in
                snap = processor.snapshot()
            return processor, snap

        for place, blocks in scenes.items():
            _, snap = read(blocks)
            self.assertAlmostEqual(snap.fine_m, place[0], delta=0.005)                 # to half a centimetre
            self.assertAlmostEqual(snap.azimuth_deg, place[1], delta=0.5)
            self.assertAlmostEqual(snap.elevation_deg, place[2], delta=0.5)
            self.assertGreater(snap.coherence, 0.95)
        idle = Processor(self.cfg)                                                      # not tracking: nothing is said
        idle.push(scenes[places[0]][0])
        self.assertTrue(np.isnan(idle.snapshot().fine_m) and idle.snapshot().coherence == 0.0)
        processor, _ = read(scenes[places[1]], zero=True)                               # "this is straight ahead"
        kinds = []
        while not processor.events.empty():
            kinds.append(processor.events.get()[0])
        self.assertIn("angle_zero", kinds)
        self.assertEqual(len(processor.zero), 12)                                       # a phase for each of the 12 antennas
        calibration.use(calibration.Calibration(0.0, dict(processor.zero)))
        _, snap = read(scenes[places[1]])                                               # the same place now reads 0 / 0
        self.assertAlmostEqual(snap.azimuth_deg, 0.0, delta=0.5)
        self.assertAlmostEqual(snap.elevation_deg, 0.0, delta=0.5)
        _, snap = read(scenes[places[0]])                                               # ... and another place its offset
        self.assertAlmostEqual(snap.azimuth_deg, -10.0, delta=0.7)
        self.assertAlmostEqual(snap.elevation_deg, 6.0, delta=0.7)

    def test_the_set_up_reading_follows_the_person_and_needs_somebody(self):
        self.addCleanup(calibration.use, None)
        calibration.use(None)

        def frames(first: int, seconds: float, range_m: float, amplitude: float = 2000.0) -> list:
            count = int(seconds * FPS)
            cube = synthetic.adc_cube(self.cfg, count, range_m=range_m, amplitude=amplitude, seed=first,
                                      displacement_mm=lambda t: breathing(t + first / FPS))
            data, bpf = synthetic.encode_2lane(cube, self.cfg.sample_swap == 1), self.cfg.bytes_per_frame
            return [Frame(first + k, data[k * bpf:(k + 1) * bpf], 0) for k in range(count)]

        def readings(stream: list, zero_at: int | None = None) -> tuple:
            processor, out = Processor(self.cfg), []
            processor.active = True
            for block in range(len(stream) // 50):                  # as the engine: a snapshot every 0.25 s
                processor.push(stream[50 * block:50 * block + 50])
                if block % 8 == 7:
                    processor.slow()
                processor.zero_wanted = processor.zero_wanted or block == zero_at
                out.append(processor.snapshot().fine_m * 100)
            return processor, np.array(out)

        # the chair slides from 63 cm to 38 cm, beyond the body's own bins around the tracked one: never "40-50 cm"
        _, cm = readings(frames(0, 6.0, 0.63) + frames(6 * FPS, 4.0, 0.38))
        after = cm[24:]
        self.assertFalse(np.any((after >= 40) & (after <= 50)), after)
        self.assertTrue(np.all(np.abs(after[-4:] - 38.0) < 0.5), after)
        self.assertTrue(np.all(np.abs(cm[8:24] - 63.0) < 0.5), cm[:24])
        # ... and away from the radar, 45 cm to 62 cm: seen within 2.5 s
        _, cm = readings(frames(0, 6.0, 0.45) + frames(6 * FPS, 4.0, 0.62))
        self.assertTrue(np.all(cm[34:] > 50), cm[24:])
        # nobody there (noise only): no distance, and "set as straight ahead" takes no zero
        processor, cm = readings(frames(0, 6.0, 0.45, amplitude=0.0), zero_at=12)
        self.assertTrue(np.all(np.isnan(cm[4:])), cm)
        kinds = []
        while not processor.events.empty():
            kinds.append(processor.events.get()[0])
        self.assertEqual((processor.zero, processor.zero_wanted, "angle_zero" in kinds), ({}, False, False))

    def test_nothing_is_computed_until_it_is_wanted(self):
        processor = Processor(self.cfg)
        for block in self.blocks[:10]:
            processor.push(block)
        processor.slow()
        idle = processor.snapshot()
        self.assertEqual((idle.tracking, idle.bin, processor.count), (False, -1, 0))     # no range FFT, no history
        self.assertTrue(idle.peak_fs > 0.05 and idle.loss == 0.0)                         # the ADC level is always known
        self.assertIsNone(idle.heart_bpm)

    def test_every_pipeline_step_has_its_picture_while_it_is_open(self):
        processor = Processor(self.cfg)
        expected = {"adc": ("adc", "map", "state", "trend_peak"), "fft": ("range_m", "profile_db", "peak_bin"),
                    "target": ("waterfall_db", "moving_m", "moving_db", "own_m"), "phase": ("iq", "radius", "phase_rad"),
                    "displacement": ("t_s", "disp_mm"), "vitals": ("freqs", "breath_spectrum", "heart_mm"), "bp": ()}
        self.assertEqual(tuple(expected), VIEWS)
        for view, keys in expected.items():
            processor.view = view                                 # the explorer opens this step
            for block in self.blocks[:65]:                        # 13 s: the history starts again for every step
                processor.push(block)
            processor.slow()
            snap = processor.snapshot()
            self.assertEqual(snap.view, view)
            for key in keys:
                self.assertIn(key, snap.data)
        processor.view = "adc"
        processor.push(self.blocks[65])
        raw = processor.snapshot().data
        self.assertEqual((raw["adc"].shape, raw["map"].shape), ((self.cfg.num_samples,), (100, self.cfg.num_samples)))
        self.assertEqual(int((raw["state"] == 2).sum()), 0)       # no lost frame in the map
        processor.view = None                                     # the explorer is closed again
        processor.push(self.blocks[66])
        self.assertEqual(processor.count, 0)
        self.assertIsNone(processor.snapshot().data)

    def test_somebody_else_in_range_is_reported_and_the_subject_stays_the_nearest(self):
        other = lambda t: 6.0 * np.sin(2 * np.pi * 0.41 * t + 1.0)       # a second person, own rhythm, 1.3 m away
        processor, snap, reported = watch(self.cfg, [(0.5, breathing), (1.3, other)])
        self.assertAlmostEqual(snap.range_cm, 50.0, delta=5.0)          # the nearest strong mover is the subject
        self.assertTrue(reported and snap.intruder)
        self.assertAlmostEqual(snap.other_m, 1.3, delta=0.1)
        self.assertLess(snap.other_copy, 0.7)
        kinds = []
        while not processor.events.empty():
            kinds.append(processor.events.get()[0])
        self.assertIn("intruder_start", kinds)                          # written to events.csv with its frame

    def test_one_person_and_their_own_reflection_are_not_an_intruder(self):
        _, snap, reported = watch(self.cfg, [(0.5, breathing)])
        self.assertFalse(reported or snap.intruder)
        # a multipath copy: the same motion seen again 0.8 m farther (via a wall), nearly as strong
        _, snap, reported = watch(self.cfg, [(0.5, breathing), (1.3, breathing)])
        self.assertFalse(reported)
        self.assertGreater(snap.other_copy, 0.7)

    def test_an_arm_in_front_of_the_subject_is_reported(self):
        arm = lambda t: 10.0 * np.sin(2 * np.pi * 0.9 * t)               # something waving 15 cm from the radar
        _, snap, reported = watch(self.cfg, [(0.5, breathing), (0.15, arm)])
        self.assertAlmostEqual(snap.range_cm, 50.0, delta=5.0)          # 15 cm is in front of the chest gate
        self.assertTrue(reported)
        self.assertLess(snap.other_m, snap.range_m)

    def test_lost_frames_are_flagged_and_hide_the_rates(self):
        processor = Processor(self.cfg)
        processor.active = processor.want_rates = True
        processor.view = "adc"
        for first, frames in zip(range(0, 12 * FPS, 40), self.blocks):
            if first >= 11 * FPS:
                frames = [Frame(f.index, f.data, 100) for f in frames[::2]]     # every other frame gone, rest damaged
            processor.push(frames)
        processor.slow()
        snap = processor.snapshot()
        self.assertGreater(snap.loss, 0.02)
        self.assertIsNone(processor.heart_bpm)
        lost = snap.data["state"] == 2
        self.assertTrue(lost.any() and not lost.all())            # lost frames are rows of the raw-ADC map

    def test_session_folder_keeps_frame_offsets_across_a_hole(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(Path(tmp), "hole", self.cfg, {"subject": "S007"}, P.builtin_plan("rest", texts("vi")))
            frames = self.blocks[0][:30]
            for frame in frames[:10] + frames[20:]:               # frames 10..19 never arrive
                store.write_frame(frame, 1000.0 + frame.index / FPS)
            store.event("note", 25, "cough", 1)
            store.reading({"reading_id": 1, "step": 2, "name": "Cuff B1", "frame_start": 3, "frame_end": 9,
                           "sbp": 121, "dbp": 78, "pr": 66})
            store.close()
            session = load_session(store.path)
            self.assertEqual(session.num_frames, 30)
            self.assertEqual(session.meta["gaps"], [[10, 10]])
            self.assertEqual(session.meta["bytes_missing"], 10 * self.cfg.bytes_per_frame)
            self.assertTrue(session.meta["clean_exit"])
            self.assertEqual(session.adc(20, 22).shape, (2, 12, 4, self.cfg.num_samples))
            self.assertEqual((session.recording.path / "adc_data.bin").read_bytes()[25 * store.bpf:26 * store.bpf],
                             frames[25].data)
            self.assertEqual(int((session.frame_times != session.frame_times).sum()), 10)      # NaN where no frame came
            self.assertEqual((session.readings[0]["sbp"], session.events[0]["value"]), (121, "cough"))
            self.assertEqual(session.frames_of(session.readings[0]), (3, 10))
            self.assertEqual(len(session.plan), 8)

    def test_the_frame_clock_of_the_first_packets_is_kept_as_in_the_data_recorder(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(Path(tmp), "clock", self.cfg, {"subject": "S007"}, P.builtin_plan("rest", texts("vi")))
            frames = self.blocks[0][:30]
            for frame in frames[:10] + frames[20:]:               # frames 10..19 never arrive
                store.write_frame(Frame(frame.index, frame.data, 0, 500.0 + frame.index / FPS), 1000.0 + frame.index / FPS)
            store.close()
            table = np.loadtxt(store.path / "frame_clock.csv", delimiter=",", skiprows=1, ndmin=2)
            self.assertEqual(table[:, 0].astype(int).tolist(), list(range(10)) + list(range(20, 30)))
            self.assertAlmostEqual(table[25 - 10, 1], 500.0 + 25 / FPS, places=5)
            clock = load_session(store.path).meta["frame_clock"]
            self.assertEqual((clock["file"], clock["frames_stamped"]), ("frame_clock.csv", 20))
            self.assertAlmostEqual(clock["frame0_pc_perf_s"], 500.0, delta=1e-4)
            self.assertEqual(load_session(store.path).meta["h10"], {"attached": False})
            # frames from a file carry no clock: no table, and meta.json says why
            store = SessionStore(Path(tmp), "file", self.cfg, {"subject": "S007"}, P.builtin_plan("rest", texts("vi")))
            for frame in frames:
                store.write_frame(frame, 1000.0 + frame.index / FPS)
            store.close()
            self.assertFalse((store.path / "frame_clock.csv").exists())
            self.assertIsNone(load_session(store.path).meta["frame_clock"]["file"])

    def test_folder_name_follows_the_template_and_counts_the_runs(self):
        when = datetime(2026, 10, 5, 9, 30, 15)
        with tempfile.TemporaryDirectory() as tmp:
            root, usual = Path(tmp), "{date}_{subject}_lan{n}"
            self.assertEqual(folder_name(usual, root, " Nguyen Van A ", when), "20261005_Nguyen Van A_lan1")
            (root / "20261005_Nguyen Van A_lan1").mkdir()
            self.assertEqual(folder_name(usual, root, "Nguyen Van A", when), "20261005_Nguyen Van A_lan2")
            self.assertEqual(folder_name("{subject}/{date}:{time}", root, "S001", when), "S001_20261005_093015")
            (root / "S001_20261005_093015").mkdir()
            self.assertEqual(folder_name("{subject}/{date}:{time}", root, "S001", when), "S001_20261005_093015_2")
            with self.assertRaises(ValueError):
                folder_name("{date}_{patient}", root, "S001", when)

    def test_engine_stores_every_frame_and_the_file_plays_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = SessionStore(Path(tmp), "run", self.cfg, {"subject": "S001"}, P.builtin_plan("rest", texts("vi")))
            three_seconds = [frame for block in self.blocks[:15] for frame in block]
            engine = Engine(ListSource(self.cfg, three_seconds), Processor(self.cfg), store)
            engine.start()
            deadline = time.time() + 30
            while not (engine.source.finished and engine.source.queue.empty()) and time.time() < deadline:
                time.sleep(0.05)
            engine.stop()
            self.assertEqual((store.frames, store.missing_bytes, store.skipped_frames), (3 * FPS, 0, 0))
            self.assertEqual((store.path / "adc_data.bin").stat().st_size, 3 * FPS * self.cfg.bytes_per_frame)
            review = Engine(FileSource(load_session(store.path).recording), Processor(self.cfg))
            review.processor.active = True
            review.start()
            review.source.seek(3 * FPS - 1)
            deadline = time.time() + 30
            while review.processor.last_index < 3 * FPS - 1 and time.time() < deadline:
                time.sleep(0.05)
            review.stop()
            self.assertEqual(review.processor.count, 3 * FPS)     # review skips nothing
            self.assertAlmostEqual(review.processor.snapshot().range_cm, 50.0, delta=5.0)

    # ------------------------------------------------------------------ the check of a radar step right after it
    QC_PLAN = [P.Step(1, "Cuff B1", P.CUFF, 60.0), P.Step(2, "Radar S1", P.RADAR, 10.0), P.Step(3, "Cuff B2", P.CUFF, 60.0),
               P.Step(4, "Step test", P.INTERVENTION, 180.0), P.Step(5, "Cuff R1", P.CUFF, 60.0)]
    RADAR_STEP = {"step": 2, "name": "Radar S1", "type": P.RADAR, "frame_start": 2 * FPS, "frame_end": 12 * FPS, "status": "done"}

    def recording_session(self, root: Path, name: str, missing=()) -> SessionStore:
        """A session folder that is still being written: 13 s of the test chest in adc_data.bin
        (the frames `missing` never arrived), the store open as while the radar records."""
        store = SessionStore(root, name, self.cfg, {"subject": "S030"}, self.QC_PLAN)
        for block in self.blocks[:65]:
            for frame in block:
                if frame.index not in missing:
                    store.write_frame(frame, 1000.0 + frame.index / FPS)
        return store

    def test_a_radar_step_is_checked_in_the_file_and_the_next_reading_completes_it(self):
        t, answers = texts("en"), queue.Queue()
        with tempfile.TemporaryDirectory() as tmp:
            store = self.recording_session(Path(tmp), "checked")
            try:
                qc = Q.LiveQC(store, self.QC_PLAN, 0.50, lambda *answer: answers.put(answer), throttle_s=0.0)
                qc.reading(1, 72)                                 # the Omron before the step (the test chest beats 72 /min)
                qc.step_done(self.RADAR_STEP)
                self.assertEqual([(r["step"], r["name"], r["pr_before"], r["qc_pass"], r["reasons"])
                                  for r in load_session(store.path).qc], [(2, "Radar S1", 72, "", "pending")])
                self.assertEqual((Q.verdict(qc.latest_row()), Q.line(qc.latest_row(), t)),
                                 ("pending", "QC Radar S1: checking the recorded frames…"))
                step, run, found = answers.get(timeout=120)       # the worker thread has read the 10 s from the file
                self.assertIsInstance(found, dict, found)
                self.assertEqual(Q.with_pulses(found, 72, None), found)       # the rule done again: what step_qc said
                self.assertFalse(qc.result(step, run + 1000, found))          # an answer nobody waits for changes nothing
                self.assertTrue(qc.result(step, run, found))
                row = qc.latest_row()
                self.assertEqual(tuple(row), QC_COLUMNS)
                self.assertEqual({k: row[k] for k in ("frame_start", "frame_end", "frames", "frames_expected", "lost_frames",
                                                      "chest_bin", "laser_m", "adc_at_limit", "pr_before", "pr_after")},
                                 {"frame_start": 400, "frame_end": 2400, "frames": 2000, "frames_expected": 2000,
                                  "lost_frames": 0, "chest_bin": self.cfg.range_bin(0.50), "laser_m": 0.5, "adc_at_limit": 0,
                                  "pr_before": 72.0, "pr_after": ""})
                self.assertAlmostEqual(row["chest_m"], 0.50, delta=self.cfg.range_resolution_m)
                self.assertAlmostEqual(row["hr_bpm"], 72.0, delta=3.0)
                self.assertTrue(1000 < row["adc_peak"] < 32767)
                self.assertEqual([row[k] for k in ("qc_frames", "qc_chest_bin", "qc_adc", "qc_hr", "qc_pass", "reasons")],
                                 [1, 1, 1, 1, 1, ""])
                self.assertEqual((row["config_sha256"], row["calib_id"]), (config_sha256(self.cfg), ""))   # as meta.json: no calibration
                text = Q.line(row, t)
                self.assertTrue(text.startswith("QC Radar S1: PASS · frames 2000/2000 (lost 0) · chest 0.50 m (typed 0.50 m) · ADC"), text)
                self.assertRegex(text, r"at the limit · radar heart rate 7[0-4] /min \(Omron pulse 72 before, -- after\)$")
                self.assertEqual((Q.mark(row, t), Q.mark(row, texts("vi"))), ("PASS", "ĐẠT"))
                self.assertFalse(any(word in text.lower() for word in ("mmhg", "sbp", "dbp", "sys", "dia")))   # no blood pressure
                qc.reading(3, 90)                                 # the Omron after the step says 90: 18 /min apart
                stored = load_session(store.path).qc              # ... and the file holds the same row
                self.assertEqual(stored, [qc.latest_row()])
                self.assertEqual([stored[0][k] for k in ("pr_before", "pr_after", "qc_frames", "qc_hr", "qc_pass", "reasons")],
                                 [72, 90, 1, 0, 0, "hr"])
                self.assertEqual((Q.verdict(stored[0]), Q.mark(stored[0], t)), ("fail", "FAIL hr"))
                self.assertIn("QC Radar S1: FAIL (hr) · frames 2000/2000", Q.line(stored[0], t))
                first_run = qc.rows()[0]
                qc.step_done({**self.RADAR_STEP, "status": "repeated"})        # recorded again: a row of its own, the first stays
                self.assertEqual(qc.latest_row()["reasons"], "pending")
                self.assertEqual([(r["step"], r["qc_pass"], r["reasons"]) for r in qc.rows()], [(2, 0, "hr"), (2, "", "pending")])
                self.assertEqual(qc.rows()[0], first_run)                     # nothing deleted, nothing relabelled
                self.assertTrue(qc.result(step, run, found))                  # the first run's answer is for the first run's row
                self.assertEqual((qc.rows()[0], qc.latest_row()["reasons"]), (first_run, "pending"))
                self.assertTrue(qc.result(*answers.get(timeout=120)))
                qc.reading(5, 150)                                # a reading after the step test is not this step's
                row = qc.latest_row()
                self.assertEqual((row["pr_before"], row["pr_after"], row["qc_hr"], row["qc_pass"]), (90.0, "", 0, 0))
                self.assertEqual(load_session(store.path).qc, qc.rows())      # one row per recording of the step: both are in the file
                self.assertEqual([r["frame_start"] for r in qc.rows()], [400, 400])
            finally:
                store.close()

    def test_lost_frames_fail_a_step_and_a_check_that_breaks_is_a_row_not_a_crash(self):
        t, answers = texts("en"), queue.Queue()
        with tempfile.TemporaryDirectory() as tmp:
            store = self.recording_session(Path(tmp), "lost", missing=range(1000, 1010))
            try:
                qc = Q.LiveQC(store, self.QC_PLAN, None, lambda *answer: answers.put(answer), throttle_s=0.0, wait_s=0.3)
                qc.step_done(self.RADAR_STEP)                     # no distance typed, no reading before
                self.assertTrue(qc.result(*answers.get(timeout=120)))
                row = qc.latest_row()
                self.assertEqual([row[k] for k in ("frames", "frames_expected", "lost_frames", "laser_m", "hr_bpm", "qc_frames",
                                                   "qc_chest_bin", "qc_adc", "qc_hr", "qc_pass", "reasons")],
                                 [1990, 2000, 10, "", "", 0, "", 1, "", 0, "frames"])      # undecided checks stay empty
                self.assertIn("QC Radar S1: FAIL (frames) · frames 1990/2000 (lost 10) · chest 0.50 m (typed --)", Q.line(row, t))
                with mock.patch("radarpipe.bp.prepare.step_qc", side_effect=RuntimeError("disk on fire")):
                    qc.step_done(self.RADAR_STEP)
                    answer = answers.get(timeout=120)
                self.assertEqual(answer[2], "RuntimeError: disk on fire")
                self.assertTrue(qc.result(*answer))
                row = qc.latest_row()
                self.assertEqual((row["qc_pass"], row["frames"], row["reasons"], Q.verdict(row), Q.mark(row, t)),
                                 ("", "", "qc error: RuntimeError: disk on fire", "error", "QC ?"))
                self.assertEqual(Q.line(row, t), "QC Radar S1: qc error: RuntimeError: disk on fire · this step was not checked")
                qc.step_done({**self.RADAR_STEP, "frame_end": 14 * FPS})       # frames the file will not get in time
                self.assertTrue(qc.result(*answers.get(timeout=120)))
                self.assertIn("qc error: TimeoutError: the last frames of the step were not in adc_data.bin",
                              qc.latest_row()["reasons"])
                self.assertEqual([r["reasons"] for r in load_session(store.path).qc],      # a row for each of the three runs
                                 ["frames", "qc error: RuntimeError: disk on fire", qc.latest_row()["reasons"]])
                with mock.patch.object(store, "write_qc", side_effect=PermissionError("the table is open elsewhere")):
                    qc.write()                                    # the table cannot be replaced: remembered, not raised
                self.assertIn("open elsewhere", qc.failed)
                qc.write()
                self.assertEqual(qc.failed, "")
            finally:
                store.close()


class WindowTest(unittest.TestCase):
    def setUp(self):
        # the built-in plan is 14 GB of radar data and a session wants twice that free: no matter for the temp drive
        roomy = mock.patch("shutil.disk_usage", return_value=shutil.disk_usage(tempfile.gettempdir())._replace(free=10 ** 12))
        roomy.start()
        self.addCleanup(roomy.stop)

    def test_a_cuff_step_from_the_keyboard_to_the_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = Path(tmp) / "plan.csv"
            P.write_plan(plan, [P.Step(1, "Rest", P.REST, 300.0, "sit"), P.Step(2, "Cuff B1", P.CUFF, 60.0, ""),
                                P.Step(3, "Radar S1", P.RADAR, 60.0, "")])
            args = recorder_args(Path(tmp), "--plan", plan, "--omron-now")      # numbers typed at once; the baseline cfg: the explorer texts below quote it
            frames = chest_frames(RadarConfig.from_file(CFG), 0, 2 * FPS)
            window = RecorderWindow(args, confirm=lambda question: True,
                                    source=lambda cfg: ListSource(cfg, frames, loop=True))      # instead of the radar
            window.show()
            try:
                def wait(condition):
                    deadline = time.time() + 20
                    while not condition() and time.time() < deadline:
                        QtTest.QTest.qWait(40)
                    self.assertTrue(condition())

                window.fields["subject"].setText("")                       # nobody named: no session
                window.start()
                self.assertEqual(window.mode, "setup")
                window.fields["subject"].setText("S003")
                self.assertIn("_S003_lan1", window.l_folder.text())        # the folder name follows the field
                window.start()
                wait(lambda: window.mode == "running" and window.runner.phase == P.RUN)
                self.assertTrue(window.nav.isVisible())                    # back / pause / next under every step
                for button in window.findChildren(QtWidgets.QPushButton):   # no button may be squeezed below its text
                    self.assertEqual(button.sizePolicy().horizontalPolicy(), QtWidgets.QSizePolicy.Minimum, button.text())
                self.assertFalse(window.engine.processor.active)           # a rest step: the chest is not tracked
                window.on_pause()
                self.assertTrue(window.runner.paused_at is not None)
                window.on_pause()
                window.on_skip()                                           # no need to sit out the 5 minutes of rest
                self.assertEqual((window.runner.step.name, window.runner.phase), ("Cuff B1", P.WAIT))
                window.on_back()
                self.assertEqual(window.runner.step.name, "Rest")
                window.on_skip()
                self.assertFalse(window.cuff_fields[0].isEnabled())        # no typing before the Omron is done
                QtTest.QTest.keyClick(window, QtCore.Qt.Key_Space)
                QtTest.QTest.keyClick(window, QtCore.Qt.Key_Space)
                self.assertEqual(window.runner.phase, P.ENTRY)
                for field, digits in zip(window.cuff_fields, ("118", "76", "64")):
                    QtTest.QTest.keyClicks(field, digits)
                QtTest.QTest.keyClick(window.cuff_fields[2], QtCore.Qt.Key_Return)
                self.assertEqual(window.runner.step.name, "Radar S1")
                self.assertEqual(window.stack.currentIndex(), 2)
                wait(lambda: window.engine.snapshot is not None)
                window.raw.show_snapshot(window.engine.snapshot)           # the recording screen: numbers only
                self.assertNotEqual(window.raw.stats["s_ipeak"].text(), "--")
                processor = window.engine.processor
                self.assertTrue(processor.active and processor.view is None)       # radar step: tracked, no picture
                window.on_explorer()                                       # F7: the pipeline explorer opens on step 1
                self.assertEqual(processor.view, "adc")
                wait(lambda: window.engine.snapshot.view == "adc")
                window.explorer.show_snapshot(window.engine.snapshot)
                self.assertIn("samples per chirp", window.explorer.l_numbers.text())
                self.assertIn("256 times in 51 µs while its frequency sweeps 3.3 GHz", window.explorer.l_about.text())
                window.explorer.steps.setCurrentRow(2)                     # the texts quote this session's config
                self.assertIn("between 0.30 and 0.70 m", window.explorer.l_about.text())
                window.explorer.steps.setCurrentRow(4)
                self.assertEqual(processor.view, "displacement")
                window.on_explorer()                                       # closed: nothing is computed for it
                self.assertIsNone(processor.view)
                path = window.store.path
                self.assertFalse(window.done_row.isVisible())
                window.on_skip()                                           # the last step: the plan is finished
                self.assertEqual(window.runner.phase, P.DONE)
                self.assertTrue(window.done_row.isVisible())               # "End and save" / "Keep recording"
                self.assertIsNotNone(window._auto_end_at)                  # ... and it ends by itself after a while
                window._keep_recording()
                self.assertIsNone(window._auto_end_at)
                window.on_back()                                           # back into the last step, on again
                window.on_skip()
                window._auto_end_at = time.perf_counter() - 1.0            # the waiting time is over
                wait(lambda: window.mode == "finished")
                session = load_session(path)
                self.assertIn("auto_end", [row["type"] for row in session.events])
                self.assertEqual([(r["sbp"], r["dbp"], r["pr"]) for r in session.readings], [(118, 76, 64)])
                self.assertEqual(session.info["subject"], "S003")
                self.assertRegex(path.name, r"^[0-9]{8}_S003_lan1$")
                self.assertTrue(session.meta["clean_exit"])
                self.assertEqual(session.meta["source"], "test frames")
                self.assertGreater(session.num_frames, 0)
                self.assertEqual([r["status"] for r in session.steps],
                                 ["skipped", "skipped", "skipped", "done", "skipped", "skipped"])   # rest, cuff (back), rest, cuff, radar x 2
            finally:
                window.close()


    def test_b1_shows_the_nine_positions_one_at_a_time(self):
        def names():
            return [window.plan_list.topLevelItem(i).text(0) for i in range(window.plan_list.topLevelItemCount())]

        def colour(grid, point):
            # the colour painted inside the circle of `point`, beside its number
            image, (w, h) = grid.grab().toImage(), (grid.width(), grid.height())
            row, column = divmod(list(P.B1_POINTS).index(point), 3)
            cw, rh = 0.76 * w / 3, 0.54 * h / 3
            radius = 0.3 * min(cw, rh)
            return image.pixelColor(int(0.2 * w + (column + 0.5) * cw - 0.65 * radius),
                                    int(0.33 * h + (row + 0.5) * rh + 0.6 * radius)).name()

        with tempfile.TemporaryDirectory() as tmp:
            frames = chest_frames(RadarConfig.from_file(CFG), 0, 2 * FPS)
            window = RecorderWindow(recorder_args(Path(tmp), "--builtin", "b1", "--lang", "vi", "--no-live-qc"),
                                    confirm=lambda question: True, source=lambda cfg: ListSource(cfg, frames, loop=True))
            window.show()
            try:
                self.assertEqual(len(names()), 19)
                self.assertTrue(all("· P?" in name for name in names()[1::2]))   # before Start no position is known
                self.assertFalse(any(grid.isVisible() for grid in window.b1_grids))
                window.fields["subject"].setText("S090")
                window.start()
                self.assertTrue(wait_until(lambda: window.mode == "running" and window.runner.step is not None))
                b1 = window.store.meta["b1"]
                order = b1["order"]
                self.assertEqual((sorted(order), P.b1_order(b1["seed"])), (sorted(P.B1_POINTS), order))
                self.assertEqual(b1["points_cm"]["P7"], {"x": 52.5, "y": -5.0})
                radar_grid, cuff_grid = window.b1_grids
                self.assertEqual((window.runner.step.name, cuff_grid.now, cuff_grid.done), ("Omron 1", order[0], set()))
                self.assertTrue(cuff_grid.isVisible())
                self.assertIn(order[0], window.l_cprompt.text())                # put the radar on it, then START
                self.assertEqual((colour(cuff_grid, order[0]), colour(cuff_grid, order[1])), (PointGrid.NOW, PointGrid.TODO))
                self.assertIn(order[0], names()[1])                              # the position of this turn only
                self.assertIn("· P?", names()[3])
                QtTest.QTest.keyClick(window, QtCore.Qt.Key_Space)               # START pressed on the Omron
                QtTest.QTest.keyClick(window, QtCore.Qt.Key_Space)               # its numbers: the radar starts 5 s later
                self.assertEqual((window.runner.step.name, window.runner.phase), (f"Radar 1 · {order[0]}", P.COUNT))
                self.assertEqual(window.stack.currentIndex(), 2)
                self.assertTrue(radar_grid.isVisible())
                self.assertEqual(radar_grid.now, order[0])
                frame = window.engine.frame_now()                                # the 4 minutes, on the plan's frame clock
                window.runner.tick(frame + 6 * FPS)
                window.runner.tick(frame + (6 + P.B1_RADAR_S) * FPS)
                window._refresh(frame + (6 + P.B1_RADAR_S) * FPS)
                self.assertEqual((window.runner.step.name, cuff_grid.now, cuff_grid.done), ("Omron 2", order[1], {order[0]}))
                self.assertEqual((colour(cuff_grid, order[0]), colour(cuff_grid, order[1]), colour(cuff_grid, order[2])),
                                 (PointGrid.DONE, PointGrid.NOW, PointGrid.TODO))
                self.assertIn(order[0], names()[1])
                self.assertIn(order[1], names()[3])
                self.assertIn("· P?", names()[5])
                path = window.store.path
                window._finish()
                self.assertTrue(wait_until(lambda: window.mode == "finished"))
            finally:
                window.close()
            session = load_session(path)
            self.assertEqual(session.meta["protocol"], "b1_nine_positions_v1")
            self.assertEqual(session.meta["b1"]["order"], order)
            self.assertEqual([row["name"] for row in session.steps if row["type"] == P.RADAR], [f"Radar 1 · {order[0]}"])

    def test_the_set_up_check_guides_but_never_holds_the_measurement_back(self):
        cfg = RadarConfig.from_file(CFG)
        self.addCleanup(calibration.use, None)
        calibration.use(None)
        good, far = placed_frames(cfg, 0, 2 * FPS, 0.45), placed_frames(cfg, 0, 2 * FPS, 0.62)     # made before any zero
        t = texts("en")

        def wait(condition, seconds: float = 25):
            deadline = time.time() + seconds
            while not condition() and time.time() < deadline:
                QtTest.QTest.qWait(40)
            self.assertTrue(condition())

        with tempfile.TemporaryDirectory() as tmp:
            args = recorder_args(Path(tmp))
            args.zero_file = Path(tmp) / "calibration.json"                # not the project's own file
            self.assertEqual((tuple(args.distance_cm), args.angle_deg), ((40.0, 50.0), 3.0))
            asked, answers = [], [True]

            def open_window(frames, subject):
                window = RecorderWindow(args, confirm=lambda question: asked.append(question) or answers[-1],
                                        source=lambda cfg: ListSource(cfg, frames, loop=True))
                window.show()
                window.fields["subject"].setText(subject)
                window.start()
                wait(lambda: window.mode == "running" and window.runner.step is not None
                     and window.stack.currentWidget() is window.position_page)
                return window

            # 1. the chest is 45 cm away, but this board has no zero for the angle yet
            window = open_window(good, "S010")
            try:
                self.assertEqual((len(window.runner.steps), window.runner.step.type), (18, P.POSITION))    # the plan "calib"
                self.assertTrue(window.engine.processor.active)                # the chest is tracked for the check
                wait(lambda: window.place["pos_distance"].text()[:2] in ("44", "45"))
                wait(lambda: window.place["pos_side"].text() == "+0.0°" or window.place["pos_side"].text() == "-0.0°")
                self.assertTrue(window.b_begin.isEnabled())                    # never held back, only written down
                self.assertEqual(window.l_place_sub.text(), t["pos_uncal"])
                self.assertIn("Space begins all the same", window.l_place.text())
                window.on_zero()                                               # "the radar is square to the chest now"
                self.assertEqual(asked[-1], t["ask_zero"])
                wait(lambda: args.zero_file.exists() and bool(calibration.active().phase_deg))
                wait(lambda: window._place_since is not None)                  # all green, the 3 s are running
                self.assertIn("saved to", window.l_place_sub.text())           # where the zero went stays readable
                wait(lambda: window._placed is not None)                       # green for 3 s
                self.assertTrue(window.b_zero.isEnabled())                     # a zero can always be taken again
                self.assertTrue(window.b_begin.isEnabled())
                self.assertEqual(window.l_place.text(), t["pos_ok"])
                window.on_pause()                                              # paused: neither Space nor Skip leaves it
                QtTest.QTest.keyClick(window, QtCore.Qt.Key_Space)
                window.on_skip()
                self.assertEqual(window.runner.step.type, P.POSITION)
                wait(lambda: window.l_place.text() == t["paused"] and not window.b_begin.isEnabled())
                window.on_pause()
                wait(lambda: window._placed is not None)                       # the 3 s start again
                window.engine.processor.active = False                         # (so that the request below stays open)
                window.engine.processor.zero_wanted = True                     # asked for, not taken before the step ends
                QtTest.QTest.keyClick(window, QtCore.Qt.Key_Space)
                self.assertFalse(window.engine.processor.zero_wanted)          # ... is not taken in a later step
                self.assertEqual((window.runner.step.name, window.runner.phase), ("Rest", P.RUN))
                self.assertFalse(window.engine.processor.active)               # rest: not tracked any more
                self.assertAlmostEqual(window._distance_cm, 45.0, delta=1.0)   # later distance warnings refer to it
                path = window.store.path
                window._finish()
            finally:
                window.close()
            session = load_session(path)
            kinds = [row["type"] for row in session.events]
            self.assertTrue({"angle_zero", "position_ok"} <= set(kinds))
            self.assertEqual((session.steps[0]["type"], session.steps[0]["status"]), (P.POSITION, "done"))
            self.assertEqual(session.info["position_limits"], {"distance_cm": [40.0, 50.0], "angle_deg": 3.0})
            self.assertEqual(session.meta["chest_gate_m"], [0.3, 0.7])         # where the chest was looked for
            self.assertTrue(session.meta["position"]["passed"] and session.meta["position"]["angle_zero_set"])
            self.assertAlmostEqual(session.meta["position"]["distance_cm"], 45.0, delta=1.0)

            # 2. the next person sits 62 cm away: the measurement begins all the same, and that is written down
            window = open_window(far, "S011")
            try:
                wait(lambda: window.place["pos_distance"].text()[:2] in ("61", "62"))
                QtTest.QTest.qWait(int(1000 * 4))                              # however long: never "in position"
                self.assertIsNone(window._placed)
                self.assertRegex(window.l_place.text(), "NOT IN POSITION · sit 1[23] cm closer")    # 62 cm against 40-50
                self.assertTrue(window.b_begin.isEnabled())
                questions = len(asked)
                QtTest.QTest.keyClick(window, QtCore.Qt.Key_Space)             # begins at once, asks nothing
                self.assertEqual((window.runner.step.name, len(asked)), ("Rest", questions))
                path = window.store.path
                window._finish()
            finally:
                window.close()
            session = load_session(path)
            self.assertIn("position_override", [row["type"] for row in session.events])
            self.assertNotIn("position_ok", [row["type"] for row in session.events])
            self.assertEqual(session.steps[0]["status"], "skipped")
            self.assertFalse(session.meta["position"]["passed"])
            self.assertAlmostEqual(session.meta["position"]["distance_cm"], 62.0, delta=1.0)

    # ------------------------------------------------------------------ implementation plan A1-A6
    def take_reading(self, window, sbp: int, dbp: int, pr: int) -> None:
        """An Omron step from the keyboard: Space, Space, the three numbers, Enter."""
        self.assertEqual((window.runner.step.type, window.runner.phase), (P.CUFF, P.WAIT))
        QtTest.QTest.keyClick(window, QtCore.Qt.Key_Space)
        QtTest.QTest.keyClick(window, QtCore.Qt.Key_Space)
        for field, number in zip(window.cuff_fields, (sbp, dbp, pr)):
            QtTest.QTest.keyClicks(field, str(number))
        QtTest.QTest.keyClick(window.cuff_fields[2], QtCore.Qt.Key_Return)

    def record_step(self, window) -> None:
        """A radar step from Space to its end."""
        step = window.runner.step
        self.assertEqual((step.type, window.runner.phase), (P.RADAR, P.WAIT))
        QtTest.QTest.keyClick(window, QtCore.Qt.Key_Space)
        self.assertTrue(wait_until(lambda: window.runner.step is not step))

    def test_only_an_allowed_radar_configuration_is_recorded(self):
        t = texts("en")
        with tempfile.TemporaryDirectory() as tmp:
            tmp, started = Path(tmp), []
            only_wavebp = settings_file(tmp, SHA_WAVEBP, name="only_wavebp.json")
            (tmp / "broken.json").write_text("{", encoding="utf-8")
            of_wavebp = calibration_file(tmp / "elsewhere", "calib_wavebp", SHA_WAVEBP, "2026-10-08T10:00:00")
            refusals = (
                (("--settings", only_wavebp), t["cfg_refused"].format(                 # the baseline is not in this list
                    cfg=CFG, sha=SHA_BASE, settings=only_wavebp, allowed=f"{SHA_WAVEBP[:12]}… (allowed in this test)")),
                (("--settings", tmp / "none.json"), f"NOT RECORDING: the settings file {tmp / 'none.json'} cannot be used"),
                (("--settings", tmp / "broken.json"), f"NOT RECORDING: the settings file {tmp / 'broken.json'} cannot be used"),
                (("--phase-calib", of_wavebp), f"NOT RECORDING: the phase calibration {of_wavebp} cannot be used"))
            for words, said in refusals:
                window = RecorderWindow(recorder_args(tmp, *words), confirm=lambda question: True, source=started.append)
                try:
                    self.assertIn(said, window.l_calib.text())                # the set-up page says so before F5
                    window.fields["subject"].setText("S023")
                    window.start()                                             # F5
                    self.assertEqual(window.mode, "setup", words)
                    self.assertIn(said, window.l_check.text())
                finally:
                    window.close()
            self.assertEqual((started, (tmp / "sessions").exists()), ([], False))      # no device asked, no folder made
            # the configuration of that list, with its calibration: the session runs, on the plan with C1 and C2
            frames = chest_frames(RadarConfig.from_file(WAVEBP_CFG), 0, FPS)
            args = recorder_args(tmp, "--cfg", WAVEBP_CFG, "--settings", only_wavebp, "--phase-calib", of_wavebp, "--no-position")
            window = RecorderWindow(args, confirm=lambda question: True, source=lambda cfg: ListSource(cfg, frames, loop=True))
            window.show()
            try:
                self.assertEqual((window.plan_box.currentIndex(), window._plan()[0]), (0, "calib"))
                self.assertEqual(window.l_calib.text(), t["calib_line"].format(calib_id="calib_wavebp", file=of_wavebp.as_posix()))
                window.fields["subject"].setText("S023")
                window.start()
                self.assertTrue(wait_until(lambda: window.mode == "running" and window.runner.step is not None))
                self.assertEqual((len(window.runner.steps), window.runner.step.name, window.runner.steps[1].name), (17, "Rest", "Cuff C1"))
                path = window.store.path
                window._finish()
            finally:
                window.close()
            meta = load_session(path).meta
            self.assertEqual({k: meta[k] for k in ("protocol", "config_sha256", "file_sha256", "config_file", "calib_id", "calib_file")},
                             {"protocol": "wavebp_sbpdbp_v1", "config_sha256": SHA_WAVEBP, "file_sha256": FILE_SHA_WAVEBP,
                              "config_file": WAVEBP_CFG.as_posix(), "calib_id": "calib_wavebp", "calib_file": of_wavebp.as_posix()})

    def test_omron_numbers_on_paper_are_typed_after_the_session(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp, asked = Path(tmp), []
            plan = plan_file(tmp, ("Omron 1", P.CUFF, 60.0), ("Radar", P.RADAR, 3.0), ("Omron 2", P.CUFF, 60.0))
            frames = chest_frames(RadarConfig.from_file(CFG), 0, FPS)
            window = RecorderWindow(recorder_args(tmp, "--plan", plan, "--operator", "Nhan"),
                                    confirm=lambda question: asked.append(question) or True,
                                    source=lambda cfg: ListSource(cfg, frames, loop=True))
            window._remember = QtCore.QSettings(str(tmp / "remember.ini"), QtCore.QSettings.IniFormat)   # not the registry
            window.show()
            try:
                self.assertEqual(window.fields["operator"].text(), "Nhan")
                window.fields["subject"].setText("S051")
                window.start()
                self.assertTrue(wait_until(lambda: window.mode == "running" and window.runner.step is not None))
                self.assertFalse(window.cuff_fields[0].isVisibleTo(window))        # nothing to type during the session
                window.on_space()                                                  # START on the Omron
                QtTest.QTest.qWait(300)
                window.on_space()                                                  # its numbers: on paper
                self.assertEqual((window.runner.step.name, window.runner.phase), ("Radar", P.COUNT))
                self.assertTrue(wait_until(lambda: window.runner.step.name == "Omron 2", 15))
                window.on_space()
                QtTest.QTest.qWait(300)
                window.on_space()
                self.assertEqual(window.runner.phase, P.DONE)
                path = window.store.path
                window._finish()
                self.assertIs(window.stack.currentWidget(), window.entry_page)
                self.assertEqual(len(window.entry_rows), 2)
                for (_, fields), values in zip(window.entry_rows, (("122", "80", "68"), ("119", "", "66"))):
                    for field, value in zip(fields, values):
                        field.setText(value)
                window.on_entry_save()                                             # a line with two of three numbers
                self.assertIn("Omron 2", window.l_emsg.text())
                self.assertEqual([r["sbp"] for r in load_session(path).readings], ["", ""])
                window.entry_rows[1][1][1].setText("78")
                window.on_entry_save()
                self.assertTrue(window._entered)
            finally:
                window.close()
            self.assertEqual(asked, [])                                            # nothing unusual, nothing left out
            session = load_session(path)
            self.assertEqual([(r["name"], r["sbp"], r["dbp"], r["pr"]) for r in session.readings],
                             [("Omron 1", 122, 80, 68), ("Omron 2", 119, 78, 66)])
            ends = [e["frame"] for e in session.events if e["type"] == "cuff_end"]
            starts = [e["frame"] for e in session.events if e["type"] == "record_start"]
            self.assertEqual(starts, [ends[0] + int(P.CUFF_GUARD_S * FPS)])        # the radar 5 s after the numbers
            self.assertEqual((session.meta["operator"], session.info["operator"], session.meta["omron_guard_s"]),
                             ("Nhan", "Nhan", P.CUFF_GUARD_S))

    def test_the_h10_belt_goes_into_the_session_beside_the_radar_frame_clock(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp, belts = Path(tmp), []
            frames = chest_frames(RadarConfig.from_file(CFG), 0, FPS)
            window = RecorderWindow(recorder_args(tmp, "--no-position"), confirm=lambda question: True,
                                    source=lambda cfg: StampedSource(cfg, frames, loop=True),
                                    h10=lambda log: belts.append(FakeH10(log)) or belts[-1])
            window._remember = QtCore.QSettings(str(tmp / "remember.ini"), QtCore.QSettings.IniFormat)   # not the registry
            window.show()
            try:
                window.on_h10()                                            # the button on the set-up page
                self.assertEqual(window._remember.value("h10"), "on")
                window._h10_check = None                                   # the 10 s check is the service's own
                belt = belts[0]
                self.assertEqual(belt.calls, ["start"])
                self.assertTrue(window.b_h10_off.isEnabled())
                QtTest.QTest.qWait(100)
                self.assertIn("70 /min", window.l_h10.text())
                window.fields["subject"].setText("S040")
                window.start()
                self.assertTrue(wait_until(lambda: window.mode == "running" and window.engine.latest_frame > FPS))
                path = window.store.path
                self.assertEqual(belt.attached, [path])
                self.assertFalse(window.b_h10_off.isEnabled())             # not disconnected during a session
                window.on_h10_off()
                self.assertIs(window.h10, belt)
                window._finish()
                self.assertTrue(wait_until(lambda: "a test belt builds no tables" in window.l_status.text(), 5))
                self.assertIn(("detach", path), belt.calls)
            finally:
                window.close()
            self.assertEqual(belt.calls[-1], "stop")
            session = load_session(path)
            self.assertEqual(session.meta["h10"]["attached"], True)
            self.assertGreater(session.meta["frame_clock"]["frames_stamped"], FPS)
            self.assertTrue((path / "frame_clock.csv").exists())
            self.assertIn("h10", [row["type"] for row in session.events])

    def test_the_stream_test_of_a_device_button_sends_only_an_allowed_cfg_to_the_radar(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            only_wavebp = settings_file(tmp, SHA_WAVEBP, name="only_wavebp.json")
            window = RecorderWindow(recorder_args(tmp, "--settings", only_wavebp), confirm=lambda question: True)   # --cfg: the baseline
            boost = CheckResult("Lenovo Network Boost", "PASS", "off")
            try:
                with mock.patch("radarpipe.io.diagnostics.run_all", return_value=[]), \
                        mock.patch.object(system, "boost_check", return_value=boost), \
                        mock.patch("radarpipe.recorder.app.stream_test", return_value=(True, "600 frames")) as stream:
                    refused = window._run_check(stream=True)
                    self.assertEqual([(r.name, r.status) for r in refused], [(boost.name, "PASS"), (CFG_CHECK, "FAIL")])
                    self.assertIn("is not in the allowed list", refused[-1].detail)
                    stream.assert_not_called()                               # the radar was not sent the baseline cfg
                    self.assertFalse(window._show_check(refused))
                    self.assertEqual([r.name for r in window._run_check()], [boost.name])        # Start's own check sends no cfg
                    window._settings_file = settings_file(tmp, SHA_BASE, name="baseline.json")
                    allowed = window._run_check(stream=True)
                    self.assertEqual([(r.name, r.status) for r in allowed], [(boost.name, "PASS"), (STREAM_CHECK, "PASS")])
                    stream.assert_called_once()
            finally:
                window.close()

    def test_the_typed_distance_is_a_number_of_centimetres_inside_the_limits(self):
        self.assertEqual([_number(text) for text in ("45", "45,5", " 12.5", "", "abc", "nan", "inf", "1e999")],
                         [45.0, 45.5, 12.5, None, None, None, None, None])
        t = texts("en")
        with tempfile.TemporaryDirectory() as tmp:
            tmp, started = Path(tmp), []
            window = RecorderWindow(recorder_args(tmp), confirm=lambda question: True, source=started.append)
            try:
                window.fields["subject"].setText("S025")
                for typed in ("0.45", "-45", "39", "50,5", "abc", "nan", "inf", "1e999"):      # metres, odd or out of 40-50 cm
                    window.fields["distance_cm"].setText(typed)
                    window.start()
                    self.assertEqual(window.mode, "setup", typed)
                    self.assertIn(t["bad_distance"].format(typed=typed, lo=40.0, hi=50.0), window.l_check.text(), typed)
            finally:
                window.close()
            self.assertEqual((started, (tmp / "sessions").exists()), ([], False))      # no device asked, no folder made

    def test_a_session_names_what_it_was_recorded_with_and_its_radar_steps_are_checked(self):
        t = texts("en")
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            plan = plan_file(tmp, ("Cuff B1", P.CUFF, 60), ("Radar S1", P.RADAR, 3), ("Cuff B2", P.CUFF, 60),
                             ("Radar S2", P.RADAR, 3), ("Cuff B3", P.CUFF, 60))
            calibration_file(tmp / "calibration", "calib_old", SHA_BASE, "2026-10-01T09:00:00")
            newest = calibration_file(tmp / "calibration", "calib_new", SHA_BASE, "2026-10-08T09:00:00")
            calibration_file(tmp / "calibration", "calib_other_cfg", SHA_WAVEBP, "2026-10-09T09:00:00")
            frames = chest_frames(RadarConfig.from_file(CFG), 0, 2 * FPS)
            window = RecorderWindow(recorder_args(tmp, "--plan", plan, "--omron-now"), confirm=lambda question: True,
                                    source=lambda cfg: ListSource(cfg, frames, loop=True))
            window.show()
            try:
                self.assertEqual(window.l_calib.text(), t["calib_line"].format(calib_id="calib_new", file=newest.as_posix()))
                self.assertFalse(window.c_hidden.isChecked())                  # asked, and not taken for granted
                window.c_hidden.setChecked(True)
                window.fields["subject"].setText("S021")
                window.fields["distance_cm"].setText("50")
                window.fields["cuff_arm"].setCurrentIndex(1)
                window.start()
                self.assertTrue(wait_until(lambda: window.mode == "running" and window.runner.phase == P.WAIT))
                path = window.store.path
                self.assertFalse(window.l_qc.isVisible())
                self.take_reading(window, 118, 76, 64)
                self.record_step(window)                                       # Radar S1: 3 s, then its frames are checked
                self.assertEqual(window.runner.step.name, "Cuff B2")           # ... while the next step is on
                self.assertTrue(wait_until(lambda: window.qc.checks[2].result is not None))
                line = window.l_qc.text()
                self.assertTrue(window.l_qc.isVisible())
                self.assertEqual(line, Q.line(window.qc.latest_row(), t))
                self.assertTrue(line.startswith("QC Radar S1: PASS · frames 600/600 (lost 0) · chest 0.50 m (typed 0.50 m) · ADC"), line)
                self.assertTrue(line.endswith("radar heart rate -- /min (Omron pulse 64 before, -- after)"), line)   # 3 s: no rate
                item = window.plan_list.topLevelItem(1)
                self.assertEqual((item.text(0).split("  ")[-1], item.toolTip(0)), ("Radar S1 · PASS", line))
                self.take_reading(window, 120, 78, 66)                         # the Omron after the step completes its row
                self.assertTrue(window.l_qc.text().endswith("(Omron pulse 64 before, 66 after)"), window.l_qc.text())
                with mock.patch("radarpipe.bp.prepare.step_qc", side_effect=RuntimeError("no such luck")):
                    self.record_step(window)                                   # Radar S2: its check breaks
                    self.assertTrue(wait_until(lambda: window.qc.checks[4].error != ""))
                self.assertEqual(window.l_qc.text(), "QC Radar S2: qc error: RuntimeError: no such luck · this step was not checked")
                self.assertEqual((window.mode, window.runner.step.name, window.engine.failed), ("running", "Cuff B3", None))
                self.assertEqual(window.plan_list.topLevelItem(3).text(0).split("  ")[-1], "Radar S2 · QC ?")
                with mock.patch.object(window.qc, "reading", side_effect=RuntimeError("table trouble")):
                    self.take_reading(window, 119, 77, 65)                     # trouble in the QC itself costs no reading either
                self.assertEqual((window.runner.phase, window.l_qc.text()), (P.DONE, "QC: RuntimeError: table trouble"))
                window._finish()                                               # the session went on to its end
                self.assertEqual(window.plan_list.topLevelItem(1).text(0).split("  ")[-1], "Radar S1 · PASS")
            finally:
                window.close()
            session = load_session(path)
            meta = session.meta
            self.assertEqual({k: meta[k] for k in ("subject_id", "protocol", "config_file", "config_sha256", "file_sha256",
                                                   "calib_file", "calib_id", "distance_m", "cuff_arm", "screen_hidden")},
                             {"subject_id": "S021", "protocol": "plan.csv", "config_file": CFG.as_posix(),
                              "config_sha256": SHA_BASE, "file_sha256": FILE_SHA_BASE, "calib_file": newest.as_posix(),
                              "calib_id": "calib_new", "distance_m": 0.5, "cuff_arm": "right", "screen_hidden": True})
            self.assertEqual(meta["recorder_version"], recorder_version())
            self.assertEqual((path / "config_file.cfg").read_bytes(), CFG.read_bytes())       # the cfg file as given, byte for byte
            self.assertEqual(hashlib.sha256((path / "config_file.cfg").read_bytes()).hexdigest(), meta["file_sha256"])
            self.assertEqual(config_sha256(RadarConfig.from_file(path / "config_used.cfg")), SHA_BASE)   # the commands sent: as before
            self.assertEqual((meta["source"], meta["git_hash"], meta["frame_rate_hz"], meta["clean_exit"]),
                             ("test frames", None, FPS, True))                 # what was there before is still there
            self.assertEqual((session.info["subject"], session.info["cuff_arm"], session.info["distance_cm"], session.info["plan"]),
                             ("S021", "right", 50.0, "plan.csv"))
            header = (path / "bp_readings.csv").read_text(encoding="utf-8").splitlines()[0]
            self.assertTrue(header.endswith(",condition,note,screen_hidden,entered"), header)
            self.assertEqual([(r["reading_id"], r["name"], r["pr"], r["screen_hidden"]) for r in session.readings],
                             [(1, "Cuff B1", 64, 1), (2, "Cuff B2", 66, 1), (3, "Cuff B3", 65, 1)])
            checked, broken = session.qc
            self.assertEqual([checked[k] for k in ("step", "name", "frames", "frames_expected", "lost_frames", "chest_bin",
                                                   "laser_m", "adc_at_limit", "hr_bpm", "pr_before", "pr_after", "qc_frames",
                                                   "qc_chest_bin", "qc_adc", "qc_hr", "qc_pass", "reasons", "config_sha256",
                                                   "calib_id")],
                             [2, "Radar S1", 600, 600, 0, 11, 0.5, 0, "", 64, 66, 1, 1, 1, "", 1, "", SHA_BASE, "calib_new"])
            self.assertEqual(checked["frame_end"] - checked["frame_start"], 3 * FPS)
            self.assertEqual((broken["step"], broken["name"], broken["qc_pass"], broken["pr_before"], broken["pr_after"],
                              broken["reasons"]), (4, "Radar S2", "", 66, "", "qc error: RuntimeError: no such luck"))
            tables = prepare.make_labels_module().read(path)                   # train_RF-BP reads the folder as before
            self.assertEqual([(r["reading_id"], r["sbp"], r["screen_hidden"]) for _, r in tables.readings],
                             [(1, 118, 1), (2, 120, 1), (3, 119, 1)])

    def test_without_live_qc_nothing_is_checked_and_what_was_not_given_is_recorded_as_such(self):
        t = texts("en")
        with tempfile.TemporaryDirectory() as tmp, mock.patch("radarpipe.bp.prepare.step_qc") as check:
            tmp = Path(tmp)
            plan = plan_file(tmp, ("Cuff B1", P.CUFF, 60), ("Radar S1", P.RADAR, 3), ("Cuff B2", P.CUFF, 60))
            frames = chest_frames(RadarConfig.from_file(CFG), 0, 2 * FPS)
            window = RecorderWindow(recorder_args(tmp, "--plan", plan, "--no-live-qc", "--omron-now"), confirm=lambda question: True,
                                    source=lambda cfg: ListSource(cfg, frames, loop=True))
            window.show()
            try:
                none = t["calib_none"].format(sha=SHA_BASE[:12], folder=tmp / "calibration")
                self.assertEqual((window.l_calib.text(), window.l_calib.isVisible()), (f"<b>{none}</b>", True))
                self.assertIn("No phase calibration exists for this radar configuration", none)
                window.fields["subject"].setText("S022")
                window.start()                                                 # no calibration: said, not refused
                self.assertTrue(wait_until(lambda: window.mode == "running" and window.runner.phase == P.WAIT))
                path = window.store.path
                self.take_reading(window, 118, 76, 64)
                self.record_step(window)
                self.take_reading(window, 120, 78, 66)
                window._finish()
                self.assertEqual((window.qc, window.l_qc.isVisible(), window.plan_list.topLevelItem(1).text(0).split("  ")[-1]),
                                 (None, False, "Radar S1"))
            finally:
                window.close()
            check.assert_not_called()
            session = load_session(path)
            self.assertEqual(((path / "qc_segments.csv").exists(), session.qc), (False, []))
            self.assertEqual({k: session.meta[k] for k in ("subject_id", "calib_file", "calib_id", "distance_m", "cuff_arm",
                                                           "screen_hidden", "config_sha256")},
                             {"subject_id": "S022", "calib_file": None, "calib_id": None, "distance_m": None, "cuff_arm": "left",
                              "screen_hidden": False, "config_sha256": SHA_BASE})
            self.assertEqual([(r["reading_id"], r["screen_hidden"]) for r in session.readings], [(1, 0), (2, 0)])
            self.assertEqual([r["status"] for r in session.steps], ["done", "done", "done"])

    def test_a_review_needs_no_settings_and_shows_the_qc_the_session_stored(self):
        t, cfg = texts("en"), RadarConfig.from_file(CFG)
        passed = {"step": 1, "name": "Radar S1", "frame_start": 0, "frame_end": 200, "frames": 200, "frames_expected": 200,
                  "lost_frames": 0, "chest_bin": 11, "chest_m": 0.4954, "laser_m": 0.5, "adc_at_limit": 0, "adc_peak": 2100,
                  "hr_bpm": 71.5, "pr_before": 70, "pr_after": 74, "qc_frames": 1, "qc_chest_bin": 1, "qc_adc": 1, "qc_hr": 1,
                  "qc_pass": 1, "reasons": "", "config_sha256": SHA_BASE, "calib_id": "calib_new"}
        failed = {**passed, "step": 3, "name": "Radar S2", "frame_start": 200, "frame_end": 400, "frames": 190, "lost_frames": 10,
                  "hr_bpm": "", "pr_after": "", "qc_frames": 0, "qc_hr": "", "qc_pass": 0, "reasons": "frames"}
        with tempfile.TemporaryDirectory() as tmp, mock.patch("radarpipe.bp.prepare.step_qc") as check:
            tmp = Path(tmp)
            store = SessionStore(tmp, "recorded", cfg, {"subject": "S024", "plan": "plan.csv"},
                                 [P.Step(1, "Radar S1", P.RADAR, 1.0), P.Step(2, "Cuff B1", P.CUFF, 60.0),
                                  P.Step(3, "Radar S2", P.RADAR, 1.0)], {"screen_hidden": True})
            for frame in chest_frames(cfg, 0, 2 * FPS):
                store.write_frame(frame, 1000.0 + frame.index / FPS)
            store.reading({"reading_id": 1, "step": 2, "name": "Cuff B1", "t_start_s": 1.0, "t_end_s": 1.4, "frame_start": 200,
                           "frame_end": 280, "sbp": 118, "dbp": 76, "pr": 64, "condition": "rest", "note": ""})
            store.write_qc([passed, failed])
            store.close()
            recorded = load_session(store.path)
            self.assertEqual(recorded.qc, [passed, failed])                    # numbers come back as numbers, empty as empty
            self.assertEqual((recorded.readings[0]["pr"], recorded.readings[0]["screen_hidden"]), (64, 1))
            args = recorder_args(tmp, "--settings", tmp / "no_such_settings.json", "--replay", store.path)
            window = RecorderWindow(args, confirm=lambda question: True)       # opens the session at once
            window.show()
            try:
                self.assertEqual((window.mode, window.qc), ("review", None))   # no settings file: a review is not held up
                self.assertEqual(window.l_qc.text().split("\n"), [t["qc_stored"], Q.line(passed, t), Q.line(failed, t)])
                self.assertTrue(window.l_qc.isVisible())
                self.assertIn("QC Radar S1: PASS · frames 200/200 (lost 0) · chest 0.50 m (typed 0.50 m) · ADC peak 2100, 0 at the "
                              "limit · radar heart rate 72 /min (Omron pulse 70 before, 74 after)", window.l_qc.text())
                self.assertIn("QC Radar S2: FAIL (frames) · frames 190/200 (lost 10)", window.l_qc.text())
                self.assertEqual([window.plan_list.topLevelItem(i).text(0).split("  ")[-1] for i in range(3)],
                                 ["Radar S1 · PASS", "Cuff B1", "Radar S2 · FAIL frames"])
                self.assertEqual(window.l_calib.text(), "")                    # the set-up page was not asked
                marks = [window.marks_box.itemText(i) for i in range(window.marks_box.count())]
                self.assertIn("0:01  Cuff B1  118/76  PR 64", marks)           # a reading row with the new column is read
            finally:
                window.close()
            check.assert_not_called()                                          # nothing is computed again


class CommandTest(unittest.TestCase):
    """`radarpipe bp <action>` is radarpipe.bp.prepare, declared only when it is asked for."""

    def test_bp_is_a_command_of_radarpipe(self):
        self.assertTrue(cli.COMMANDS["bp"].heavy and not cli.COMMANDS["recorder"].heavy)
        with tempfile.TemporaryDirectory() as tmp, mock.patch("radarpipe.calibration.load_default") as board_file, \
                mock.patch("builtins.print"):
            with mock.patch("radarpipe.bp.prepare.prepare_session", return_value={"segments": [], "out_dir": tmp}) as run:
                self.assertEqual(cli.main(["bp", "prepare", "--session", tmp, "--calib", "calibration/c.json"]), 0)
                self.assertEqual(run.call_args.args[:2], (Path(tmp), Path("calibration/c.json")))
                self.assertEqual(cli.main(["bp", "prepare", "--session", tmp, "--no-calib"]), 0)
                self.assertEqual(run.call_args.args[:2], (Path(tmp), None))
            board_file.assert_not_called()                        # calibration.json of the board is not this command's
            with mock.patch("sys.stderr"):
                self.assertEqual(cli.main(["bp", "prepare", "--session", str(Path(tmp) / "none"), "--no-calib"]), 2)
                with self.assertRaises(SystemExit):               # neither --calib nor --no-calib
                    cli.main(["bp", "prepare", "--session", tmp])
        with mock.patch("radarpipe.bp.prepare.add_arguments") as declared, mock.patch("builtins.print"), \
                mock.patch("radarpipe.recorder.app.run", return_value=0):
            self.assertEqual(cli.main(["recorder"]), 0)
            declared.assert_not_called()                          # another command does not pay for bp's imports


class LimitsTest(unittest.TestCase):
    def test_limits_that_cannot_be_meant_open_no_window(self):
        with mock.patch("radarpipe.recorder.app.run", return_value=0) as run, mock.patch("builtins.print"):
            for words in (["--distance-cm", "0.4", "0.5"], ["--distance-cm", "nan", "nan"], ["--distance-cm", "45", "45"],
                          ["--distance-cm", "45", "46"], ["--distance-cm", "20", "50"], ["--distance-cm", "40", "80"],
                          ["--angle-deg", "0"], ["--angle-deg", "0.01"], ["--angle-deg", "nan"], ["--angle-deg", "91"]):
                self.assertEqual((cli.main(["recorder", *words]), run.call_count), (2, 0), words)
            for words in ([], ["--distance-cm", "50", "40"], ["--distance-cm", "30", "70"], ["--angle-deg", "-3"]):
                run.reset_mock()
                self.assertEqual((cli.main(["recorder", *words]), run.call_count), (0, 1), words)


class SystemTest(unittest.TestCase):
    """The Windows switches, without touching Windows: command output and the UAC step are faked."""

    def test_states_are_read_from_the_command_output(self):
        with mock.patch.object(system, "_run", return_value="Receive Offload State : enabled \n"):
            self.assertEqual((system.uro_check().status, system.uro_check().detail), ("WARN", "enabled"))
        with mock.patch.object(system, "_run", return_value="Receive Offload State : disabled \n"):
            self.assertEqual(system.uro_check().status, "PASS")
        def driver(state, start):                                 # what `sc query` and `sc qc` print
            return lambda *command, **_: f"STATE : {state}" if command[1] == "query" else f"START_TYPE : {start}"

        with mock.patch.object(system, "_run", side_effect=driver("4  RUNNING", "3   DEMAND_START")):
            self.assertEqual((system.boost_check("hint").status, system.boost_check("hint").hint), ("WARN", "hint"))
        with mock.patch.object(system, "_run", side_effect=driver("1  STOPPED", "3   DEMAND_START")):
            result = system.boost_check("hint", "can come back")  # off, but Lenovo Vantage may start it again
            self.assertEqual((result.status, result.hint), ("WARN", "can come back"))
        with mock.patch.object(system, "_run", side_effect=driver("3  STOP_PENDING", "4   DISABLED")):
            self.assertEqual(system.boost_check().status, "PASS") # disabled: it cannot be started any more
        with mock.patch.object(system, "_run", return_value="[SC] EnumQueryServicesStatus:OpenService FAILED 1060"):
            self.assertIn("not installed", system.boost_check().detail)

    def test_a_switch_asks_once_and_reports_what_windows_did(self):
        running, off = ["STATE : 4  RUNNING", "START_TYPE : 3   DEMAND_START"], ["STATE : 1  STOPPED", "START_TYPE : 4   DISABLED"]
        with mock.patch.object(system, "_run", side_effect=running + off), \
                mock.patch.object(system, "run_elevated", return_value=True) as elevated:
            self.assertEqual(system.stop_boost()[0].status, "PASS")
            elevated.assert_called_once_with("sc.exe config FBNetFilter start= disabled; sc.exe stop FBNetFilter")
        with mock.patch.object(system, "_run", side_effect=running * 2), \
                mock.patch.object(system, "run_elevated", return_value=False):
            result = system.stop_boost("held", "declined")[0]         # the UAC prompt was declined
            self.assertEqual((result.status, result.hint), ("FAIL", "declined"))
        held = ["STATE : 4  RUNNING", "START_TYPE : 4   DISABLED"]    # disabled, but Lenovo Vantage still holds it
        with mock.patch.object(system, "_run", side_effect=running + held * 20), \
                mock.patch.object(system, "run_elevated", return_value=True), mock.patch.object(system.time, "sleep"):
            result = system.stop_boost("held", "declined")[0]
            self.assertEqual((result.status, result.hint), ("WARN", "held"))
        with mock.patch.object(system, "_run", side_effect=off), \
                mock.patch.object(system, "run_elevated") as elevated:
            self.assertEqual(system.stop_boost()[0].status, "PASS")    # already off for good: nothing is asked
            elevated.assert_not_called()


if __name__ == "__main__":
    unittest.main()
