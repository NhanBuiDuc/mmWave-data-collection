"""Data Recorder: the three HPF test configs, the analyzer on frames with known motion, the store."""
from __future__ import annotations

import json
import os
from pathlib import Path
import queue
import tempfile
import threading
import time
import unittest

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt5 import QtWidgets

from radarpipe import calibration
from radarpipe.config import RadarConfig
from radarpipe.datarec import app as datarec_app
from radarpipe.datarec.process import Analyzer, hpf_codes, hpf_db
from radarpipe.datarec.store import DataStore
from radarpipe.io.recording import Recording
from radarpipe.live.stream import Frame
from tests import synthetic

app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
HPF_DIR = synthetic.CONFIGS / "hpf_test"
BREATH_MM, HEART_MM = 4.0, 0.2


def frames_of(cfg: RadarConfig, seconds: float, range_m: float = 0.45, az_deg: float = 0.0, el_deg: float = 0.0) -> list[Frame]:
    """A chest at range_m: 4 mm breathing at 0.25 Hz and 0.2 mm heartbeat at 1.2 Hz, in chunks of 100 frames."""
    out = []
    total = int(seconds * cfg.frame_rate_hz)
    for first in range(0, total, 100):
        count = min(100, total - first)
        offset = first / cfg.frame_rate_hz
        motion = lambda t, o=offset: BREATH_MM * np.sin(2 * np.pi * 0.25 * (t + o)) + HEART_MM * np.sin(2 * np.pi * 1.2 * (t + o))
        cube = synthetic.adc_cube(cfg, count, range_m, az_deg=az_deg, el_deg=el_deg, displacement_mm=motion, amplitude=3000.0, seed=first)
        out += [Frame(first + k, synthetic.encode_2lane(cube[k], cfg.sample_swap == 1), 0) for k in range(count)]
    return out


def chest_and_stand(cfg: RadarConfig, seconds: float, chest_m: float, stand_m: float, stand_amplitude: float) -> list[Frame]:
    """The chest (breathing, a little heartbeat) and a fixed object that reflects more strongly than the chest."""
    out = []
    for first in range(0, int(seconds * cfg.frame_rate_hz), 100):
        offset = first / cfg.frame_rate_hz
        motion = lambda t, o=offset: BREATH_MM * np.sin(2 * np.pi * 0.25 * (t + o)) + HEART_MM * np.sin(2 * np.pi * 1.2 * (t + o))
        cube = (synthetic.adc_cube(cfg, 100, chest_m, displacement_mm=motion, amplitude=3000.0, seed=first)
                + synthetic.adc_cube(cfg, 100, stand_m, amplitude=stand_amplitude, noise=0.0))
        out += [Frame(first + k, synthetic.encode_2lane(cube[k], cfg.sample_swap == 1), 0) for k in range(100)]
    return out


class PacedSource:
    """Stands in for RadarSource in the window test: prepared frames at the frame rate, one frame left out."""

    def __init__(self, cfg, frames, drop=()):
        self.config, self.firmware, self.failed, self.done = cfg, "test", None, False
        self.queue: queue.Queue = queue.Queue(maxsize=4096)
        self._frames, self._drop, self._stop = frames, set(drop), threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()

    @property
    def finished(self):
        return self._thread.ident is not None and not self._thread.is_alive()

    def _run(self):
        began = time.perf_counter()
        for f in self._frames:
            if self._stop.is_set():
                return
            if f.index not in self._drop:
                self.queue.put(f)
            time.sleep(max(0.0, began + (f.index + 1) / self.config.frame_rate_hz - time.perf_counter()))
        self.done = True
        self._stop.wait()                                       # a radar does not end by itself


class ConfigFilesTest(unittest.TestCase):
    def test_a_is_the_baseline_and_b_c_change_only_the_profile(self):
        base = (synthetic.CONFIGS / "base_line.cfg").read_bytes()
        self.assertEqual((HPF_DIR / "HPF_test_A.cfg").read_bytes(), base)
        keep = lambda name: [l for l in (HPF_DIR / name).read_text(encoding="utf-8").splitlines() if not l.startswith("%")]
        for name, profile in (("HPF_test_B.cfg", "profileCfg 0 60 10 6 39 0 0 100.02 1 256 8000 0 0 158"),
                              ("HPF_test_C.cfg", "profileCfg 0 60 10 6 32.5 0 0 120 1 256 10000 0 0 158")):
            changed = [(a, b) for a, b in zip(keep("HPF_test_A.cfg"), keep(name)) if a != b]
            self.assertEqual(changed, [("profileCfg 0 60 10 6 60 0 0 65 1 256 5000 0 0 158", profile)], name)

    def test_what_the_three_configs_do(self):
        want = {"A": (5, 4.50, 195), "B": (8, 4.68, 300), "C": (10, 4.88, 360)}       # Msps, cm per bin, IF at 45 cm in kHz
        for tag, (rate, res_cm, if_khz) in want.items():
            cfg = RadarConfig.from_file(HPF_DIR / f"HPF_test_{tag}.cfg")
            with self.subTest(tag):
                self.assertEqual((cfg.sample_rate_hz / 1e6, cfg.num_samples, cfg.bytes_per_frame, cfg.frame_rate_hz), (rate, 256, 49152, 200))
                self.assertAlmostEqual(100 * cfg.range_resolution_m, res_cm, delta=0.01)
                self.assertAlmostEqual(2 * cfg.slope_hz_per_s * 0.45 / 299_792_458 / 1e3, if_khz, delta=1.0)
                self.assertEqual(hpf_codes(cfg)[:2], (0, 0))

    def test_hpf_model_matches_the_values_in_the_review(self):
        f = 2 * 65e12 * 0.45 / 299_792_458                       # 195 kHz
        got = [float(hpf_db(f, a, b)) for a, b in ((175e3, 350e3), (350e3, 350e3), (700e3, 350e3), (700e3, 700e3))]
        np.testing.assert_allclose(got, [-8.8, -12.5, -17.7, -22.9], atol=0.1)


class AnalyzerTest(unittest.TestCase):
    def test_chest_bin_range_and_heart_band_of_a_known_motion(self):
        for tag in ("A", "B"):
            cfg = RadarConfig.from_file(HPF_DIR / f"HPF_test_{tag}.cfg")
            an = Analyzer(cfg)
            frames = frames_of(cfg, 8.0)
            for i in range(0, len(frames), 100):
                an.push(frames[i:i + 100])
            an.slow()
            s = an.snapshot()
            with self.subTest(tag):
                self.assertEqual(an.bin, cfg.range_bin(0.45))
                c = s["chest"]
                self.assertAlmostEqual(c["range_cm"], 45.0, delta=3.0)
                self.assertAlmostEqual(c["if_khz"], 2 * cfg.slope_hz_per_s * c["range_cm"] / 100 / 299_792_458 / 1e3, delta=0.5)
                self.assertGreater(c["snr_chirp_db"], 25.0)
                self.assertAlmostEqual(c["heart_rms_um"], 1e3 * HEART_MM / np.sqrt(2), delta=60.0)       # about 141 um
                snr_frame = 10 ** (c["snr_chirp_db"] / 10) * cfg.num_loops * cfg.chirps_per_loop * cfg.num_rx
                self.assertAlmostEqual(c["noise_um"], 1e6 * cfg.wavelength_m / (4 * np.pi) / np.sqrt(2 * snr_frame) * np.sqrt(9.2 / (cfg.frame_rate_hz / 2)), places=4)
                self.assertLess(c["noise_um"], 1.0)                                             # micrometres, not millimetres
                self.assertGreater(s["adc_peak"], 1000)
                self.assertEqual(s["adc"].shape, (cfg.num_rx, cfg.num_samples))
                row = an.note_row(8.0, 0, 800)
                self.assertEqual(row["frames"], 800)
                self.assertIn("align_az_deg", row)                                              # chest and alignment numbers together
                self.assertIn("snr_chirp_db", row)
                # the noise floor of synthetic noise is flat: no dip towards low IF that a high-pass filter would make
                low = s["floor_rel_db"][(s["if_hz"] > 40e3) & (s["if_hz"] < 300e3)]
                self.assertLess(abs(float(np.median(low))), 2.0)


class AlignmentTest(unittest.TestCase):
    def tearDown(self):
        calibration.use(None)

    def analyzed(self, cfg, **where):
        an = Analyzer(cfg)
        frames = frames_of(cfg, 6.0, **where)
        for i in range(0, len(frames), 100):
            an.push(frames[i:i + 100])
        an.slow()
        return an

    def test_range_and_direction_of_a_target_off_to_one_side(self):
        cfg = RadarConfig.from_file(HPF_DIR / "HPF_test_A.cfg")
        for range_m, az, el in ((0.50, 0.0, 0.0), (0.47, 12.0, 0.0), (0.53, -8.0, 6.0)):
            with self.subTest(range_m=range_m, az=az, el=el):
                place = self.analyzed(cfg, range_m=range_m, az_deg=az, el_deg=el).place
                self.assertTrue(place["found"])
                self.assertAlmostEqual(place["range_cm"], 100 * range_m, delta=1.0)
                self.assertAlmostEqual(place["az_deg"], az, delta=3.0)
                self.assertAlmostEqual(place["el_deg"], el, delta=3.0)
                self.assertFalse(place["angle_zero"])

    def test_range_follows_each_cfg(self):
        """The same distances read right with the slope / rate / window of A, B and C."""
        for tag in "ABC":
            cfg = RadarConfig.from_file(HPF_DIR / f"HPF_test_{tag}.cfg")
            for range_m in (0.40, 0.50, 0.60):
                with self.subTest(tag=tag, range_m=range_m):
                    place = self.analyzed(cfg, range_m=range_m).place
                    self.assertEqual(place["kind"], "moving")
                    self.assertAlmostEqual(place["range_cm"], 100 * range_m, delta=0.7)

    def test_the_breathing_chest_wins_over_a_stronger_fixed_object(self):
        """A stand at 37 cm three times stronger than the chest at 50 cm (what the room had): the chest is the target."""
        for tag in "ABC":
            cfg = RadarConfig.from_file(HPF_DIR / f"HPF_test_{tag}.cfg")
            with self.subTest(tag=tag):
                an = Analyzer(cfg)
                frames = chest_and_stand(cfg, 6.0, 0.50, 0.37, 9000.0)
                for i in range(0, len(frames), 100):
                    an.push(frames[i:i + 100])
                an.slow()
                self.assertEqual(an.place["kind"], "moving")
                self.assertAlmostEqual(an.place["range_cm"], 50.0, delta=1.0)
                self.assertAlmostEqual(an.snapshot()["chest"]["range_cm"], 50.0, delta=1.0)

    def test_a_static_plate_is_found_too(self):
        cfg = RadarConfig.from_file(HPF_DIR / "HPF_test_A.cfg")
        an = Analyzer(cfg)
        cube = synthetic.adc_cube(cfg, 600, 0.50, az_deg=5.0, amplitude=3000.0)
        frames = [Frame(k, synthetic.encode_2lane(cube[k], cfg.sample_swap == 1), 0) for k in range(600)]
        for i in range(0, 600, 100):
            an.push(frames[i:i + 100])
        an.slow()
        self.assertTrue(an.place["found"])
        self.assertEqual(an.place["kind"], "static")
        self.assertAlmostEqual(an.place["az_deg"], 5.0, delta=3.0)

    def test_angle_zero_makes_the_present_direction_straight_ahead(self):
        cfg = RadarConfig.from_file(HPF_DIR / "HPF_test_A.cfg")
        an = self.analyzed(cfg, range_m=0.50, az_deg=11.0, el_deg=-4.0)
        cal = an.angle_zero()
        self.assertIsNotNone(cal)
        calibration.use(cal)
        an.slow()
        self.assertLess(abs(an.place["az_deg"]), 1.0)
        self.assertLess(abs(an.place["el_deg"]), 1.0)
        self.assertTrue(an.place["angle_zero"])

    def test_nothing_in_the_gate_is_not_a_target(self):
        cfg = RadarConfig.from_file(HPF_DIR / "HPF_test_A.cfg")
        place = self.analyzed(cfg, range_m=1.40).place
        self.assertTrue(place is None or not place["found"] or abs(place["range_cm"] - 140) > 50)


class StoreTest(unittest.TestCase):
    def test_gaps_and_damaged_frames_keep_the_frame_offsets(self):
        cfg = RadarConfig.from_file(HPF_DIR / "HPF_test_A.cfg")
        bpf = cfg.bytes_per_frame
        with tempfile.TemporaryDirectory() as tmp:
            store = DataStore(Path(tmp), HPF_DIR / "HPF_test_A.cfg", cfg, "unit test")
            for index, missing in ((0, 0), (1, 0), (2, 1456), (5, 0), (6, 0)):          # frames 3 and 4 never came
                store.write_frame(Frame(index, bytes([index + 1]) * bpf, missing), 100.0 + index / 200)
            store.firmware = "test"
            store.close()
            rec = Recording.load(store.path)
            self.assertEqual(rec.num_frames, 7)
            raw = (store.path / "adc_data.bin").read_bytes()
            self.assertEqual([raw[k * bpf] for k in range(7)], [1, 2, 3, 0, 0, 6, 7])           # holes are zeros
            meta = json.loads((store.path / "meta.json").read_text(encoding="utf-8"))
            self.assertEqual((meta["frames_complete"], meta["frames_skipped"], meta["frames_damaged"]), (7, 2, 1))
            self.assertEqual(meta["bytes_missing"], 1456 + 2 * bpf)
            self.assertEqual((meta["missing_stretches"], meta["damaged_stretches"]), ([[3, 2]], [[2, 1, 1456]]))
            self.assertEqual((store.path / "config_file.cfg").read_bytes(), (HPF_DIR / "HPF_test_A.cfg").read_bytes())
            self.assertIn("HPF_test_A_unit_test", store.path.name)

    def test_a_limit_stops_the_file_at_exactly_that_many_frames(self):
        cfg = RadarConfig.from_file(HPF_DIR / "HPF_test_A.cfg")
        with tempfile.TemporaryDirectory() as tmp:
            store = DataStore(Path(tmp), HPF_DIR / "HPF_test_A.cfg", cfg, "", 10)
            for k in range(25):
                store.write_frame(Frame(k, bytes(cfg.bytes_per_frame), 0), 100.0 + k / 200)
            store.close()
            self.assertEqual((store.path / "adc_data.bin").stat().st_size, 10 * cfg.bytes_per_frame)
            self.assertEqual(Recording.load(store.path).num_frames, 10)

    def test_a_failed_start_leaves_no_folder(self):
        cfg = RadarConfig.from_file(HPF_DIR / "HPF_test_A.cfg")
        with tempfile.TemporaryDirectory() as tmp:
            store = DataStore(Path(tmp), HPF_DIR / "HPF_test_A.cfg", cfg)
            store.discard()
            self.assertEqual(list(Path(tmp).iterdir()), [])


class WindowTest(unittest.TestCase):
    def pump(self, seconds, until=lambda: False):
        end = time.time() + seconds
        while time.time() < end and not until():
            app.processEvents()
            time.sleep(0.02)

    def test_record_for_a_few_seconds_writes_the_folder_and_draws_every_plot(self):
        cfg = RadarConfig.from_file(HPF_DIR / "HPF_test_A.cfg")
        frames = frames_of(cfg, 8.0)
        with tempfile.TemporaryDirectory() as tmp:
            args = type("A", (), {"cfg": str(HPF_DIR / "HPF_test_A.cfg"), "out": tmp, "port": "COM4", "packet_delay": 25,
                                         "seconds": 0, "note": "", "autostart": False, "close_when_done": False,
                                         "range_min_cm": 45.0, "range_max_cm": 50.0, "tol_deg": 3.0})()
            old = datarec_app.RadarSource
            datarec_app.RadarSource = lambda config, opts, log=None: PacedSource(config, frames, drop={500})
            try:
                w = datarec_app.DataRecorderWindow(args)
                w.seconds.setValue(0)
                w.note.setText("window test")
                w.combo.setCurrentIndex(max(0, w.combo.findText(r"hpf_test\HPF_test_A.cfg")))
                w.start()
                self.pump(10, lambda: w.engine is not None)
                self.assertIsNotNone(w.engine)
                self.pump(7.5, lambda: w.engine.source.done and w.engine.source.queue.empty())
                self.pump(1.5)
                self.assertIsNotNone(w.engine.snapshot["chest"])
                self.assertIn("chest bin", w.status.text())
                self.assertGreater(len(w.c_disp.getData()[0]), 100)
                w.stop()
                self.pump(10, lambda: w.engine is None)
                self.assertIsNone(w.engine)
                folder = next(Path(tmp).iterdir())
                self.assertTrue(folder.name.endswith("_HPF_test_A_window_test"))
                for name in ("adc_data.bin", "config_used.cfg", "config_file.cfg", "meta.json", "metrics.csv", "screen.png", "messages.txt"):
                    self.assertTrue((folder / name).stat().st_size > 0, name)
                meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
                self.assertEqual((meta["frames_skipped"], meta["bytes_missing"]), (1, cfg.bytes_per_frame))
                self.assertEqual(meta["missing_stretches"], [[500, 1]])
                self.assertEqual(Recording.load(folder).num_frames, meta["frames_complete"])
            finally:
                datarec_app.RadarSource = old

    def test_align_mode_writes_nothing_and_set_zero_saves_the_file(self):
        cfg = RadarConfig.from_file(HPF_DIR / "HPF_test_A.cfg")
        frames = frames_of(cfg, 8.0, range_m=0.52, az_deg=9.0)
        with tempfile.TemporaryDirectory() as tmp:
            args = type("A", (), {"cfg": str(HPF_DIR / "HPF_test_A.cfg"), "out": tmp, "port": "COM4", "packet_delay": 25,
                                  "seconds": 0, "note": "", "autostart": False, "close_when_done": False,
                                  "range_min_cm": 45.0, "range_max_cm": 50.0, "tol_deg": 3.0})()
            old = datarec_app.RadarSource
            datarec_app.RadarSource = lambda config, opts, log=None: PacedSource(config, frames)
            try:
                w = datarec_app.DataRecorderWindow(args)
                w.combo.setCurrentIndex(max(0, w.combo.findText(r"hpf_test\HPF_test_A.cfg")))
                w.toggle_align()
                self.pump(10, lambda: w.engine is not None)
                self.assertTrue(w.aligning and w.store is None)
                self.pump(8, lambda: w.engine.source.done and w.engine.source.queue.empty())
                self.pump(2.0)
                self.assertIn("2.0 cm", w.distance_label.text())                       # 52.0 against 45-50: two centimetres too far, so closer
                self.assertIn("closer to", w.distance_label.text())
                self.assertIn("azimuth", w.angle_label.text())
                self.assertIn("NO angle zero", w.angle_label.text())
                w.set_zero()
                self.assertTrue((Path(tmp) / "angle_zero.json").exists())
                self.assertTrue(calibration.active().phase_deg)
                w.toggle_align()
                self.pump(10, lambda: w.engine is None)
                self.assertEqual(list(p.name for p in Path(tmp).iterdir()), ["angle_zero.json"])        # no recording folder
                # a new window loads the zero it finds
                calibration.use(None)
                datarec_app.DataRecorderWindow(args)
                self.assertTrue(calibration.active().phase_deg)
            finally:
                datarec_app.RadarSource = old
                calibration.use(None)


if __name__ == "__main__":
    unittest.main()
