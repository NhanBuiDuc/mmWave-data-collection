"""radarpipe.pose on made data: reflectors and their directions from raw frames, the pose of a turned radar, what
one reflector cannot tell, the drawing's antennas against the angle convention. Run: python -m unittest tests.test_pose
(PYTHONPATH=src)."""
from __future__ import annotations

from types import SimpleNamespace
import queue
import unittest

import numpy as np

from radarpipe import calibration
from radarpipe.config import RadarConfig
from radarpipe.dsp import angle
from radarpipe.live.stream import Frame
from radarpipe.pose import chest as chest_mod, estimate
from radarpipe.pose.estimate import Reflector, Tracker, find_reflectors, responses
from tests import synthetic

V2 = "IWR6843AOP_BP_RawADC_v2_candidate.cfg"
ROOM = np.array([[0.35, 0.85, 0.05], [-0.70, 1.20, 0.30], [0.25, 1.90, -0.45], [-0.20, 2.50, 0.20]])   # m, reference axes


def config(frames: int) -> RadarConfig:
    return RadarConfig.from_commands(RadarConfig.from_file(synthetic.CONFIGS / V2).capture_commands(frames))


def seen_from(rot: np.ndarray, position=np.zeros(3), points=ROOM) -> list[Reflector]:
    """What a radar at this pose sees of the points, exactly."""
    out = []
    for p in (points - position) @ rot:
        r, az, el = angle.from_xyz(p)
        out.append(Reflector(r, az, el, 0.98, 30.0))
    return out


def frames_of(cfg: RadarConfig, rot: np.ndarray, count: int, start: int, seed: int) -> list[Frame]:
    """Raw frames of a radar at orientation `rot` looking at the ROOM points (one made target each)."""
    cube = 0
    for k, p in enumerate(ROOM @ rot):
        r, az, el = angle.from_xyz(p)
        cube = cube + synthetic.adc_cube(cfg, count, r, az_deg=az, el_deg=el, amplitude=1500.0,
                                         noise=20.0 if k == 0 else 0.0, seed=seed)
    return [Frame(start + f, synthetic.encode_2lane(cube[f], cfg.sample_swap == 1), 0) for f in range(count)]


class AnglesTest(unittest.TestCase):
    def test_round_trip_and_meaning(self):
        for turn, tilt, roll in ((0, 0, 0), (30, -10, 15), (-75, 40, -60), (120, 5, 170)):
            np.testing.assert_allclose(estimate.angles(estimate.rotation(turn, tilt, roll)), (turn, tilt, roll), atol=1e-9)
        beam = estimate.rotation(20, 0, 0) @ [0, 1, 0]
        self.assertLess(beam[0], 0)                          # turned + = beam to the left (x is right)
        self.assertGreater((estimate.rotation(0, 20, 0) @ [0, 1, 0])[2], 0)      # tilt + = beam up
        self.assertGreater((estimate.rotation(0, 0, 20) @ [0, 0, 1])[0], 0)      # roll + = top to the right

    def test_wahba_recovers_a_rotation(self):
        truth = estimate.rotation(33, -12, 25)
        radar = estimate.unit(np.random.default_rng(1).standard_normal((5, 3)))
        np.testing.assert_allclose(estimate.wahba(radar @ truth.T, radar, np.ones(5)), truth, atol=1e-9)


class TrackerTest(unittest.TestCase):
    def test_small_steps(self):
        tracker = Tracker()
        tracker.reset(seen_from(np.eye(3)), 0.0)
        self.assertEqual(tracker.state, "tracking")
        for k in range(1, 16):                                            # 10 steps, then held (the prior lags ~1 %)
            tracker.update(seen_from(estimate.rotation(3.0 * min(k, 10), -1.5 * min(k, 10), 2.0 * min(k, 10))), 0.1 * k)
        np.testing.assert_allclose(estimate.angles(tracker.rotation), (30, -15, 20), atol=0.05)
        self.assertEqual(len(tracker.matched), 4)
        self.assertLess(np.linalg.norm(tracker.position), 0.002)
        self.assertEqual(tracker.state, "tracking")

    def test_fast_turn_is_found_again_by_range(self):
        tracker = Tracker()
        tracker.reset(seen_from(np.eye(3)), 0.0)
        tracker.update(seen_from(estimate.rotation(-50, 0, 0)), 0.1)     # beyond the angle gate in one step
        np.testing.assert_allclose(estimate.angles(tracker.rotation), (-50, 0, 0), atol=0.05)
        self.assertTrue(tracker.searched)

    def test_one_reflector_keeps_the_roll(self):
        tracker = Tracker()
        tracker.reset(seen_from(np.eye(3), points=ROOM[:1]), 0.0)
        self.assertFalse(tracker.roll_known)
        self.assertEqual(tracker.state, "weak")
        truth = estimate.rotation(8, 5, 0)
        for k in range(1, 8):
            tracker.update(seen_from(truth, points=ROOM[:1]), 0.1 * k)
        seen = tracker.rotation @ seen_from(truth, points=ROOM[:1])[0].xyz + tracker.position
        self.assertLess(np.linalg.norm(seen - ROOM[0]), 0.001)           # the reflector is put back where it is ...
        self.assertFalse(tracker.roll_known)                              # ... and the roll is not claimed
        self.assertEqual(tracker.state, "weak")

    def test_moving_the_radar(self):
        """Moved 5 cm right and 2 cm down without turning: the position comes out of the 3-D points; the orientation,
        taken as a turn about the radar, is bent by the parallax of the near reflectors."""
        tracker = Tracker()
        tracker.reset(seen_from(np.eye(3)), 0.0)
        for k in range(1, 31):
            step = min(k, 5) * np.array([0.01, 0.0, -0.004])                # 5 cm right, 2 cm down, then held
            tracker.update(seen_from(np.eye(3), position=step), 0.1 * k)
        np.testing.assert_allclose(tracker.position, [0.05, 0.0, -0.02], atol=0.002)
        self.assertTrue(tracker.position_known)
        self.assertLess(max(abs(a) for a in estimate.angles(tracker.rotation)), 3.0)

    def test_wrong_reflector_is_left_out(self):
        tracker = Tracker()
        tracker.reset(seen_from(np.eye(3)), 0.0)
        found = seen_from(estimate.rotation(6, 0, 0))
        found[2] = Reflector(found[2].range_m, found[2].az_deg + 20, found[2].el_deg, 0.98, 30.0)   # a different object
        tracker.update(found, 0.1)
        self.assertNotIn(2, [i for i, _ in tracker.matched])
        np.testing.assert_allclose(estimate.angles(tracker.rotation), (6, 0, 0), atol=0.1)

    def test_lost(self):
        tracker = Tracker()
        tracker.reset(seen_from(np.eye(3)), 0.0)
        for k in range(1, 30):
            tracker.update([], 0.1 * k)
        self.assertEqual(tracker.state, "lost")


class FromFramesTest(unittest.TestCase):
    def setUp(self):
        calibration.use(None)

    def test_reflectors_from_raw_frames(self):
        cfg = config(50)
        frames = frames_of(cfg, np.eye(3), 50, 0, seed=3)
        lo, hi = cfg.bin_gate(*estimate.RANGE_M)
        x = responses(frames, cfg)[:, :, lo - 1:hi + 2]
        found = find_reflectors(x, cfg, lo - 1)
        self.assertEqual(len(found), len(ROOM))                           # no range sidelobe taken for a reflector
        for p in ROOM:
            r, az, el = angle.from_xyz(p)
            best = min(found, key=lambda f: abs(f.range_m - r))
            self.assertLess(abs(best.range_m - r), 0.01)
            self.assertLess(abs(best.az_deg - az), 0.5)
            self.assertLess(abs(best.el_deg - el), 0.5)
            self.assertGreater(best.coherence, 0.95)
        mirrored = find_reflectors(x, cfg, lo - 1, mirror=(True, False))
        np.testing.assert_allclose(sorted(f.az_deg for f in mirrored), sorted(-f.az_deg for f in found))

    def test_engine_follows_a_turning_radar(self):
        from radarpipe.pose.app import PoseEngine
        cfg = config(50)
        source = SimpleNamespace(queue=queue.Queue(), label="made frames", start=lambda: None, stop=lambda: None)
        engine = PoseEngine(source, cfg)
        engine._push(frames_of(cfg, np.eye(3), engine.window, 0, seed=4))
        engine.requests.put("reference")
        engine._update(0.0)
        self.assertEqual(len(engine.snapshot["landmarks"]), len(ROOM))
        for k in range(1, 6):
            engine._push(frames_of(cfg, estimate.rotation(4.0 * k, -2.0 * k, 3.0 * k), engine.window, k * engine.window, seed=4 + k))
            engine._update(0.1 * k)
        np.testing.assert_allclose(estimate.angles(engine.snapshot["rotation"]), (20, -10, 15), atol=1.0)
        self.assertEqual(engine.snapshot["state"], "tracking")


class PeopleTest(unittest.TestCase):
    """A breathing person (3 mm, 0.25 Hz) at 0.6 m and two still objects; then everything moving (the radar turned)."""
    PERSON, OBJECTS = (0.60, -15.0, 0.0), ((1.40, 30.0, 5.0), (2.20, -40.0, -5.0))

    def setUp(self):
        calibration.use(None)

    def frames(self, cfg, count, all_move=False):
        breathe = lambda t: 3.0 * np.sin(2 * np.pi * 0.25 * t)                         # noqa: E731
        cube = synthetic.adc_cube(cfg, count, self.PERSON[0], az_deg=self.PERSON[1], el_deg=self.PERSON[2],
                                  displacement_mm=breathe, amplitude=1500.0, noise=20.0, seed=7)
        for k, (r, az, el) in enumerate(self.OBJECTS):
            sway = (lambda t, k=k: 2.0 * np.sin(2 * np.pi * (0.4 + 0.1 * k) * t)) if all_move else None
            cube = cube + synthetic.adc_cube(cfg, count, r, az_deg=az, el_deg=el, displacement_mm=sway,
                                             amplitude=1500.0, noise=0.0)
        return [Frame(f, synthetic.encode_2lane(cube[f], cfg.sample_swap == 1), 0) for f in range(count)]

    def look(self, all_move=False):
        cfg = config(400)
        lo, hi = cfg.bin_gate(*estimate.RANGE_M)
        x = responses(self.frames(cfg, 400, all_move), cfg)[:, :, lo - 1:hi + 2]
        found = find_reflectors(x[-50:], cfg, lo - 1)
        people, moving = estimate.find_people(x, cfg, lo - 1, still=found)
        return people, moving, [f for f in found if not any(estimate.beside(p, f) for p in people)]

    def test_person_and_objects(self):
        people, moving, objects = self.look()
        self.assertFalse(moving)
        self.assertEqual(len(people), 1)
        r, az, el = self.PERSON
        self.assertLess(abs(people[0].range_m - r), 0.03)
        self.assertLess(abs(people[0].az_deg - az), 1.0)
        self.assertLess(abs(people[0].el_deg - el), 1.0)
        self.assertGreaterEqual(people[0].share_db, estimate.SHARE_DB)
        self.assertEqual(len(objects), len(self.OBJECTS))                 # the person is not also an object
        for (r, az, el) in self.OBJECTS:
            best = min(objects, key=lambda f: abs(f.range_m - r))
            self.assertLess(abs(best.range_m - r), 0.02)
            self.assertLess(abs(best.az_deg - az), 1.0)

    def test_radar_moving(self):
        people, moving, _ = self.look(all_move=True)
        self.assertTrue(moving)
        self.assertEqual(people, [])


class ChestTest(unittest.TestCase):
    """The heartbeat centre of a locked chest, on antenna responses made directly (no range FFT)."""

    def setUp(self):
        calibration.use(None)

    def test_circle_fit(self):
        t = np.linspace(0, 2.5, 300)
        z = (3 + 4j) + 2.0 * np.exp(1j * t)
        w = np.column_stack([z, (-5 + 1j) + 0.5 * np.exp(1j * 3 * t)])
        centres, radii = chest_mod.circle_fit(w)
        np.testing.assert_allclose(centres, [3 + 4j, -5 + 1j], atol=1e-6)
        np.testing.assert_allclose(radii, [2.0, 0.5], atol=1e-6)

    def test_steering_points_where_the_wave_comes_from(self):
        cfg = config(1)
        response = synthetic.element_phases(cfg, -20.0, 10.0).reshape(-1)             # az -20 (right), el 10 (down)
        h0, v0 = chest_mod.bearing(angle.to_xyz(np.array([1.0]), np.array([-20.0]), np.array([10.0]))[0])
        hh, vv = np.meshgrid(h0 + np.arange(-20, 21, 5.0), v0 + np.arange(-20, 21, 5.0))
        gain = np.abs(response @ chest_mod.steering(cfg, chest_mod.toward(hh.ravel(), vv.ravel())))
        best = int(np.argmax(gain))
        self.assertAlmostEqual(hh.ravel()[best], h0, places=6)
        self.assertAlmostEqual(vv.ravel()[best], v0, places=6)
        self.assertAlmostEqual(gain[best], 1.0, places=5)

    def test_heartbeat_centre(self):
        cfg, fs = config(1), 200.0
        r, az, el = 0.50, -12.0, 4.0
        t = np.arange(int(chest_mod.HEART_S * fs)) / fs
        moved = 3.0e-3 * np.sin(2 * np.pi * 0.25 * t) + 0.25e-3 * np.sin(2 * np.pi * 1.2 * t)   # breathing + heartbeat
        response = synthetic.element_phases(cfg, az, el).reshape(-1)
        first, res = 5, cfg.range_resolution_m
        b0 = int(round(r / res)) - first
        rng = np.random.default_rng(1)
        window = 20 * (rng.standard_normal((len(t), 12, 8)) + 1j * rng.standard_normal((len(t), 12, 8)))
        window[:, :, b0] += 1500 * np.exp(1j * (0.7 + 4 * np.pi * moved / cfg.wavelength_m))[:, None] * response
        window[:, :, b0] += 4000 * synthetic.element_phases(cfg, 30.0, 0.0).reshape(-1)        # a still object, same bin
        locked = angle.to_xyz(np.array([r]), np.array([az + 6.0]), np.array([el - 4.0]))[0]       # locked a little off
        chest = chest_mod.Chest(locked, 0.0, 0.0)
        true = angle.to_xyz(np.array([b0 + first]) * res, np.array([az]), np.array([el]))[0]
        errors = []
        for _ in range(5):                                       # once a second in the program: the grid recentres
            heart = chest_mod.heart_map(window.astype(np.complex64), cfg, first, fs, chest)
            errors.append(chest_mod.apart_deg(heart.xyz, true))
        self.assertLess(errors[0], 1.0)                          # 0.73 deg on this data
        self.assertLess(errors[-1], 0.3)                         # 0.21 deg
        self.assertAlmostEqual(float(heart.map_db.max()), 0.0, places=6)
        self.assertLess(abs(np.linalg.norm(heart.xyz) - (b0 + first) * res), 0.01)     # distance: the y axis
        self.assertEqual(heart.depth_db.shape, (len(heart.r_m), len(heart.h_deg)))
        self.assertGreaterEqual(len(heart.r_m), 5)                                     # +-15 cm of 4.7 cm bins
        self.assertLess(abs(heart.rate_bpm - 72.0), 3.0)
        self.assertLess(abs(heart.breath_bpm - 15.0), 2.0)
        self.assertGreater(heart.snr_db, 20.0)
        self.assertLess(abs(heart.rms_um - 250 / np.sqrt(2)), 40.0)


class DrawingTest(unittest.TestCase):
    def test_antennas_fit_the_angle_convention(self):
        """The phases the drawn antennas would see from a far reflector equal those dsp/angle expects (up to one
        constant): the drawing puts the antennas where the convention in use says they are."""
        from radarpipe.pose.app import PHASE_SIGN, antenna_layout
        calibration.use(None)
        cfg = config(1)
        k = 2 * np.pi / cfg.wavelength_m
        for mirror in ((False, False), (True, False), (False, True), (True, True)):
            at = antenna_layout(cfg, mirror)
            for az, el in ((25.0, 0.0), (0.0, -20.0), (-35.0, 15.0)):
                u = angle.to_xyz(np.array([1.0]), np.array([-az if mirror[0] else az]), np.array([-el if mirror[1] else el]))[0]
                drawn = np.array([[PHASE_SIGN * k * (at[f"TX{t}"] + at[f"RX{r}"]) @ u for r in cfg.rx_channels]
                                  for t in cfg.tx_order])
                _, signs = angle.virtual_array(cfg.tx_order, cfg.rx_channels)
                model = np.angle(synthetic.element_phases(cfg, az, el) * signs.reshape(drawn.shape))
                step = np.angle(np.exp(1j * (drawn - model)))
                self.assertLess(np.ptp(np.angle(np.exp(1j * (step - step.flat[0])))), 1e-6, (mirror, az, el))


if __name__ == "__main__":
    unittest.main()
