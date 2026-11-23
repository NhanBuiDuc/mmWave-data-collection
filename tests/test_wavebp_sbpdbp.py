"""wavebp_sbpdbp: everything between the raw radar file and the model input (implementation plan of
2026-10-07, part B and step A2). The plan's tests U1-U10 as far as they live in radarpipe, the array
geometry and its check with a reflector, the QC of a piece, and one session from the folder the
Recorder writes to the files `bp prepare` leaves.

No radar and no torch. Signals are made here and nowhere else: plane waves on a chosen array
geometry with chosen channel phases, and a chest 0.45 m away that breathes and beats 72 times a
minute. Everything is written into temporary folders. The made session uses the WaveBP chirp
sampled four times slower (64 samples, the same 4.4 cm bins, a quarter of the bytes): the code
takes every size from the configuration, and the real one is used wherever a file stays small.
"""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from radarpipe.bp import geometry as G
from radarpipe.bp import phase_calibration as PC
from radarpipe.bp import prepare
from radarpipe.bp import wavebp_inputs as W
from radarpipe.config import LIGHT_SPEED, RadarConfig
from radarpipe.dsp.spectral import range_fft
from radarpipe.io.recording import ADC_FILE, Recording
from radarpipe.recorder.plan import Step
from radarpipe.recorder.store import SessionStore, load_session
from tests import synthetic

WAVEBP_SHA = "3e88fcf81907d2275140d1e1b566ead516557e74f22f77d8992ca2c2b66b0576"      # contract 1.1: configs/wave_bp.cfg
WAVEBP = RadarConfig.from_file(synthetic.CONFIGS / synthetic.WAVEBP)
SMALL = RadarConfig.from_commands([c.replace(" 256 5000 ", " 64 1250 ") for c in synthetic.commands(synthetic.WAVEBP)])
TX, RX = (1, 3, 2), (1, 2, 3, 4)
# contract 1.3: dsp.angle's table for tx_order (1, 3, 2), written as x = -column, z = -row
ANGLE_X = [-1, -1, 0, 0, -1, -1, 0, 0, -3, -3, -2, -2]
ANGLE_Z = [-1, 0, -1, 0, -3, -2, -3, -2, -3, -2, -3, -2]
# the plan's A2 table (TI antGeometry in TI's channel order)
PLAN_X = [-1, -1, 0, 0, -3, -3, -2, -2, -1, -1, 0, 0]
PLAN_Z = [-1, 0, -1, 0, -3, -2, -3, -2, -3, -2, -3, -2]
CHEST_M, HEART_BPM = 0.45, 72.0


def chest(t):
    """Chest displacement in mm: breathing 15 /min with +-4 mm, heart 72 /min with +-0.25 mm."""
    return 4.0 * np.sin(2 * np.pi * 0.25 * t) + 0.25 * np.sin(2 * np.pi * HEART_BPM / 60 * t)


def scene(cfg, first: int, count: int, range_m: float, response, motion=None, amplitude: float = 2000.0,
          noise: float = 20.0, seed: int = 0) -> np.ndarray:
    """complex64 [frame, chirp, rx, sample] of frames first .. first+count-1: one reflector at
    `range_m` whose virtual channels (v = slot * n_rx + rx) answer with `response` [n_virt];
    `motion(t)` moves it (mm)."""
    rng = np.random.default_rng(seed + first)
    fast = np.exp(2j * np.pi * (2 * range_m * cfg.slope_hz_per_s / LIGHT_SPEED) * np.arange(cfg.num_samples) / cfg.sample_rate_hz)
    t = (first + np.arange(count))[:, None] / cfg.frame_rate_hz + np.arange(cfg.chirps_per_frame)[None, :] * cfg.chirp_period_s
    slow = np.exp(4j * np.pi * motion(t) * 1e-3 / cfg.wavelength_m) if motion else np.ones(t.shape, complex)
    per_chirp = np.asarray(response).reshape(cfg.chirps_per_loop, cfg.num_rx)[np.arange(cfg.chirps_per_frame) % cfg.chirps_per_loop]
    cube = amplitude * slow[:, :, None, None] * per_chirp[None, :, :, None] * fast
    cube = cube + noise * (rng.standard_normal(cube.shape) + 1j * rng.standard_normal(cube.shape))
    return cube.astype(np.complex64)


def recording(root: Path, name: str, cfg, parts: list) -> Path:
    """A recording folder as `radarpipe record` leaves it, from cubes [frame, chirp, rx, sample]."""
    data = b"".join(synthetic.encode_2lane(cube, cfg.sample_swap == 1) for cube in parts)
    return Recording.create(root, cfg, list(cfg.commands), data, {"synthetic": True}, name=name).path


def board_errors(seed: int = 5) -> np.ndarray:
    """Fixed phase of every virtual channel, as a board has them."""
    return np.exp(1j * np.random.default_rng(seed).uniform(-np.pi, np.pi, SMALL.chirps_per_loop * SMALL.num_rx))


def calibration_of(errors: np.ndarray, cfg, name: str = "calib_test_1", checked: bool = True) -> PC.PhaseCalibration:
    """The calibration a reflector straight ahead gives on a board with these channel phases."""
    pos = G.positions(cfg.tx_order, cfg.rx_channels)
    return PC.PhaseCalibration(name, PC.config_sha256(cfg), 1.0, cfg.range_bin(1.0), errors[0] / errors, np.zeros(len(errors)),
                               {"x": pos[:, 0].tolist(), "z": pos[:, 1].tolist()}, {"passed": True} if checked else None, "angle")


class ConfigTest(unittest.TestCase):
    """U1: the numbers of the plan's table A1, for the configuration whose hash the plan names. In the
    repo that is configs/wave_bp.cfg (the plan calls the file base_line.cfg)."""

    def test_u1_values_of_table_a1(self):
        cfg = WAVEBP
        self.assertEqual(prepare.config_sha256(cfg), WAVEBP_SHA)
        # RadarConfig works with the slope written in the cfg (66.5), not with the chip's 66.481 (code 1836)
        self.assertEqual(cfg.slope_mhz_per_us, 66.5)
        self.assertAlmostEqual(cfg.slope_mhz_per_us, 66.481, delta=0.02)
        band_ghz = cfg.slope_hz_per_s * cfg.num_samples / cfg.sample_rate_hz / 1e9
        self.assertAlmostEqual(band_ghz, 3.404, delta=0.002)
        self.assertAlmostEqual(cfg.range_resolution_m, 0.04404, delta=5e-5)          # 0.04402 with the cfg's slope
        self.assertAlmostEqual(cfg.center_freq_hz, 62.10e9, delta=2e6)
        self.assertAlmostEqual(cfg.wavelength_m, 4.8275e-3, delta=2e-6)
        self.assertEqual((cfg.num_samples, cfg.sample_rate_hz), (256, 5.0e6))
        self.assertEqual((cfg.chirps_per_frame, cfg.tx_order), (12, (1, 3, 2)))
        self.assertEqual((cfg.frame_rate_hz, cfg.bytes_per_frame), (200, 49152))
        self.assertEqual([cfg.range_bin(m) for m in (0.30, 0.40, 0.45, 0.50, 0.70)], [7, 9, 10, 11, 16])
        # the gate goes through bin_gate: the bins whose centres lie in 0.30-0.70 m (bin 16 is centred at 0.704 m)
        self.assertEqual(cfg.bin_gate(*W.GATE_M), (7, 15))

    def test_the_hash_is_that_of_the_command_lines_whatever_the_frame_count(self):
        counted = RadarConfig.from_commands(WAVEBP.capture_commands(600))            # as `radarpipe record` stores it
        self.assertEqual(prepare.config_sha256(counted), WAVEBP_SHA)
        self.assertNotEqual(prepare.config_sha256(SMALL), WAVEBP_SHA)
        self.assertRegex(prepare.code_version(), r"^radarpipe \d+\.\d+\.\d+\+[0-9a-f]{12}$")


class DecodeTest(unittest.TestCase):
    """U2: a made adc_data.bin of 3 frames with known numbers through the reading path of prepare."""

    def test_u2_layout_tx_order_and_iq(self):
        cfg = WAVEBP
        frames, chirps, rx, samples = 3, cfg.chirps_per_frame, cfg.num_rx, cfg.num_samples
        count = np.arange(frames * chirps * rx * samples).reshape(frames, chirps, rx, samples)
        i, q = count - 18432, 18431 - count
        words = np.empty((frames, chirps, rx, samples // 2, 4), "<i2")      # sampleSwap = 1: Q first in the stream
        words[..., 0], words[..., 1] = q[..., 0::2], q[..., 1::2]
        words[..., 2], words[..., 3] = i[..., 0::2], i[..., 1::2]
        with tempfile.TemporaryDirectory() as tmp:
            rec = Recording.create(Path(tmp), cfg, list(cfg.commands), words.tobytes(), {}, name="rec")
            adc, raw = prepare.read_frames(Recording.load(rec.path), 0, frames)
            later, _ = prepare.read_frames(rec, 1, frames)
            past_the_end, few_words = prepare.read_frames(rec, 2, 9)
            folder_given = prepare.open_source(rec.path)
            live = prepare.open_source(rec.path, {"gaps": [[1, 1]]})         # meta.json is not opened then
            self.assertEqual((live.meta, live.num_frames, prepare.open_source(live) is live), ({"gaps": [[1, 1]]}, 3, True))
        self.assertEqual((adc.shape, adc.dtype), ((frames, chirps, rx, samples), np.complex64))
        np.testing.assert_array_equal(adc.real, i)
        np.testing.assert_array_equal(adc.imag, q)
        np.testing.assert_array_equal(raw, words.ravel())
        np.testing.assert_array_equal(later, adc[1:])
        self.assertEqual((past_the_end.shape[0], few_words.size), (1, cfg.bytes_per_frame // 2))
        self.assertEqual(folder_given.config.num_samples, samples)
        self.assertEqual(prepare.adc_limits(raw), (0, 18432))
        # chirp c is TX (1, 3, 2)[c % 3]; virtual channel v = slot * 4 + rx holds the mean of that TX's 4 loops
        self.assertEqual((cfg.tx_per_chirp, cfg.sample_swap), ((1, 3, 2), 1))
        prof = W.range_profiles(adc, cfg)
        self.assertEqual(prof.shape, (frames, chirps // cfg.num_loops * rx, cfg.num_range_bins))
        for slot in range(cfg.chirps_per_loop):
            for r in range(rx):
                want = range_fft(adc[:, slot::cfg.chirps_per_loop, r].mean(axis=1))
                np.testing.assert_allclose(prof[:, slot * rx + r], want, rtol=1e-5, atol=1e-3)

    def test_words_at_the_limits_are_counted(self):
        words = np.array([0, 5, -32768, 32767, 32767, -32767, 100], "<i2")
        self.assertEqual(prepare.adc_limits(words), (3, 32768))
        self.assertEqual(prepare.adc_limits(words[:2]), (0, 5))
        self.assertEqual(prepare.adc_limits(words[:0]), (0, 0))


class RangeTest(unittest.TestCase):
    """U3: range FFT and the mean over the loops."""

    @classmethod
    def setUpClass(cls):
        cls.cfg, cls.frames, rng = WAVEBP, 200, np.random.default_rng(0)
        n, cls.tone = cls.cfg.num_samples, 10
        phase = 0.5 * np.sin(2 * np.pi * 1.2 * np.arange(cls.frames) / cls.cfg.frame_rate_hz)
        shape = (cls.frames, cls.cfg.chirps_per_frame, cls.cfg.num_rx, n)
        cls.adc = np.exp(1j * (2 * np.pi * cls.tone * np.arange(n) / n + phase[:, None, None, None])) * np.ones(shape)
        cls.adc += 0.01 * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
        cls.noise = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
        cls.prof = W.range_profiles(cls.adc, cls.cfg)

    def test_u3_a_tone_at_bin_10_is_the_chest_bin(self):
        cfg, prof = self.cfg, self.prof
        self.assertEqual(prof.shape, (self.frames, cfg.chirps_per_loop * cfg.num_rx, cfg.num_range_bins))
        k = W.chest_bin(prof, cfg.bin_gate(*W.GATE_M))
        self.assertEqual(k, self.tone)
        kept = W.keep_bins(prof, k)
        self.assertEqual(kept.shape, (prof.shape[1], len(W.BIN_OFFSETS), self.frames))
        np.testing.assert_array_equal(kept[:, W.CHEST_INDEX], prof[:, :, k].T)
        np.testing.assert_array_equal(kept[:, -1], prof[:, :, k + 2].T)
        self.assertAlmostEqual(float(np.abs(prof[:, :, k]).mean()), 1.0, delta=0.01)      # the repo's window: unit gain

    def test_u3_four_loops_lower_the_noise_by_6_db(self):
        single = np.mean(np.abs(range_fft(self.noise[:, :1])) ** 2)
        averaged = np.mean(np.abs(W.range_profiles(self.noise, self.cfg)) ** 2)
        self.assertAlmostEqual(10 * np.log10(single / averaged), 6.0, delta=1.0)

    def test_only_the_bins_asked_for_and_the_same_numbers_in_chunks(self):
        cfg, lead = self.cfg, 18
        few = W.range_profiles(self.adc, cfg, lead)
        np.testing.assert_array_equal(few, self.prof[:, :, :lead])
        np.testing.assert_array_equal(W.keep_bins(few[:, :, 8:], 10, first_bin=8), W.keep_bins(self.prof, 10))
        with self.assertRaises(ValueError):
            W.keep_bins(few, lead - 2)                                # bin k + 2 is not there
        with self.assertRaises(ValueError):
            W.range_profiles(self.adc[:, :6], cfg)                    # not a whole frame of chirps
        asked, pauses = [], []
        read = lambda a, b: asked.append((a, b)) or self.adc[a:b]
        with mock.patch.object(W, "CHUNK_BYTES", 64 * cfg.bytes_per_frame):
            chunked = W.range_profiles_chunked(read, cfg, 0, self.frames, lead, lambda: pauses.append(1))
            short = W.range_profiles_chunked(lambda a, b: self.adc[a:min(b, 100)], cfg, 0, self.frames, lead)
        self.assertEqual((asked, len(pauses)), ([(0, 64), (64, 128), (128, 192), (192, 200)], 4))
        np.testing.assert_array_equal(chunked, few)
        self.assertEqual(len(short), 100)                              # the file ended early
        self.assertEqual(W.range_profiles_chunked(read, cfg, 5, 5, lead).shape, (0, few.shape[1], lead))


class LostFramesTest(unittest.TestCase):
    """U5: lost frames."""

    def test_u5_short_gaps_are_filled_and_long_ones_reject(self):
        ramp = np.arange(100, dtype=complex)[:, None] * np.ones((1, 3)) * (1 + 2j)
        lost = np.zeros(100, bool)
        lost[40:42] = True
        holed = ramp.copy()
        holed[lost] = 0
        filled, ok = W.fill_gaps(holed, lost, max_lost_pct=5)
        self.assertTrue(ok)
        np.testing.assert_allclose(filled, ramp)
        three = np.zeros(100, bool)
        three[40:43] = True
        back, ok = W.fill_gaps(holed, three, max_lost_pct=5)
        self.assertFalse(ok)
        self.assertIs(back, holed)
        untouched, ok = W.fill_gaps(ramp, np.zeros(100, bool))
        self.assertTrue(ok and untouched is ramp)

    def test_u5_more_than_a_tenth_of_a_percent_or_a_gap_at_the_edge_rejects(self):
        prof = np.ones((2000, 2, 4), complex)
        for frames, want in (((500, 1500), True), ((500, 501), True), ((500, 900, 1500), False), ((0,), False), ((1999,), False)):
            lost = np.zeros(2000, bool)
            lost[list(frames)] = True
            self.assertEqual(W.fill_gaps(prof, lost)[1], want, frames)       # limits: 2 frames in a row, 0.1 % = 2 of 2000
        self.assertEqual((W.MAX_GAP_FRAMES, W.MAX_LOST_PCT), (2, 0.1))

    def test_lost_frames_are_what_meta_json_lists(self):
        meta = {"gaps": [[10, 3]], "frames_skipped": 3, "lossy_runs": [[20, 2, 4096]], "lossy_frames": 2}
        self.assertEqual(np.flatnonzero(prepare.lost_mask(meta, 0, 30)).tolist(), [10, 11, 12, 20, 21])
        self.assertEqual(np.flatnonzero(prepare.lost_mask(meta, 11, 21)).tolist(), [0, 1, 9])     # counted from frame 11
        self.assertFalse(prepare.lost_mask({}, 0, 30).any())
        self.assertEqual(np.flatnonzero(prepare.lost_mask({}, 0, 30, stored=27)).tolist(), [27, 28, 29])
        # the lists stop at 1000 entries: beyond the last listed run nothing is known, so everything counts as lost
        more = {**meta, "lossy_frames": 5}
        self.assertEqual(np.flatnonzero(prepare.lost_mask(more, 0, 30)).tolist(), [10, 11, 12, 20, 21] + list(range(22, 30)))
        self.assertTrue(prepare.lost_mask({"gaps": [], "frames_skipped": 7}, 0, 30).all())
        self.assertEqual([prepare.longest_run(m) for m in ([0, 1, 1, 0, 1], [0, 0], [1, 1, 1], [])], [2, 0, 3, 0])
        self.assertEqual(prepare.margins(meta, 30, 60, 100, 5.0), (5, 5))
        self.assertEqual(prepare.margins(meta, 22, 97, 100, 5.0), (0, 0))        # a lost frame before, the file ends after
        self.assertEqual(prepare.margins(meta, 3, 60, 100, 5.0), (0, 5))         # the file starts too late


class ResampleTest(unittest.TestCase):
    """U6: 200 -> 125 Hz with a large static part, as at the chest bin."""

    @staticmethod
    def signal(t):
        return (3 + 2j) + 0.1 * np.exp(1j * 0.5 * np.sin(2 * np.pi * 1.2 * t))

    def test_u6_the_whole_piece_is_right_ends_included(self):
        out = W.to_125hz(self.signal(np.arange(12000) / 200.0), 200.0)
        self.assertEqual(out.shape, (7500,))
        self.assertLess(np.abs(out - self.signal(np.arange(7500) / 125.0)).max(), 2e-3)
        self.assertEqual(W.to_125hz(np.ones((2, 3, 1000), np.complex64), 250.0).shape, (2, 3, 500))     # the ratio follows the rate
        self.assertEqual(W.to_125hz(np.ones(1000, np.complex64), 200.0).dtype, np.complex64)
        self.assertEqual([W.samples_125hz(f, 200.0) for f in (12000, 7200, 2000)], [7500, 4500, 1250])

    def test_u6_with_a_second_on_either_side_the_middle_is_the_same_and_the_ends_are_better(self):
        want = self.signal(np.arange(7500) / 125.0)
        plain = W.to_125hz(self.signal(np.arange(12000) / 200.0), 200.0)
        wide = W.cut_125hz(self.signal((np.arange(12400) - 200) / 200.0), 200.0, 200, 12000)
        before_only = W.cut_125hz(self.signal((np.arange(12200) - 200) / 200.0), 200.0, 200, 12000)
        self.assertEqual((wide.shape, before_only.shape), ((7500,), (7500,)))
        self.assertLess(np.abs(wide - plain)[100:-100].max(), 1e-6)
        self.assertLess(np.abs(wide - want).max(), 1e-4)                 # 1.2e-3 at the ends without the margin
        self.assertLess(np.abs(before_only - want)[:100].max(), 1e-4)
        self.assertLess(np.abs(before_only - want).max(), 2e-3)


class WindowTest(unittest.TestCase):
    """U7: the windows."""

    def test_u7_starts_of_a_minute(self):
        train, test = W.train_starts(7500), W.test_starts(7500)
        self.assertEqual((len(train), train[0], train[1], train[-1]), (51, 0, 128, 6400))
        self.assertEqual(test, [166, 1190, 2214, 3238, 4262, 5286, 6310])
        self.assertEqual((W.WINDOW, W.TRAIN_STEP, W.N_TEST_WINDOWS, W.MIN_TEST_WINDOWS, W.FS), (1024, 128, 7, 4, 125.0))

    def test_u7_a_shorter_piece_gets_as_many_test_windows_as_fit(self):
        self.assertEqual(W.test_starts(4500), [202, 1226, 2250, 3274])           # 36 s
        self.assertEqual(W.train_starts(4500), list(range(0, 3457, 128)))
        self.assertEqual((W.train_starts(1500), W.test_starts(1500)), ([0, 128, 256, 384], [238]))
        self.assertEqual((W.train_starts(1024), W.test_starts(1024)), ([0], [0]))
        self.assertEqual((W.train_starts(1000), W.test_starts(1000)), ([], []))
        self.assertTrue(all(0 <= s and s + W.WINDOW <= 7000 for s in W.test_starts(7000)))    # 6 windows, none outside

    def test_u7_the_motion_rule(self):
        blocks = np.array([10] * 30 + [12] * 30)
        self.assertTrue(W.window_ok(0, 10, blocks))
        self.assertFalse(W.window_ok(3500, 10, blocks))                  # the plan's example
        self.assertTrue(W.window_ok(2600, 10, blocks) and not W.window_ok(2727, 10, blocks))     # second 29 is the last good one
        self.assertTrue(W.window_ok(3500, 11, blocks) and not W.window_ok(3500, 11, blocks, tol=0))
        # a window that reaches into a second without a block is not kept (a trailing part of a second has none)
        self.assertEqual((W.window_ok(0, 10, np.full(8, 10)), W.window_ok(0, 10, np.full(9, 10))), (False, True))
        self.assertFalse(W.window_ok(-1, 10, blocks))
        prof = np.zeros((450, 2, 20), complex)
        prof[:200, :, 9], prof[200:, :, 12] = 1, 1
        np.testing.assert_array_equal(W.block_bins(prof, (7, 15), 200), [9, 12])       # 50 frames left over: no block

    def test_u7_no_window_touches_what_is_forbidden(self):
        blocks, train, test = np.full(60, 10), W.train_starts(7500), W.test_starts(7500)
        self.assertEqual(prepare.valid_starts(train, 10, blocks, []), train)
        bad = [(10.0, 10.5)]                                              # e.g. a motion flag, in seconds from the piece's start
        kept = prepare.valid_starts(train, 10, blocks, bad)
        self.assertEqual([s for s in train if s not in kept], list(range(256, 1281, 128)))
        self.assertEqual(prepare.valid_starts(test, 10, blocks, bad), [166, 2214, 3238, 4262, 5286, 6310])
        self.assertEqual(prepare.valid_starts(test, 10, blocks, [(0.0, 166 / 125)]), test)      # ends where the window starts
        self.assertEqual(prepare.valid_starts(test, 10, blocks, [(59.0, float("inf"))]), test)   # the last one ends at 58.7 s
        self.assertEqual(prepare.valid_starts(test, 10, blocks, [(-5.0, 1.33), (58.5, float("inf"))]), test[1:-1])
        moved = blocks.copy()
        moved[20] = 13
        self.assertEqual(prepare.valid_starts(test, 10, moved, []), [166, 1190, 3238, 4262, 5286, 6310])


class GeometryTest(unittest.TestCase):
    """The two geometry tables, U8 (steering) and U9 (BeamDA)."""

    def test_the_two_tables(self):
        angle, plan = G.positions(TX, RX), G.positions(TX, RX, "plan")
        np.testing.assert_array_equal(angle, np.column_stack([ANGLE_X, ANGLE_Z]))
        np.testing.assert_array_equal(plan, np.column_stack([PLAN_X, PLAN_Z]))
        self.assertEqual((angle.dtype, angle.shape), (float, (12, 2)))
        np.testing.assert_array_equal(plan[[0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7]], angle)       # groups 2 and 3 the other way round
        np.testing.assert_array_equal(G.positions((1, 2, 3), RX), plan)       # in TX order the repo's table is TI's
        self.assertEqual(G.positions((1,), (1, 2, 3, 4)).shape, (4, 2))
        for tx, rx in (((1, 3), RX), (TX, (1, 2, 3)), (TX, (4, 3, 2, 1))):
            with self.assertRaises(ValueError):
                G.positions(tx, rx, "plan")
        with self.assertRaises(ValueError):
            G.positions(TX, RX, "ti")
        self.assertEqual((len(G.GRID), G.GRID[0], G.GRID[1], G.GRID[13], G.GRID[-1]), (91, (-60, -30), (-50, -30), (-60, -20), (60, 30)))

    def test_u8_the_heart_band_source_is_found_beside_a_stronger_still_one(self):
        t = np.arange(7500) / 125.0
        heart = np.exp(1j * 0.3 * np.sin(2 * np.pi * 1.2 * t))
        for table in G.TABLES:
            with self.subTest(table=table):
                rng, pos = np.random.default_rng(0), G.positions(TX, RX, table)
                source = G.steering_vector(pos, 20, 10)
                x = source[:, None] * heart + 3.0 * G.steering_vector(pos, -40, -20)[:, None] * np.ones(len(t))
                x = x + 0.2 * (rng.standard_normal(x.shape) + 1j * rng.standard_normal(x.shape))
                self.assertEqual(G.best_direction(x, pos), (20, 10))
                energy = G.direction_energies(x, pos)
                self.assertEqual((energy.shape, G.GRID[int(np.argmax(energy))]), ((91,), (20, 10)))
                band = np.abs(np.fft.fftfreq(len(t), 1 / 125.0))
                band = (band >= W.HEART_BAND_HZ[0]) & (band <= W.HEART_BAND_HZ[1])
                for i in (0, 37, 90):                                 # the plan's way, one direction at a time
                    s = G.steer(x, G.steering_vector(pos, *G.GRID[i]))
                    self.assertAlmostEqual(energy[i] / (np.abs(np.fft.fft(s - s.mean()))[band] ** 2).sum(), 1.0, places=9)
                gains = [abs(G.steer(source, G.steering_vector(pos, az, el))) for az, el in G.GRID]
                self.assertEqual(G.GRID[int(np.argmax(gains))], (20, 10))
                self.assertAlmostEqual(max(gains), 1.0, places=12)
                self.assertEqual(G.steer(np.ones((12, 4, 5)), np.ones(12)).shape, (4, 5))

    def test_u9_beamda_views(self):
        rng, pos = np.random.default_rng(1), G.positions(TX, RX)
        win = rng.standard_normal((12, 4, 1024)) + 1j * rng.standard_normal((12, 4, 1024))
        views = G.beamda_views(win, pos, np.random.default_rng(7))
        self.assertEqual((views.shape, views.dtype), ((5, 2, 4, 1024), np.float32))
        for view in views:
            self.assertAlmostEqual(float(np.mean(view[0] ** 2 + view[1] ** 2)), 1.0, places=5)
        np.testing.assert_array_equal(views, G.beamda_views(win, pos, np.random.default_rng(7)))     # the seed decides
        self.assertFalse(np.array_equal(views[:4], G.beamda_views(win, pos, np.random.default_rng(8))[:4]))
        chosen = G.pick_directions(np.random.default_rng(7))
        self.assertEqual((len(chosen), len(set(chosen.tolist()))), (4, 4))
        for view, i in zip(views, chosen):
            np.testing.assert_array_equal(view, W.to_model_input(G.steer(win, G.steering_vector(pos, *G.GRID[i]))))
        # the single antenna: channel 0, divided by its RMS and nothing else
        np.testing.assert_allclose(views[4][0] + 1j * views[4][1], win[0] / np.sqrt(np.mean(np.abs(win[0]) ** 2)), atol=1e-6)

    def test_u9_one_row_of_four(self):
        for table, want, single in (("plan", [4, 6, 8, 10], 0), ("angle", [8, 10, 4, 6], 2)):
            pos = G.positions(TX, RX, table)
            idx, grid, one = G.row4(pos)
            self.assertEqual((idx.tolist(), one, idx[one]), (want, single, 4), table)
            np.testing.assert_array_equal(pos[idx, 0], [-3, -2, -1, 0])
            self.assertEqual(set(pos[idx, 1]), {-3.0})                # the lower of the two rows of four
            self.assertEqual(grid, tuple((az, 0) for az in range(-60, 61, 10)))
            rng = np.random.default_rng(2)
            win = rng.standard_normal((12, 4, 256)) + 1j * rng.standard_normal((12, 4, 256))
            views = G.beamda_views(win[idx], pos[idx], np.random.default_rng(3), single=one, grid=grid)
            self.assertEqual(views.shape, (5, 2, 4, 256))
            np.testing.assert_array_equal(views[4], W.to_model_input(win[4]))
            source = G.steering_vector(pos, 30, 0)[idx][:, None] * np.exp(2j * np.pi * 1.2 * np.arange(1000) / 125.0)
            self.assertEqual(G.best_direction(source, pos[idx], grid=grid), (30, 0))
        with self.assertRaises(ValueError):
            G.row4(G.positions((1,), RX))                             # a 2 x 2 array has no row of four


class LabelTest(unittest.TestCase):
    """U10: the label formula and the AHA groups."""

    def test_u10_groups_and_the_straight_line(self):
        cases = {(85, 55): 0, (110, 70): 1, (125, 75): 2, (135, 70): 3, (118, 85): 3, (145, 70): 4, (120, 95): 4,
                 (88, 82): 3, (125, 58): 2}                           # the plan's cases
        between = {(129.5, 70): 2, (139.5, 70): 3, (110, 89.5): 3, (119.9, 79.9): 1, (120.0, 79.9): 2, (89.9, 70): 0,
                   (100, 59.9): 0, (139.9, 89.9): 3, (140.0, 50): 4, (90.0, 60.0): 1}
        for (sbp, dbp), group in {**cases, **between}.items():
            self.assertEqual(W.aha_group(sbp, dbp), group, (sbp, dbp))
        self.assertEqual(W.AHA_GROUPS, ("hypotension", "normal", "elevated", "stage1", "stage2"))
        self.assertEqual((W.aha_category(88, 82), W.aha_category(125, 58)), (0, 0))      # the old path keeps its own rule
        np.testing.assert_allclose(W.segment_label(0.0, (100, 60), 100.0, (110, 70), 25.0), (102.5, 62.5))
        np.testing.assert_allclose(W.segment_label(340.6, (98, 67), 484.6, (101, 65), 340.6), (98, 67))

    def test_groups_with_too_few_people_are_merged(self):
        same = {g: g for g in range(5)}
        people = {f"p{i}": [g] for i, g in enumerate([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4])}
        self.assertEqual(W.aha_merge(people), same)
        self.assertEqual(W.aha_merge({"a": [1, 1, 2], "b": [1], "c": [1, 3]}), {g: 1 for g in range(5)})     # only normal has 3
        self.assertEqual(W.aha_merge({"a": [1], "b": [1]}), {g: W.SINGLE_EXPERT for g in range(5)})         # nobody has enough
        three = lambda *groups: {f"{g}{i}": [g] for g in groups for i in range(3)}
        self.assertEqual(W.aha_merge(three(1, 3)), {0: 1, 1: 1, 2: 1, 3: 3, 4: 3})       # elevated: the one nearer to normal
        self.assertEqual(W.aha_merge(three(0, 2, 4)), {0: 0, 1: 2, 2: 2, 3: 2, 4: 4})    # normal itself: the higher one
        self.assertEqual(W.aha_merge(three(1, 3), min_subjects=4), {g: 1 for g in range(5)})
        self.assertEqual((W.SINGLE_EXPERT, W.MIN_SUBJECTS_PER_EXPERT), (1, 3))


class CalibrationTest(unittest.TestCase):
    """U4 and plan A2: the phase calibration, its file, and the check of the geometry with a reflector."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root, cls.cfg = Path(cls.tmp.name), WAVEBP
        cls.errors = board_errors(11)
        cls.amps = np.ones(12)
        cls.amps[5] = 10 ** (-4 / 20)                                # one channel 4 dB down
        cls.straight = cls.reflector("straight", G.positions(TX, RX), 0, 0)
        cls.calib = PC.measure(cls.straight, calib_id="calib_test_1")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @classmethod
    def reflector(cls, name: str, pos: np.ndarray, az: float, el: float, cfg=None) -> Path:
        """A recording of a corner reflector 1 m away in direction (az, el), on an array `pos`."""
        cfg = cfg or cls.cfg
        response = cls.errors * cls.amps * G.steering_vector(pos, az, el)
        return recording(cls.root, name, cfg, [scene(cfg, 0, 40, 1.0 / np.cos(np.radians(max(abs(az), abs(el)))), response)])

    def test_u4_random_channel_phases_are_removed(self):
        rng = np.random.default_rng(0)
        offsets = np.exp(1j * rng.uniform(-np.pi, np.pi, 12))
        ref_bin = self.cfg.range_bin(PC.REFLECTOR_M)
        prof = np.ones((50, 12, 64), complex) * offsets[None, :, None]
        coef, amp_db = PC.calibration_coefficients(prof, ref_bin)
        fixed = PC.apply_calibration(prof, coef)[:, :, ref_bin].mean(axis=0)
        np.testing.assert_allclose(np.angle(fixed / fixed[0]), 0, atol=1e-9)
        np.testing.assert_allclose(np.abs(coef), 1, atol=1e-12)
        np.testing.assert_allclose(amp_db, 0, atol=1e-9)
        self.assertEqual(coef[0], 1)
        single = PC.apply_calibration(prof.astype(np.complex64), coef)
        self.assertEqual(single.dtype, np.complex64)

    def test_u4_measured_on_a_reflector_recording(self):
        calib, cfg = self.calib, self.cfg
        self.assertEqual((calib.calib_id, calib.cfg_sha256, calib.distance_m), ("calib_test_1", WAVEBP_SHA, 1.0))
        self.assertEqual((calib.ref_bin, cfg.range_bin(1.0)), (23, 23))
        left = np.angle(calib.phase_coef * self.errors / (calib.phase_coef[0] * self.errors[0]))
        self.assertLess(np.abs(left).max(), 0.01)                    # rad; what the noise of 40 frames leaves
        np.testing.assert_allclose(calib.amp_db, 20 * np.log10(self.amps), atol=0.05)
        self.assertEqual(calib.amp_warnings, [5])                    # more than 3 dB off: named, not corrected
        np.testing.assert_allclose(np.abs(calib.phase_coef), 1, atol=1e-12)
        np.testing.assert_array_equal(calib.positions(), G.positions(TX, RX))
        self.assertEqual((calib.geometry_table, calib.geometry_check, calib.source), ("angle", None, str(self.straight)))
        self.assertEqual(PC.measure(self.straight, table="plan").geometry["x"], PLAN_X)

    def test_u4_the_file_and_the_refusal_of_another_configuration(self):
        path = self.calib.save(self.root / "calibration" / "calib_test_1.json")
        loaded = PC.PhaseCalibration.load(path)
        np.testing.assert_allclose(loaded.phase_coef, self.calib.phase_coef, atol=1e-15)
        np.testing.assert_array_equal(loaded.amp_db, self.calib.amp_db)
        self.assertEqual((loaded.calib_id, loaded.cfg_sha256, loaded.ref_bin, loaded.distance_m, loaded.geometry,
                          loaded.geometry_table, loaded.created, loaded.source),
                         (self.calib.calib_id, WAVEBP_SHA, 23, 1.0, self.calib.geometry, "angle", self.calib.created,
                          str(self.straight)))
        stored = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(set(stored), {"calib_id", "cfg_sha256", "distance_m", "ref_bin", "phase_coef", "amp_db", "amp_warnings",
                                       "geometry", "geometry_table", "geometry_check", "created", "source", "notes"})
        self.assertEqual((len(stored["phase_coef"]), len(stored["phase_coef"][0]), stored["amp_warnings"]), (12, 2, [5]))
        loaded.require(WAVEBP_SHA, 12)
        with self.assertRaises(PC.CalibrationMismatch):
            loaded.require(PC.config_sha256(RadarConfig.from_file(synthetic.CONFIGS / synthetic.BASE)))
        with self.assertRaises(PC.CalibrationMismatch):
            loaded.require(WAVEBP_SHA, 4)
        self.assertTrue(issubclass(PC.CalibrationMismatch, ValueError))
        self.assertEqual(PC.next_path(self.root / "calibration").name[:6], "calib_")
        self.assertRegex(PC.next_path(self.root / "calibration").name, r"^calib_\d{8}_1\.json$")
        (self.root / "calibration" / PC.next_path(self.root / "calibration").name).write_text("{}", encoding="utf-8")
        self.assertRegex(PC.next_path(self.root / "calibration").name, r"^calib_\d{8}_2\.json$")

    def test_every_candidate_geometry_is_told_from_the_other_23(self):
        pos = G.positions(TX, RX)
        candidates = PC.candidate_geometries(pos, len(TX))
        self.assertEqual(len(candidates), 24)
        np.testing.assert_array_equal(candidates[0]["pos"], pos)
        for truth in candidates:
            report = PC.check_geometry(pos, len(TX), G.steering_vector(truth["pos"], 20, 0), G.steering_vector(truth["pos"], 0, 20))
            self.assertTrue(report["passed"], truth)
            self.assertEqual((tuple(report["chosen"]["slots"]), report["chosen"]["sign_x"], report["chosen"]["sign_z"]),
                             (truth["slots"], truth["sign_x"], truth["sign_z"]))
            self.assertEqual(sum(t["fits"] for t in report["tried"]), 1)
            self.assertEqual((report["az_found"], report["el_found"]), (20, 20))
        with self.assertRaises(ValueError):
            PC.check_geometry(pos, len(TX))

    def test_the_geometry_check_on_reflector_recordings(self):
        angle, plan = G.positions(TX, RX), G.positions(TX, RX, "plan")
        fresh = lambda: PC.PhaseCalibration.load(self.calib.save(self.root / "fresh.json"))
        # the reflector is where the table in the file says: the table is confirmed
        calib = fresh()
        report = PC.geometry_check(calib, self.reflector("az_angle", angle, 20, 0), self.reflector("el_angle", angle, 0, 20))
        self.assertEqual((report["passed"], report["which"], report["az_true"], report["el_true"]), (True, "current", 20.0, 20.0))
        self.assertEqual(report["chosen"], {"slots": [0, 1, 2], "sign_x": 1, "sign_z": 1})
        self.assertTrue(abs(report["az_found"] - 20) <= 5 and abs(report["el_found"] - 20) <= 5)
        self.assertEqual((len(report["tried"]), sum(t["fits"] for t in report["tried"])), (24, 1))
        self.assertTrue(0.9 <= report["az_bin"] * self.cfg.range_resolution_m <= 1.2)
        self.assertEqual((calib.geometry_table, calib.geometry_check is report), ("angle", True))
        np.testing.assert_array_equal(calib.positions(), angle)
        json.dumps(report)                                           # goes into the file as it is
        # the array is the plan's table (TX3 and TX2 the other way round): the check finds exactly that and says so
        calib = fresh()
        report = PC.geometry_check(calib, self.reflector("az_plan", plan, 20, 0), self.reflector("el_plan", plan, 0, 20))
        self.assertEqual((report["passed"], report["which"], report["chosen"]["slots"]), (True, "alternative", [0, 2, 1]))
        self.assertFalse(report["tried"][0]["fits"])                 # the table in the file fails
        self.assertGreater(abs(report["tried"][0]["az_peak"] - 20), 5)
        np.testing.assert_array_equal(calib.positions(), plan)
        self.assertEqual(calib.geometry_table, "angle/slots=0,2,1/x=+1/z=+1")
        again = PC.PhaseCalibration.load(calib.save(self.root / "checked.json"))
        self.assertEqual((again.geometry_check["passed"], again.geometry["x"]), (True, PLAN_X))
        # up and down the other way round
        calib = fresh()
        flipped = angle * (1, -1)
        report = PC.geometry_check(calib, self.reflector("az_flip", flipped, 20, 0), self.reflector("el_flip", flipped, 0, 20))
        self.assertEqual((report["which"], report["chosen"]), ("alternative", {"slots": [0, 1, 2], "sign_x": 1, "sign_z": -1}))
        np.testing.assert_array_equal(calib.positions(), flipped + 0.0)
        # an array none of the 24 describes: failure, and the file's geometry stays
        calib, line = fresh(), np.column_stack([np.arange(12.0), np.zeros(12)])
        report = PC.geometry_check(calib, self.reflector("az_line", line, 20, 0), self.reflector("el_line", line, 0, 20))
        self.assertEqual((report["passed"], report["which"], report["chosen"], report["geometry"]), (False, "none", None, None))
        np.testing.assert_array_equal(calib.positions(), angle)
        self.assertEqual((calib.geometry_table, calib.geometry_check["passed"]), ("angle", False))
        # one measurement cannot decide; a recording of another radar configuration is refused
        report = PC.geometry_check(fresh(), self.root / "az_angle")
        self.assertEqual((report["passed"], report["which"], report["el_found"]), (False, "incomplete", None))
        other = RadarConfig.from_file(synthetic.CONFIGS / synthetic.BASE)
        with self.assertRaises(PC.CalibrationMismatch):
            PC.geometry_check(fresh(), self.reflector("az_other_cfg", angle, 20, 0, other), self.root / "el_angle")
        with self.assertRaises(ValueError):
            PC.geometry_check(fresh())

    def test_positions_straight_from_the_phases_at_10_degrees(self):
        angle = G.positions(TX, RX)
        np.testing.assert_allclose(PC.direct_positions(G.steering_vector(angle, 10, 0)), angle[:, 0] - angle[0, 0], atol=1e-9)
        np.testing.assert_allclose(PC.direct_positions(G.steering_vector(angle, 0, 10)), angle[:, 1] - angle[0, 1], atol=1e-9)
        calib = PC.PhaseCalibration.load(self.calib.save(self.root / "direct.json"))
        report = PC.geometry_check(calib, self.reflector("az_d", angle, 20, 0), self.reflector("el_d", angle, 0, 20),
                                   az_direct=self.reflector("az10", angle, 10, 0), el_direct=self.reflector("el10", angle, 0, 10))
        direct = report["direct"]
        self.assertEqual((direct["deg"], direct["x"], direct["z"]), (10.0, [0, 0, 1, 1, 0, 0, 1, 1, -2, -2, -1, -1],
                                                                      [0, 1, 0, 1, -2, -1, -2, -1, -2, -1, -2, -1]))
        self.assertTrue(direct["x_agrees"] and direct["z_agrees"])

    def test_the_commands_calibrate_and_geometry_check(self):
        out = self.root / "cli" / "calib_cli_1.json"
        quiet = lambda argv: self.run_quiet(argv)
        self.assertEqual(quiet(["calibrate", "--recording", str(self.straight), "--out", str(out)])[0], 0)
        self.assertEqual(PC.PhaseCalibration.load(out).calib_id, "calib_cli_1")
        code, text, errors = quiet(["calibrate", "--recording", str(self.straight), "--out", str(out)])
        self.assertEqual(code, 2)                                    # a calibration file is never replaced
        self.assertIn("exists", errors)
        angle = G.positions(TX, RX)
        az, el = self.reflector("az_cli", angle, 20, 0), self.reflector("el_cli", angle, 0, 20)
        code, text, _ = quiet(["geometry-check", "--calib", str(out), "--az-recording", str(az), "--el-recording", str(el)])
        self.assertEqual(code, 0)
        self.assertIn("result: current; passed: True", text)
        self.assertTrue(PC.PhaseCalibration.load(out).geometry_check["passed"])
        code, _, _ = quiet(["geometry-check", "--calib", str(out), "--az-recording", str(az)])
        self.assertEqual(code, 1)                                    # one measurement: not passed
        self.assertEqual(quiet(["geometry-check", "--calib", str(out)])[0], 2)

    @staticmethod
    def run_quiet(argv) -> tuple:
        text, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(text), contextlib.redirect_stderr(errors):
            code = prepare.main(argv)
        return code, text.getvalue(), errors.getvalue()


class QcTest(unittest.TestCase):
    """The four checks of a piece (contract R9), on numbers."""

    @staticmethod
    def stretch(**changes) -> prepare.Stretch:
        values = dict(prof=np.zeros((1, 1, 1), np.complex64), lost=np.zeros(4, bool), frames_ok=True, saturated=0, adc_peak=900,
                      k=10, edge=False, block_bins=np.full(4, 10), hr_bpm=70.0, stored=4, meta={})
        return prepare.Stretch(**{**values, **changes})

    def test_each_check_passes_fails_or_stays_open(self):
        checks = prepare.qc_checks(self.stretch(), 10, 72, 66)
        self.assertEqual(checks, {"frames": True, "chest_bin": True, "adc": True, "hr": True})
        self.assertEqual(prepare.qc_verdict(checks), (True, []))
        open_ = prepare.qc_checks(self.stretch())                    # no laser distance, no pulse
        self.assertEqual((open_["chest_bin"], open_["hr"], prepare.qc_verdict(open_)), (None, None, (True, [])))
        self.assertEqual([prepare.qc_checks(self.stretch(k=k), 10)["chest_bin"] for k in (8, 9, 11, 12)], [False, True, True, False])
        self.assertEqual([prepare.qc_checks(self.stretch(), None, *pr)["hr"] for pr in ((75, None), (None, 64.9), (75, 76), ("", None))],
                         [True, False, False, None])
        self.assertIsNone(prepare.qc_checks(self.stretch(hr_bpm=float("nan")), 10, 72)["hr"])
        bad = prepare.qc_checks(self.stretch(frames_ok=False, saturated=2, k=13), 10, 80, 81)
        self.assertEqual(prepare.qc_verdict(bad), (False, ["frames", "chest_bin", "adc", "hr"]))
        edge = self.stretch(edge=True)
        self.assertEqual(prepare.qc_verdict(prepare.qc_checks(edge, 10), edge.edge), (False, ["chest_bin", "edge"]))
        self.assertEqual(prepare.QC_CHECKS, ("frames", "chest_bin", "adc", "hr"))


class RealConfigTest(unittest.TestCase):
    """A stretch of the real WaveBP configuration (256 samples, 49 152 bytes a frame), 8.8 s of the
    made chest 10 degrees to the side: what `segment_signals` and the Recorder's `step_qc` give."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.cfg, cls.frames, cls.errors = WAVEBP, 1760, board_errors()
        response = cls.errors * G.steering_vector(G.positions(TX, RX), 10, 0)
        parts = [scene(cls.cfg, first, 440, CHEST_M, response, chest) for first in range(0, cls.frames, 440)]
        cls.path = recording(Path(cls.tmp.name), "stretch", cls.cfg, parts)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_1_the_signals_of_a_piece(self):
        cfg, frames = self.cfg, self.frames
        sig = prepare.segment_signals(self.path, 0, frames, calibration_of(self.errors, cfg))
        n = W.samples_125hz(frames, cfg.frame_rate_hz)
        self.assertEqual((sig.x.shape, sig.x.dtype, n), ((12, 4, 1100), np.complex64, 1100))
        self.assertEqual((sig.k, sig.bins.tolist(), cfg.range_bin(CHEST_M)), (10, [9, 10, 11, 12], 10))
        self.assertAlmostEqual(sig.chest_m, 10 * cfg.range_resolution_m)
        self.assertEqual((sig.block_bins.tolist(), sig.frames, sig.fs), ([10] * 8, frames, 125.0))      # 8 whole seconds
        self.assertEqual((sig.lost_pct, sig.max_gap, sig.saturated, sig.qc_reasons), (0.0, 0, 0, []))
        self.assertTrue(0 < sig.adc_peak < 4000)
        self.assertAlmostEqual(sig.hr_bpm, HEART_BPM, delta=3.0)
        self.assertEqual((sig.best_dir, sig.dir_energy.shape, sig.geometry_table), ((10, 0), (91,), "angle"))
        self.assertEqual(G.GRID[int(np.argmax(sig.dir_energy))], (10, 0))
        np.testing.assert_array_equal(sig.pos, G.positions(TX, RX))
        self.assertEqual(sig.stretch.prof.shape, (frames, 12, cfg.bin_gate(*W.GATE_M)[1] + 3))     # only the bins needed
        # the chest bin is index 1 of the 4: it holds the most power, and the calibration has aligned the channels
        power = (np.abs(sig.x) ** 2).mean(axis=(0, 2))
        self.assertEqual(int(np.argmax(power)), W.CHEST_INDEX)
        chest_bin = sig.x[:, W.CHEST_INDEX].astype(complex)
        against_0 = (chest_bin * np.conj(chest_bin[0])).mean(axis=1)                    # phase of every channel against channel 0
        wave = G.steering_vector(sig.pos, 10, 0)
        self.assertLess(np.abs(np.angle(against_0 * np.conj(wave * np.conj(wave[0])))).max(), 0.02)
        # without a calibration: the same chest bin and rate, another (meaningless) picture of the directions
        raw = prepare.segment_signals(Recording.load(self.path), 0, frames, table="plan")
        self.assertEqual((raw.k, raw.hr_bpm, raw.geometry_table), (sig.k, sig.hr_bpm, "plan"))
        np.testing.assert_array_equal(raw.pos, np.column_stack([PLAN_X, PLAN_Z]))
        np.testing.assert_allclose(np.abs(raw.x), np.abs(sig.x), rtol=1e-4, atol=1e-3)
        with self.assertRaises(PC.CalibrationMismatch):
            prepare.segment_signals(self.path, 0, frames, calibration_of(self.errors, SMALL))
        # a piece inside the recording is resampled with the second around it; sample 0 stays its first frame
        inner = prepare.segment_signals(self.path, 240, 1520, calibration_of(self.errors, cfg))
        self.assertEqual(inner.x.shape, (12, 4, 800))
        np.testing.assert_allclose(inner.x[:, :, 40:-40], sig.x[:, :, 190:910], rtol=2e-3, atol=2e-3)

    def test_2_the_recorders_check_of_a_step(self):
        cfg, frames = self.cfg, self.frames
        sig = prepare.segment_signals(self.path, 0, frames)
        qc = prepare.step_qc(self.path, 0, frames, CHEST_M, pr_before=72, pr_after=70)
        self.assertEqual(set(qc), {"frames", "frames_expected", "lost_frames", "lost_pct", "max_gap", "chest_bin", "chest_m",
                                   "laser_bin", "saturated", "adc_peak", "hr_bpm", "checks", "qc_pass", "reasons"})
        self.assertEqual((qc["frames"], qc["frames_expected"], qc["lost_frames"]), (frames, frames, 0))
        self.assertEqual((qc["chest_bin"], qc["laser_bin"], qc["saturated"], qc["adc_peak"]), (sig.k, 10, 0, sig.adc_peak))
        self.assertEqual((qc["hr_bpm"], qc["chest_m"]), (sig.hr_bpm, sig.chest_m))
        self.assertEqual((qc["checks"], qc["qc_pass"], qc["reasons"]),
                         ({"frames": True, "chest_bin": True, "adc": True, "hr": True}, True, []))
        json.dumps(qc)
        # what cannot be decided stays open; what is wrong is named
        no_laser = prepare.step_qc(self.path, 0, frames, None)
        self.assertEqual((no_laser["laser_bin"], no_laser["checks"]["chest_bin"], no_laser["checks"]["hr"], no_laser["qc_pass"]),
                         (None, None, None, True))
        self.assertEqual(prepare.step_qc(self.path, 0, frames, 0.60, pr_before=90)["reasons"], ["chest_bin", "hr"])
        self.assertEqual(prepare.step_qc(self.path, 0, frames, CHEST_M, frames_planned=2000)["reasons"], ["frames"])
        self.assertEqual(prepare.step_qc(self.path, 0, frames, CHEST_M, frames_planned=frames)["reasons"], [])
        # while the session runs: the lost frames come from the Recorder's own lists, the file may end before the step
        gap = prepare.step_qc(self.path, 0, frames, CHEST_M, 72, meta={"gaps": [[700, 3]], "frames_skipped": 3})
        self.assertEqual((gap["frames"], gap["lost_frames"], gap["max_gap"], gap["reasons"], gap["hr_bpm"]),
                         (frames - 3, 3, 3, ["frames"], None))
        filled = prepare.step_qc(self.path, 0, frames, CHEST_M, 72, meta={"lossy_runs": [[700, 1, 512]], "lossy_frames": 1})
        self.assertEqual((filled["lost_frames"], filled["reasons"], filled["chest_bin"]), (1, [], sig.k))
        early = prepare.step_qc(self.path, 1000, frames + 200, CHEST_M)
        self.assertEqual((early["frames"], early["frames_expected"], early["lost_frames"], early["reasons"]),
                         (frames - 1000, frames - 800, 200, ["frames"]))
        with mock.patch.object(prepare.time, "sleep") as sleep:       # the pause that leaves the processor to the capture
            slow = prepare.step_qc(self.path, 0, frames, CHEST_M, pr_before=72, pr_after=70, throttle=0.02)
        self.assertEqual(slow, qc)
        self.assertEqual(sleep.call_args_list, [mock.call(0.02)] * 3)         # 86 MB in chunks of at most 32 MB
        # a word at the limit of the ADC
        with (self.path / ADC_FILE).open("r+b") as f:
            f.seek(1234 * 2)
            f.write(np.array([32767, -32768], "<i2").tobytes())
        clipped = prepare.step_qc(self.path, 0, frames, CHEST_M)
        self.assertEqual((clipped["saturated"], clipped["adc_peak"], clipped["reasons"]), (2, 32768, ["adc"]))


# ---------------------------------------------------------------------- one made session, end to end
FPS = 200
PIECES = {"Radar S1": (6000, 13200), "Radar S2": (15200, 17600), "Radar S3": (23200, 25200)}     # 36 s, 12 s, 10 s
WRITTEN = [(5800, 13400), (15000, 17600), (23200, 25200)]      # S1 with a second on both sides, S2 with one before, S3 bare
STEPS = [(1, "Rest", "rest", 0.0, 2.0), (2, "Cuff C1", "cuff", 2.0, 23.0), (3, "Cuff C2", "cuff", 23.0, 30.0),
         (4, "Radar S1", "radar", 30.0, 66.0), (5, "Cuff B1", "cuff", 66.0, 76.0), (6, "Radar S2", "radar", 76.0, 88.0),
         (7, "Cuff B2", "cuff", 88.0, 104.0), (8, "Step test", "intervention", 104.0, 115.0),
         (9, "Radar S3", "radar", 116.0, 126.0), (10, "Cuff R1", "cuff", 126.0, 142.0)]
# reading id, step, the two presses of Space (s), SBP, DBP, pulse. make_labels times a reading 20 s before the second
# press when the two are less than 40 s apart: 3.0, 4.5, 50.0, 83.0, 122.0 s
READINGS = [(1, 2, 22.0, 23.0, 100, 66, 72), (2, 3, 23.5, 24.5, 102, 68, 72), (3, 5, 67.0, 70.0, 104, 66, 71),
            (4, 7, 89.0, 103.0, 108, 64, 73), (5, 10, 127.0, 142.0, 118, 62, 74)]
MOTION_S = (77.0, 77.5)                                        # a motion flag of the Recorder inside Radar S2


def make_session(root: Path, errors: np.ndarray) -> Path:
    """A session folder written by the Recorder's own SessionStore: rest, the calibration readings
    C1 and C2, Radar S1, a reading, Radar S2 (with a motion flag), a reading, the step test, Radar
    S3, a reading. The made chest is 10 degrees to the side. Frames between the pieces never
    arrived (holes of zeros, listed as gaps), which costs nothing to make."""
    cfg, bpf = SMALL, SMALL.bytes_per_frame
    store = SessionStore(root, "20261008_T01_lan1", cfg, {"subject": "T01", "distance_cm": 100 * CHEST_M, "plan": "calib"},
                         [Step(n, name, kind, stop - start) for n, name, kind, start, stop in STEPS])
    response = errors * G.steering_vector(G.positions(cfg.tx_order, cfg.rx_channels), 10, 0)
    for first, stop in WRITTEN:
        for a in range(first, stop, 400):
            data = synthetic.encode_2lane(scene(cfg, a, min(400, stop - a), CHEST_M, response, chest), cfg.sample_swap == 1)
            for i in range(min(400, stop - a)):
                store.write_frame(types.SimpleNamespace(index=a + i, data=data[i * bpf:(i + 1) * bpf], missing=0),
                                  1.7e9 + (a + i) / FPS)
    events = [(MOTION_S[0], "warning", "motion: the chest moved", 6), (MOTION_S[1], "warning", "motion: cleared", 6)]
    for n, name, kind, start, stop in STEPS:
        store.step_done({"step": n, "name": name, "type": kind, "t_start_s": start, "t_end_s": stop,
                         "frame_start": int(start * FPS), "frame_end": int(stop * FPS), "status": "done"})
        events.append((start, "step_start", name, n))
    for rid, step, start, stop, sbp, dbp, pr in READINGS:
        store.reading({"reading_id": rid, "step": step, "name": STEPS[step - 1][1], "t_start_s": start, "t_end_s": stop,
                       "frame_start": int(start * FPS), "frame_end": int(stop * FPS), "sbp": sbp, "dbp": dbp, "pr": pr,
                       "condition": "rest" if rid < 5 else "recovery", "note": ""})
        events += [(start, "cuff_start", "", step), (stop, "cuff_end", "", step)]
    for when, kind, value, step in sorted(events, key=lambda e: e[0]):
        store.event(kind, int(when * FPS), value, step)
    store.close()
    return store.path


class SessionTest(unittest.TestCase):
    """From the folder the Recorder writes to the files of `bp prepare`."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root, cls.errors = Path(cls.tmp.name), board_errors()
        cls.folder = make_session(root, cls.errors)
        cls.before = {p.name: p.stat().st_size for p in cls.folder.iterdir()}
        cls.calib_file = calibration_of(cls.errors, SMALL).save(root / "calibration" / "calib_test_1.json")
        cls.lines = []
        cls.summary = prepare.prepare_session(cls.folder, cls.calib_file, log=cls.lines.append)
        cls.out = cls.folder / prepare.DERIVED
        cls.segments = [prepare.load_segment(path) for path in prepare.list_segments(cls.folder)]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_1_one_file_per_piece_and_nothing_else_touched(self):
        self.assertEqual(sorted(p.name for p in self.out.iterdir()), ["S01.npz", "S02.npz", "S03.npz", "session.json"])
        self.assertEqual([p.name for p in prepare.list_segments(self.folder)], ["S01.npz", "S02.npz", "S03.npz"])
        self.assertEqual(prepare.list_segments(self.out), prepare.list_segments(self.folder))
        now = {p.name: p.stat().st_size for p in self.folder.iterdir() if p.name != "derived"}
        self.assertEqual(now, self.before)                           # the Recorder's files, its session.json too, as they were
        self.assertEqual(json.loads((self.folder / "session.json").read_text(encoding="utf-8"))["subject"], "T01")
        self.assertEqual(self.summary["out_dir"], str(self.out))
        self.assertEqual([(s["seg_id"], s["name"], s["part"], s["tier"]) for s in self.segments],
                         [("S01", "Radar S1", "baseline", "A"), ("S02", "Radar S2", "baseline", "A"),
                          ("S03", "Radar S3", "recovery", "B")])
        self.assertEqual(len(self.lines), 5)                         # the head, one line per piece, the summary

    def test_2_the_keys_and_values_of_a_segment_file(self):
        seg, cfg = self.segments[0], SMALL
        plan_b7 = {"X", "k", "bins", "chest_m", "block_bins", "best_dir", "dir_energy", "train_starts", "test_starts", "label",
                   "tier", "readings_used", "dynamic", "uses_first_reading", "t_start", "t_end", "t_centre", "qc_pass",
                   "qc_reasons", "lost_pct", "max_gap", "session_id", "subject_id", "seg_id", "config_sha256", "calib_id",
                   "code_version"}
        more = {"name", "part", "hr_bpm", "pos", "geometry_table", "calib_checked", "sbp_head", "dbp_head", "pr_head", "sbp_tail",
                "dbp_tail", "pr_tail", "frame_start", "frame_end", "when", "qc_frames", "qc_chest_bin", "qc_adc", "qc_hr",
                "laser_m", "adc_saturated", "adc_peak", "why", "frames", "fs", "fps", "sigma_sbp", "sigma_dbp", "aha_group",
                "lost_frames"}
        self.assertEqual(set(seg), plan_b7 | more)
        with np.load(self.out / "S01.npz", allow_pickle=False) as data:          # loads without pickle
            self.assertEqual((data["X"].dtype, data["tier"].dtype.kind, data["qc_reasons"].dtype.kind), (np.complex64, "U", "U"))
        self.assertEqual((seg["X"].shape, seg["X"].dtype), ((12, 4, 4500), np.complex64))        # 36 s at 125 Hz
        self.assertEqual((seg["k"], cfg.range_bin(CHEST_M), seg["bins"].tolist()), (10, 10, [9, 10, 11, 12]))
        whole = ("bins", "block_bins", "best_dir", "train_starts", "test_starts")
        self.assertEqual({seg[key].dtype for key in whole}, {np.dtype(np.int64)})
        self.assertAlmostEqual(seg["chest_m"], 10 * cfg.range_resolution_m)
        self.assertEqual(seg["block_bins"].tolist(), [10] * 36)
        self.assertEqual((seg["best_dir"].tolist(), seg["dir_energy"].shape), ([10, 0], (91,)))
        self.assertEqual(G.GRID[int(np.argmax(seg["dir_energy"]))], (10, 0))
        np.testing.assert_array_equal(seg["pos"], G.positions(TX, RX))
        self.assertEqual(seg["train_starts"].tolist(), W.train_starts(4500))
        self.assertEqual(seg["test_starts"].tolist(), [202, 1226, 2250, 3274])
        want = np.round(W.segment_label(4.5, (102, 68), 50.0, (104, 66), 48.0), 1)       # C2 before, B1 after, read at 48 s
        np.testing.assert_allclose(seg["label"], want, atol=1e-9)
        self.assertEqual((seg["readings_used"], seg["dynamic"], seg["uses_first_reading"], seg["aha_group"]), ("2;3", 0, 0, 1))
        self.assertEqual((seg["sbp_head"], seg["dbp_head"], seg["pr_head"], seg["sbp_tail"], seg["dbp_tail"], seg["pr_tail"]),
                         (102, 68, 72, 104, 66, 71))
        self.assertEqual((seg["sigma_sbp"], seg["sigma_dbp"]), (1.0, 1.0))
        self.assertEqual((seg["t_start"], seg["t_end"], seg["t_centre"], seg["frame_start"], seg["frame_end"], seg["frames"]),
                         (30.0, 66.0, 48.0, 6000, 13200, 7200))
        self.assertAlmostEqual(seg["when"] - prepare.session_start(json.loads((self.folder / "meta.json").read_text())), 48.0)
        self.assertEqual((seg["qc_pass"], seg["qc_reasons"], seg["lost_pct"], seg["max_gap"], seg["lost_frames"]), (1, [], 0.0, 0, 0))
        self.assertEqual([seg[f"qc_{name}"] for name in prepare.QC_CHECKS], [1, 1, 1, 1])
        self.assertAlmostEqual(seg["hr_bpm"], HEART_BPM, delta=3.0)
        self.assertAlmostEqual(seg["laser_m"], CHEST_M)
        self.assertEqual((seg["adc_saturated"], seg["fs"], seg["fps"]), (0, 125.0, 200.0))
        self.assertEqual((seg["session_id"], seg["subject_id"], seg["config_sha256"]),
                         ("20261008_T01_lan1", "T01", prepare.config_sha256(cfg)))
        self.assertEqual((seg["calib_id"], seg["calib_checked"], seg["geometry_table"], seg["code_version"]),
                         ("calib_test_1", 1, "angle", prepare.code_version()))
        self.assertTrue(all(isinstance(seg[key], kind) for key, kind in
                            (("tier", str), ("k", int), ("chest_m", float), ("qc_reasons", list), ("X", np.ndarray))))

    def test_3_windows_tiers_and_labels_of_the_other_pieces(self):
        s2, s3 = self.segments[1], self.segments[2]
        self.assertEqual((s2["X"].shape, s2["tier"], s2["readings_used"], s2["block_bins"].tolist()),
                         ((12, 4, 1500), "A", "3;4", [10] * 12))
        # the Recorder's motion flag lies 1.0-1.5 s into the piece: the windows from 0 and 128 touch it
        self.assertEqual((s2["train_starts"].tolist(), s2["test_starts"].tolist()), ([256, 384], [238]))
        self.assertEqual((s3["X"].shape, s3["tier"], s3["part"], s3["dynamic"], s3["readings_used"]),
                         ((12, 4, 1250), "B", "recovery", 1, "5"))
        self.assertEqual((s3["train_starts"].tolist(), s3["test_starts"].tolist()), ([0, 128], [113]))
        np.testing.assert_array_equal(s3["label"], [118, 62])        # one reading only, after the piece
        self.assertTrue(np.isnan(s3["sbp_head"]) and np.isnan(s3["pr_head"]) and s3["pr_tail"] == 74)
        self.assertEqual([(s["qc_pass"], s["k"], s["best_dir"].tolist()) for s in (s2, s3)], [(1, 10, [10, 0])] * 2)
        for seg in (s2, s3):
            self.assertAlmostEqual(seg["hr_bpm"], HEART_BPM, delta=3.0)

    def test_4_the_summary_of_the_session(self):
        stored = json.loads((self.out / "session.json").read_text(encoding="utf-8"))
        self.assertEqual(json.loads(json.dumps({k: v for k, v in self.summary.items() if k != "out_dir"})), stored)
        self.assertEqual((stored["method"], stored["session_id"], stored["subject_id"]), ("wavebp_sbpdbp", "20261008_T01_lan1", "T01"))
        self.assertEqual((stored["config_sha256"], stored["calib_id"], stored["code_version"], stored["geometry_table"]),
                         (prepare.config_sha256(SMALL), "calib_test_1", prepare.code_version(), "angle"))
        c = stored["C"]                                              # the mean of C1 and C2
        self.assertEqual((c["sbp"], c["dbp"], c["pr"], c["reading_ids"], c["aha_group"], c["aha_name"]),
                         (101.0, 67.0, 72.0, ["1", "2"], 1, "normal"))
        self.assertEqual((c["t_first_s"], c["t_last_s"]), (3.0, 4.5))
        self.assertEqual((stored["s_cal"]["seg_id"], stored["s_cal"]["rule"], stored["s_cal"]["has_prediction"]), ("S01", "after", True))
        rows = stored["segments"]
        keys = ("seg_id", "file", "name", "tier", "qc_pass", "qc_reasons", "n_train", "n_test", "k")
        self.assertEqual([tuple(r[key] for key in keys) for r in rows],
                         [("S01", "S01.npz", "Radar S1", "A", 1, [], 28, 4, 10),
                          ("S02", "S02.npz", "Radar S2", "A", 1, [], 2, 1, 10),
                          ("S03", "S03.npz", "Radar S3", "B", 1, [], 2, 1, 10)])
        self.assertEqual([r["label"] for r in rows], [self.segments[i]["label"].tolist() for i in range(3)])
        self.assertTrue(all({"part", "chest_m", "hr_bpm", "lost_pct", "checks", "t_start", "t_end"} <= set(r) for r in rows))
        qc = stored["qc"]
        self.assertEqual((qc["segments"], qc["qc_pass"], qc["tiers"], qc["failed"]),
                         (3, 3, {"A": 2, "B": 1, "X": 0}, {"frames": 0, "chest_bin": 0, "adc": 0, "hr": 0, "edge": 0}))
        self.assertEqual(qc["h8"], {key: {"ok": 3, "of": 3} for key in ("qc_pass", "chest_bin", "hr", "direction")})
        self.assertAlmostEqual(stored["laser_m"], CHEST_M)
        self.assertEqual((stored["laser_bin"], stored["exercise"]), (10, [[104.0, 115.0]]))
        self.assertEqual(stored["parameters"]["gate_m"], [0.30, 0.70])

    def test_5_a_second_run_gives_the_same_bytes(self):
        again = Path(self.tmp.name) / "again"
        prepare.prepare_session(self.folder, self.calib_file, out_dir=again, log=lambda line: None)
        for first, path in zip(self.segments, prepare.list_segments(again)):
            second = prepare.load_segment(path)
            self.assertEqual(first["X"].tobytes(), second["X"].tobytes(), path.name)
            for key in first:
                np.testing.assert_array_equal(first[key], second[key], err_msg=f"{path.name} {key}")

    def test_6_the_recorders_check_gives_the_numbers_of_prepare(self):
        seg, (start, stop) = self.segments[0], PIECES["Radar S1"]
        for session in (self.folder, load_session(self.folder)):     # the folder, or the session as the Recorder opens it
            qc = prepare.step_qc(session, start, stop, CHEST_M, pr_before=72, pr_after=71)
            self.assertEqual((qc["chest_bin"], qc["frames"], qc["frames_expected"], qc["lost_frames"]), (seg["k"], 7200, 7200, 0))
            self.assertEqual((qc["hr_bpm"], qc["chest_m"], qc["saturated"], qc["adc_peak"]),
                             (seg["hr_bpm"], seg["chest_m"], seg["adc_saturated"], seg["adc_peak"]))
            self.assertEqual((qc["qc_pass"], qc["reasons"], all(qc["checks"].values())), (True, [], True))

    def test_7_what_does_not_fit_is_refused_before_anything_is_written(self):
        root = Path(self.tmp.name)
        other = calibration_of(self.errors, WAVEBP, "calib_other").save(root / "calibration" / "calib_other.json")
        with self.assertRaises(PC.CalibrationMismatch):
            prepare.prepare_session(self.folder, other, out_dir=root / "refused", log=lambda line: None)
        self.assertFalse((root / "refused").exists())
        with self.assertRaises(prepare.PrepareError) as caught:
            prepare.prepare_session(self.folder, None, out_dir=root / "refused", labels_dir=root / "no_labels_here")
        self.assertIn(str(root / "no_labels_here"), str(caught.exception))
        self.assertFalse((root / "refused").exists())
        argv = ["prepare", "--session", str(self.folder), "--out", str(root / "refused")]
        with contextlib.redirect_stderr(io.StringIO()) as errors:
            self.assertEqual(prepare.main(argv + ["--calib", str(other)]), 2)
            with self.assertRaises(SystemExit):                      # neither --calib nor --no-calib
                prepare.main(argv)
            with self.assertRaises(SystemExit):                      # both
                prepare.main(argv + ["--calib", str(other), "--no-calib"])
        self.assertIn("calib_other", errors.getvalue())
        self.assertFalse((root / "refused").exists())

    def test_9_three_lost_frames_fail_the_piece(self):
        """Last: it changes the session (the Recorder's lists and the frames themselves)."""
        root, (start, _) = Path(self.tmp.name), PIECES["Radar S1"]
        meta_file = self.folder / "meta.json"
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        meta["gaps"] = sorted(meta["gaps"] + [[start + 2000, 3]])
        meta["frames_skipped"] += 3
        meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        with (self.folder / ADC_FILE).open("r+b") as f:              # frames that never arrived are zeros in the file
            f.seek((start + 2000) * SMALL.bytes_per_frame)
            f.write(bytes(3 * SMALL.bytes_per_frame))
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            code = prepare.main(["prepare", "--session", str(self.folder), "--no-calib", "--out", str(root / "gap")])
        self.assertEqual(code, 0)
        s1, s2, s3 = (prepare.load_segment(path) for path in prepare.list_segments(root / "gap"))
        self.assertEqual((s1["qc_pass"], s1["qc_reasons"], s1["qc_frames"], s1["max_gap"], s1["lost_frames"]), (0, ["frames"], 0, 3, 3))
        self.assertAlmostEqual(s1["lost_pct"], 100 * 3 / 7200)
        self.assertEqual((s1["tier"], s1["why"]), ("X", "3 frames lost"))        # make_labels: a tier-A piece may lose no frame
        self.assertTrue(np.isnan(s1["hr_bpm"]) and s1["qc_hr"] == -1)
        # the lost frames are 10.0 s into the piece = sample 1250: no window covers them
        self.assertEqual(s1["test_starts"].tolist(), [202, 2250, 3274])
        self.assertEqual(s1["train_starts"].tolist(), [0, 128] + list(range(1280, 3457, 128)))
        self.assertEqual((s2["qc_pass"], s3["qc_pass"], s2["train_starts"].tolist()), (1, 1, [256, 384]))
        self.assertEqual((s1["calib_id"], s1["calib_checked"], s1["geometry_table"]), ("none", 0, "angle"))
        self.assertEqual(s1["k"], 10)                                # the chest is found without a calibration too
        stored = json.loads((root / "gap" / "session.json").read_text(encoding="utf-8"))
        self.assertEqual((stored["calib_id"], stored["calib_file"], stored["qc"]["qc_pass"], stored["qc"]["failed"]["frames"]),
                         ("none", None, 2, 1))
        self.assertEqual((stored["s_cal"]["seg_id"], stored["s_cal"]["has_prediction"]), (None, False))      # S1 has no prediction now
        self.assertEqual(stored["qc"]["tiers"], {"A": 1, "B": 1, "X": 1})
        printed = text.getvalue()
        self.assertEqual(sum(line.startswith(("S01", "S02", "S03")) for line in printed.splitlines()), 3)
        self.assertIn("FAIL frames", printed)
        self.assertIn("H8 numbers: qc_pass 2 of 3", printed)
        self.assertIn("3 segment files and session.json", printed)
        self.assertNotIn("mmHg", printed)                            # no blood pressure is printed
        gap = prepare.step_qc(self.folder, *PIECES["Radar S1"], CHEST_M, pr_before=72)
        self.assertEqual((gap["chest_bin"], gap["frames"], gap["lost_frames"], gap["reasons"]), (s1["k"], 7197, 3, ["frames"]))


class SCalTest(unittest.TestCase):
    """Which piece the correction is taken from (contract 1.9)."""

    def test_the_first_labelled_piece_after_c_with_a_prediction_else_the_last_before_c(self):
        seg = lambda seg_id, start, tier="B", qc=1, n_test=7: {"seg_id": seg_id, "tier": tier, "t_start": start, "t_end": start + 60.0,
                                                               "qc_pass": qc, "n_test": n_test}
        c = {"t_first_s": 340.0, "t_last_s": 400.0}
        rest = [seg("S01", 0.0, "X"), seg("S02", 60.0), seg("S03", 240.0)]
        exercise = [(650.0, 830.0)]
        pick = lambda segments, c=c: (lambda found: (found["seg_id"], found["rule"], found["has_prediction"]))(
            prepare.pick_s_cal(segments, c, exercise))
        self.assertEqual(pick(rest + [seg("S04", 410.0), seg("S05", 520.0)]), ("S04", "after", True))
        self.assertEqual(pick(rest + [seg("S04", 410.0, n_test=3), seg("S05", 520.0, "A")]), ("S05", "after", True))
        self.assertEqual(pick(rest + [seg("S04", 410.0, qc=0), seg("S05", 520.0, "X")]), ("S03", "before", True))
        self.assertEqual(pick(rest + [seg("S04", 380.0)]), ("S03", "before", True))          # starts before the last reading of C
        self.assertEqual(pick(rest + [seg("S04", 600.0), seg("S05", 900.0)]), ("S03", "before", True))     # into / after the exercise
        self.assertEqual(pick([seg("S01", 0.0, "X", qc=0)]), ("S01", "before", False))
        self.assertEqual(pick([seg("S01", 300.0)]), (None, None, False))                     # overlaps the reading: not before it
        self.assertEqual(pick(rest + [seg("S04", 410.0)], None), (None, None, False))
        self.assertIn("no calibration reading", prepare.pick_s_cal(rest, None, exercise)["why"])


if __name__ == "__main__":
    unittest.main()
