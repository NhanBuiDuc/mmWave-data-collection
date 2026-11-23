"""Tests with synthetic targets of known range, velocity, angle and vital rates.

Run from the project root:  python -m unittest discover -s tests -t .
"""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np

from radarpipe.bp import signal as sig
from radarpipe.config import LVDS_ADC_STREAM, RadarConfig
from radarpipe.dsp import angle, detection, spectral, vitals
from radarpipe.io.recording import Recording, decode_complex_2lane
from radarpipe.pipeline.stage import run_pipeline
from radarpipe.pipeline.stages import PIPELINES, initial_context
from tests import synthetic


class ConfigTest(unittest.TestCase):
    def test_pointcloud_config_derived_values(self):
        cfg = RadarConfig.from_commands(synthetic.commands("pointcloud"))
        self.assertEqual(cfg.tx_order, (1, 3, 2))          # chirpCfg tx masks 1, 4, 2
        self.assertEqual(cfg.chirps_per_frame, 96)
        self.assertEqual(cfg.bytes_per_frame, 393216)       # matched the bench capture exactly
        self.assertAlmostEqual(cfg.range_resolution_m, 0.0441, places=4)
        self.assertLess(cfg.active_duty_cycle, 0.5)

    def test_capture_commands(self):
        cfg = RadarConfig.from_commands(synthetic.commands("vitals"))
        commands = cfg.capture_commands(1200)
        self.assertIn(LVDS_ADC_STREAM, commands)
        self.assertEqual(RadarConfig.from_commands(commands).num_frames, 1200)
        self.assertEqual(commands[-1], "sensorStart")
        self.assertEqual(cfg.bytes_per_frame, 65536)


class DecodeTest(unittest.TestCase):
    def test_roundtrip_both_iq_orders(self):
        s = (np.arange(16) + 1j * (100 + np.arange(16))).astype(np.complex64)
        for swap in (False, True):
            raw = np.frombuffer(synthetic.encode_2lane(s, swap), dtype="<i2")
            np.testing.assert_array_equal(decode_complex_2lane(raw, swap), s)


class SpectralTest(unittest.TestCase):
    def test_range_and_velocity_bins(self):
        cfg = synthetic.config("pointcloud", 1)
        adc = synthetic.adc_cube(cfg, 1, range_m=2.0, velocity_mps=1.5)
        rng = spectral.range_fft(adc, cfg.num_range_bins)
        peak_range = np.argmax(np.abs(rng).mean(axis=(0, 1, 2))) * cfg.range_resolution_m
        self.assertAlmostEqual(peak_range, 2.0, delta=cfg.range_resolution_m)
        rd = spectral.doppler_fft(spectral.split_tx(rng, cfg.chirps_per_loop))
        power = spectral.noncoherent_power(rd)[0]
        d, _ = np.unravel_index(np.argmax(power), power.shape)
        v = spectral.velocity_axis(cfg.num_loops, cfg.max_velocity_mps)[d]
        self.assertAlmostEqual(v, 1.5, delta=cfg.velocity_resolution_mps)


class DetectionTest(unittest.TestCase):
    def test_cfar_finds_target_and_few_false_alarms(self):
        rng = np.random.default_rng(1)
        power = rng.exponential(1.0, size=(64, 128))
        power[20, 50] = 400.0
        mask, threshold = detection.ca_cfar_2d(power)
        peaks = detection.group_peaks(power, mask)
        self.assertTrue(peaks[20, 50])
        self.assertLessEqual(peaks.sum(), 3)


class RangeHelpersTest(unittest.TestCase):
    def test_range_axis_bins_and_gates(self):
        cfg = synthetic.config(synthetic.BASE, 1)
        res = cfg.range_resolution_m
        self.assertEqual(len(cfg.range_axis_m), cfg.num_range_bins)
        self.assertAlmostEqual(cfg.range_axis_m[10], 10 * res)
        self.assertEqual(cfg.range_bin(10.4 * res), 10)
        self.assertEqual(cfg.range_bin(-1.0), 0)
        self.assertEqual(cfg.range_bin(1e3), cfg.num_range_bins - 1)
        self.assertEqual(cfg.bin_gate(2.5 * res, 7.5 * res), (3, 7))
        self.assertEqual(cfg.bin_gate(0.0, 1e3, first=1), (1, cfg.num_range_bins - 1))
        lo, hi = cfg.bin_gate(1e3, 2e3)                                  # beyond the last bin: one bin, not empty
        self.assertEqual(lo, hi)

    def test_cfar_1d_and_peak_interpolation(self):
        rng = np.random.default_rng(0)
        power = rng.exponential(1.0, 200)
        power[60], power[66] = 30.0, 400.0                                # a weak target next to a strong one
        ca = detection.ca_cfar_1d(power, guard=2, train=6, pfa=1e-3)
        so = detection.ca_cfar_1d(power, guard=2, train=6, pfa=1e-3, smallest_of=True)
        self.assertTrue(ca[66] and so[66])
        self.assertFalse(ca[60])                                          # masked by its neighbour
        self.assertTrue(so[60])
        self.assertLess(ca.sum(), 6)                                      # ~0.2 false alarms expected in 200 cells
        y = -(np.arange(9) - 4.3) ** 2
        self.assertAlmostEqual(spectral.interpolate_peak(y, 4), 4.3, places=6)
        self.assertEqual(spectral.interpolate_peak(y, 0), 0.0)


class AngleTest(unittest.TestCase):
    def test_aop_direction(self):
        cfg = synthetic.config("pointcloud", 1)
        positions, signs = angle.virtual_array(cfg.tx_order, cfg.rx_channels)
        for az, el in ((20.0, 0.0), (-30.0, 15.0)):
            snapshot = synthetic.element_phases(cfg, az, el).ravel()
            est_az, est_el = angle.direction(angle.to_grid(snapshot, positions, signs), n_fft=64)
            self.assertAlmostEqual(est_az, az, delta=3.0)
            self.assertAlmostEqual(est_el, el, delta=3.0)

    def test_full_array_direction_beats_the_pairs(self):
        cfg = synthetic.config(synthetic.BASE, 1)
        rng = np.random.default_rng(0)
        err = {"pairs": [], "array": []}
        for _ in range(200):
            az, el = rng.uniform(-55, 55), rng.uniform(-35, 35)
            e = synthetic.element_phases(cfg, az, el).ravel()
            e = e + 0.18 * (rng.standard_normal(12) + 1j * rng.standard_normal(12)) / np.sqrt(2)      # 15 dB
            err["pairs"].append(np.subtract(angle.pair_direction(e, cfg.tx_order, cfg.rx_channels), (az, el)))
            err["array"].append(np.subtract(angle.array_direction(e, cfg.tx_order, cfg.rx_channels)[:2], (az, el)))
        rms = {k: np.sqrt(np.mean(np.square(v), axis=0)) for k, v in err.items()}
        self.assertTrue(np.all(rms["array"] < 0.7 * rms["pairs"]), rms)
        self.assertTrue(np.all(rms["array"] < 1.5), rms)

    def test_calibration_removes_antenna_phase_errors_and_range_bias(self):
        """A board with per-antenna phase errors reads a boresight target off-axis; calibrating on
        that target makes it (0, 0), and another direction then comes out right."""
        from radarpipe import calibration
        cfg = synthetic.config(synthetic.BASE, 1)
        rng = np.random.default_rng(1)
        errors = np.exp(1j * np.radians(rng.uniform(-40, 40, 12)))
        frames, res = 400, cfg.range_resolution_m
        t = np.arange(frames) / cfg.frame_rate_hz
        b = 12                                                           # target bin: 0.53 m, + 3 cm bias
        def channels(az, el):
            ch = np.zeros((frames, 12, cfg.num_range_bins), np.complex64)
            motion = np.exp(4j * np.pi * 1e-3 * np.sin(2 * np.pi * 0.3 * t) / cfg.wavelength_m)
            e = synthetic.element_phases(cfg, az, el).ravel() * errors
            for k, gain in ((b - 1, 0.35), (b, 1.0), (b + 1, 0.6)):       # peak between bin b and b + 1
                ch[:, :, k] = 1000 * gain * motion[:, None] * e
            return ch + (rng.standard_normal(ch.shape) + 1j * rng.standard_normal(ch.shape)).astype(np.complex64)
        try:
            cal, report = calibration.estimate(channels(0.0, 0.0), cfg, distance_m=b * res - 0.03, search_m=(0.2, 1.5))
            self.assertGreater(abs(report["azimuth_before_deg"]) + abs(report["elevation_before_deg"]), 1.5)
            self.assertAlmostEqual(cal.range_bias_m, 0.03 + (report["measured_range_m"] - b * res), delta=1e-3)
            self.assertGreater(report["measured_range_m"], b * res)       # interpolated towards the stronger neighbour
            calibration.use(cal)
            for az, el in ((0.0, 0.0), (25.0, -10.0)):
                ch = channels(az, el)
                w = sig.principal_vector((ch - ch.mean(axis=0))[:, :, b])
                got = angle.array_direction(w, cfg.tx_order, cfg.rx_channels)
                self.assertAlmostEqual(got[0], az, delta=1.5)
                self.assertAlmostEqual(got[1], el, delta=1.5)
        finally:
            calibration.use(None)

    def test_xyz_roundtrip_and_side(self):
        for r, az, el in ((1.0, 25.0, -10.0), (2.5, -40.0, 20.0)):
            xyz = angle.to_xyz(np.array([r]), np.array([az]), np.array([el]))[0]
            np.testing.assert_allclose(angle.from_xyz(xyz), (r, az, el), atol=1e-9)
        self.assertEqual(angle.side(0.05, 1.0), "centre")
        self.assertEqual({angle.side(0.5, 1.0), angle.side(-0.5, 1.0)}, {"left", "right"})


class VitalsTest(unittest.TestCase):
    def test_rates_from_displacement(self):
        fs, t = 20.0, np.arange(0, 60, 1 / 20.0)
        disp = 4.0 * np.sin(2 * np.pi * 0.25 * t) + 0.3 * np.sin(2 * np.pi * 1.2 * t)
        breath = vitals.estimate_rate(vitals.bandpass(disp, fs, vitals.BREATH_BAND), fs, vitals.BREATH_BAND)
        heart = vitals.estimate_rate(vitals.bandpass(disp, fs, vitals.HEART_BAND), fs, vitals.HEART_BAND,
                                     avoid_hz=(2 * breath.freq_hz, 3 * breath.freq_hz))
        self.assertAlmostEqual(breath.bpm, 15.0, delta=1.0)
        self.assertAlmostEqual(heart.bpm, 72.0, delta=1.5)

    def test_impulse_removal(self):
        x = np.zeros(10)
        x[5] = 5.0
        self.assertEqual(vitals.remove_impulses(x, 1.5)[5], 0.0)


class PipelineTest(unittest.TestCase):
    """End to end on synthetic recordings written in the real on-disk format."""

    def _recording(self, root: Path, name: str, frames: int, **target) -> Recording:
        cfg = synthetic.config(name, frames)
        adc = synthetic.adc_cube(cfg, frames, **target)
        data = synthetic.encode_2lane(adc, iq_swap=cfg.sample_swap == 1)
        return Recording.create(root, cfg, list(cfg.commands), data, {"synthetic": True}, name="rec")

    def test_vitals_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = self._recording(Path(tmp), "vitals", 600, range_m=0.5,
                                  displacement_mm=lambda t: 4.0 * np.sin(2 * np.pi * 0.25 * t)
                                  + 0.3 * np.sin(2 * np.pi * 1.2 * t))
            out = Path(tmp) / "out"
            ctx = run_pipeline(PIPELINES["vitals"], initial_context(rec), out, log=lambda _: None)
            self.assertAlmostEqual(ctx["chest_range_m"], 0.5, delta=0.05)      # inside the default 0.30-0.70 m
            self.assertAlmostEqual(ctx["breath"].bpm, 15.0, delta=1.0)
            self.assertAlmostEqual(ctx["heart"].bpm, 72.0, delta=1.5)
            self.assertEqual(len(list(out.glob("*.png"))), len(PIPELINES["vitals"]))
            self.assertTrue((out / "summary.json").exists())

    def test_pointcloud_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = self._recording(Path(tmp), "pointcloud", 3, range_m=2.0,
                                  velocity_mps=1.0, az_deg=20.0)
            out = Path(tmp) / "out"
            ctx = run_pipeline(PIPELINES["pointcloud"], initial_context(rec), out, log=lambda _: None)
            pts = ctx["points"]
            self.assertGreater(len(pts), 0)
            best = pts[np.argmax(pts["snr_db"])]
            self.assertAlmostEqual(float(np.hypot(best["x"], best["y"])), 2.0, delta=0.1)
            self.assertAlmostEqual(float(best["velocity"]), 1.0, delta=0.3)
            lateral = -1 if angle.AZIMUTH_POSITIVE_IS_LEFT else 1
            self.assertAlmostEqual(float(np.degrees(np.arctan2(lateral * best["x"], best["y"]))), 20.0, delta=4.0)
            self.assertEqual(len(list(out.glob("*.png"))), len(PIPELINES["pointcloud"]))

    def test_static_clutter_is_removed_with_tdm_mimo(self):
        """Regression: a strong static target off boresight must vanish after clutter removal.

        Averaging over mixed TX1/TX3/TX2 chirps does not cancel it (each TX sees another phase);
        the mean has to be removed per TX.
        """
        with tempfile.TemporaryDirectory() as tmp:
            cfg = synthetic.config("pointcloud", 2)
            adc = (synthetic.adc_cube(cfg, 2, range_m=3.0, az_deg=30.0, amplitude=8000.0, seed=1)
                   + synthetic.adc_cube(cfg, 2, range_m=2.0, velocity_mps=1.0, seed=2))
            data = synthetic.encode_2lane(adc, iq_swap=cfg.sample_swap == 1)
            rec = Recording.create(Path(tmp), cfg, list(cfg.commands), data, {}, name="rec")
            ctx = run_pipeline(PIPELINES["pointcloud"], initial_context(rec), None, log=lambda _: None)
            ranges = ctx["range_m"][ctx["detections"]["range_bin"]]
            self.assertFalse(np.any(np.abs(ranges - 3.0) < 0.1), "static target survived clutter removal")
            self.assertTrue(np.any(np.abs(ranges - 2.0) < 0.1), "moving target lost")


if __name__ == "__main__":
    unittest.main()


class PublicDataTest(unittest.TestCase):
    """Reading third-party recordings: arrays only, and a reference heart rate from the ECG."""

    def test_pickle_with_anything_but_arrays_is_refused(self):
        import pickle
        from radarpipe.io import public_data
        arrays = [np.arange(6, dtype=np.complex128).reshape(1, 2, 3), np.linspace(0, 1, 3)]
        back = public_data.load_arrays(pickle.dumps(arrays))
        np.testing.assert_array_equal(back[0], arrays[0])
        import os
        with self.assertRaises(pickle.UnpicklingError):
            public_data.load_arrays(pickle.dumps(os.getcwd))          # a callable: would run on load

    def test_heart_rate_from_a_synthetic_ecg(self):
        from radarpipe.io import public_data
        fs, bpm = 256.0, 72.0
        t = np.arange(int(30 * fs)) / fs
        beats = np.arange(0.4, 30, 60 / bpm)
        ecg = sum(np.exp(-0.5 * ((t - b) / 0.012) ** 2) for b in beats) + 0.15 * np.sin(2 * np.pi * 0.25 * t)
        found = public_data.ecg_beats_s(ecg, fs)
        self.assertEqual(len(found), len(beats))
        self.assertAlmostEqual(public_data.heart_rate_bpm(found, 0, 30), bpm, delta=0.5)
        self.assertTrue(np.isnan(public_data.heart_rate_bpm(found, 0, 1.5)))


class HeartRateTest(unittest.TestCase):
    """dsp.heart_rate: the rate is found beside a much larger breathing movement and is not
    pulled to a breathing harmonic for a few seconds."""
    FS, LAM = 50.0, 0.005

    def _channels(self, heart_hz, seconds=30.0, harmonic_burst=False, seed=0):
        rng = np.random.default_rng(seed)
        t = np.arange(int(seconds * self.FS)) / self.FS
        breath = 4.0 * np.sin(2 * np.pi * 0.25 * t) + 0.8 * np.sin(2 * np.pi * 0.5 * t)
        if harmonic_burst:                                   # 5th breathing harmonic, strong for 6 s
            breath = breath + 0.5 * np.sin(2 * np.pi * 1.25 * t) * ((t > 10) & (t < 16))
        beat = 2 * np.pi * heart_hz * t
        mm = breath + 0.25 * np.sin(beat) + 0.08 * np.sin(2 * beat)
        phase = 4 * np.pi * mm * 1e-3 / self.LAM
        out = np.empty((len(t), 4, 3), np.complex64)
        for c in range(4):
            for k in range(3):
                noise = 0.03 * (rng.normal(size=len(t)) + 1j * rng.normal(size=len(t)))
                out[:, c, k] = (2 + 1j) + np.exp(1j * (phase + c)) * (1.0 if k == 1 else 0.4) + noise
        return out

    def test_rate_beside_large_breathing(self):
        from radarpipe.dsp import heart_rate
        for bpm in (54.0, 72.0, 96.0, 132.0):
            got = heart_rate.estimate(self._channels(bpm / 60), self.FS, self.LAM)
            self.assertAlmostEqual(got.bpm, bpm, delta=2.0)
            self.assertGreater(got.confidence, 1.5)

    def test_short_harmonic_burst_does_not_move_the_rate(self):
        from radarpipe.dsp import heart_rate
        got = heart_rate.estimate(self._channels(1.05, harmonic_burst=True), self.FS, self.LAM)
        self.assertLess(np.ptp(got.path_bpm), 4.0)
        self.assertAlmostEqual(got.bpm, 63.0, delta=2.0)

    def test_window_shorter_than_one_analysis_window(self):
        from radarpipe.dsp import heart_rate
        self.assertIsNone(heart_rate.estimate(self._channels(1.2, seconds=5.0), self.FS, self.LAM))
        self.assertEqual(heart_rate.body_bins(0, 64), (1, 2))
        self.assertEqual(heart_rate.body_bins(63, 64), (62, 64))

    def test_window_too_short_for_the_filters_gives_no_rate_and_no_error(self):
        """Below 55 frames (1.1 s) scipy raised: detrend (0 frames), circle fit (1-2), decimation
        (3-27), band-pass (28-54). The first rate comes with one whole short-time window."""
        from radarpipe.dsp import heart_rate
        channels = self._channels(1.2, seconds=heart_rate.STFT_S)
        for frames in (0, 2, 20, 54, 399):
            self.assertIsNone(heart_rate.estimate(channels[:frames], self.FS, self.LAM), frames)
        self.assertAlmostEqual(heart_rate.estimate(channels, self.FS, self.LAM).bpm, 72.0, delta=3.0)
