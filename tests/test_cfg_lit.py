"""The project's two radar configurations (2026-10-07; reports/baseline_configuration.txt and
reports/waveBP_configuration.txt): configs/base_line.cfg, the baseline (the values most chest-radar BP
papers share, slope 65 MHz/us; the default of `radarpipe collect` and scripts/hw_test_lit.py), and
configs/wave_bp.cfg, the baseline with the one cfg value adapted to WaveBP (slope 66.5 MHz/us; since
2026-10-08 the default of `radarpipe recorder`).
T1 the numbers RadarConfig derives from each, T2 the limits each must stay inside, T3 the raw-ADC file
layout (the three tests of docs/SPEC_bp_3tx_200fps_lit.md section 5, written for the baseline under its
former file name). No radar is needed; the hardware tests H1-H6 are run with scripts/hw_test_lit.py."""
from __future__ import annotations

import argparse
import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np

from radarpipe import cli
from radarpipe.config import LIGHT_SPEED, RadarConfig
from radarpipe.dsp import detection, slowtime
from radarpipe.io.recording import ADC_FILE, Recording
from radarpipe.pipeline import stages
from radarpipe.recorder import process
from tests import synthetic

DCA1000_MBPS = 325.0         # what the DCA1000 passes on at a packet delay of 25 us (TI DCA1000 user's guide)
SLOPE_STEP = 2.7e3 * 900 / 2 ** 26       # MHz/us per slope code on this chip (the SDK's CLI: cli_mmwave.c)
# what the owner's two text files say of each configuration, and the file as it was decided (sha256)
DECIDED = {
    synthetic.BASE: dict(
        file_sha256="e5605a5bc4fae24ccbf60ec7b33d52196c8765d66a64f0e52bbc7e4003500950",
        config_sha256="9935c165521ff091abaf45de783085bebd9d1b4ca834d1fdabae6a603de1258d",
        profile="profileCfg 0 60 10 6 60 0 0 65 1 256 5000 0 0 158", resolution_m=0.04504, centre_hz=62.054e9,
        wavelength_m=4.831e-3, bin_text="4.5 cm/bin", sweep_end_ghz=63.90, slope_code=1795, below_64_ghz=0.1002,
        beat_at_070_hz=303.5e3),
    synthetic.WAVEBP: dict(
        file_sha256="38fd1fc40be04d064ca63dbc70e942ec22fff8ce1871d167f1d9891ab0d296af",
        config_sha256="3e88fcf81907d2275140d1e1b566ead516557e74f22f77d8992ca2c2b66b0576",
        profile="profileCfg 0 60 10 6 60 0 0 66.5 1 256 5000 0 0 158", resolution_m=0.044025, centre_hz=62.1014e9,
        wavelength_m=4.8275e-3, bin_text="4.4 cm/bin", sweep_end_ghz=63.99, slope_code=1836, below_64_ghz=0.0111,
        beat_at_070_hz=310.5e3),
}


V2_NAME = "IWR6843AOP_BP_RawADC_v2_candidate.cfg"      # 2026-10-14: the raw-ADC configuration v2 (decision: keep v2)
V2_CONFIG_SHA256 = "fa96862d718139eaf582cc17b86cbae8a9d2fef9fe723c741fcd2d3ec0493d4f"


class RawAdcV2Test(unittest.TestCase):
    """configs/IWR6843AOP_BP_RawADC_v2_candidate.cfg: the 31 command lines of configs/hpf_test/HPF_test_B.cfg, what
    RadarConfig derives from them, its limits, and that scripts/hw_test_lit.py --cfg v2 tests this file."""

    def setUp(self):
        self.cfg = RadarConfig.from_file(synthetic.CONFIGS / V2_NAME)

    def test_the_commands_are_those_of_hpf_test_b(self):
        other = RadarConfig.from_file(synthetic.CONFIGS / "hpf_test" / "HPF_test_B.cfg")
        self.assertEqual(len(self.cfg.commands), 31)
        self.assertEqual(self.cfg.commands, other.commands)
        sent = "\n".join(self.cfg.capture_commands(0)) + "\n"
        self.assertEqual(hashlib.sha256(sent.encode("utf-8")).hexdigest(), V2_CONFIG_SHA256)
        base = synthetic.commands(synthetic.BASE)
        self.assertEqual([(x, y) for x, y in zip(base, self.cfg.commands) if x != y],
                         [("profileCfg 0 60 10 6 60 0 0 65 1 256 5000 0 0 158", "profileCfg 0 60 10 6 39 0 0 100.02 1 256 8000 0 0 158")])

    def test_derived_values(self):
        cfg = self.cfg
        self.assertEqual((cfg.num_samples, cfg.sample_rate_hz, cfg.num_range_bins, cfg.complex_output), (256, 8.0e6, 256, True))
        self.assertAlmostEqual(cfg.range_resolution_m, 0.04684, delta=2e-5)
        self.assertAlmostEqual(cfg.center_freq_hz, 62.200e9, delta=2e6)
        self.assertAlmostEqual(cfg.wavelength_m, 4.8198e-3, delta=1e-6)
        self.assertAlmostEqual(cfg.chirp_period_s, 49e-6, delta=1e-12)
        self.assertEqual((cfg.chirps_per_frame, cfg.tx_order, cfg.frame_rate_hz, cfg.bytes_per_frame), (12, (1, 3, 2), 200, 49152))
        self.assertAlmostEqual(cfg.active_duty_cycle, 0.1176, delta=1e-4)
        self.assertEqual([cfg.range_bin(m) for m in (0.40, 0.45, 0.50)], [9, 10, 11])      # 8.5 / 9.6 / 10.7 bins of 4.68 cm
        self.assertAlmostEqual(0.45 / cfg.range_resolution_m, 9.61, delta=0.01)
        self.assertEqual(process.Processor(cfg).gate, cfg.bin_gate(0.30, 0.70))

    def test_limits(self):
        cfg = self.cfg
        self.assertTrue(cfg.num_loops >= 4 and cfg.num_loops % 4 == 0)
        window_us = cfg.num_samples / cfg.sample_rate_hz * 1e6
        self.assertAlmostEqual(window_us, 32.0, delta=1e-9)
        self.assertLessEqual(cfg.adc_start_us + window_us, cfg.ramp_end_us)
        code = int(cfg.slope_mhz_per_us / SLOPE_STEP)
        self.assertEqual((code, code % 2), (2762, 0))                                       # an even code, as TI asks
        self.assertAlmostEqual(cfg.start_freq_ghz + code * SLOPE_STEP * cfg.ramp_end_us / 1e3, 63.9005, delta=1e-4)
        self.assertLess(cfg.slope_hz_per_s * 2 * 0.70 / LIGHT_SPEED, 0.9 * cfg.sample_rate_hz)
        self.assertAlmostEqual(cfg.bytes_per_frame * cfg.frame_rate_hz * 8 / 1e6, 78.6, delta=0.1)

    def test_hw_test_lit_knows_v2(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("hw_test_lit_v2", synthetic.CONFIGS.parent / "scripts" / "hw_test_lit.py")
        hw = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(hw)
        path = hw.CFGS["v2"]
        self.assertEqual(path, synthetic.CONFIGS / V2_NAME)
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), hw.CFG_SHA256[V2_NAME])
        self.assertEqual(hw.config_sha256(RadarConfig.from_file(path)), V2_CONFIG_SHA256)
        self.assertEqual((hw.RESULTS / "v2").parts[-2:], ("cfg_lit", "v2"))                  # where --cfg v2 puts its results


class DerivedValuesTest(unittest.TestCase):
    """T1: the table of spec section 3, for each of the two configurations."""

    def test_values_of_the_table(self):
        for name, want in DECIDED.items():
            cfg = RadarConfig.from_file(synthetic.CONFIGS / name)
            with self.subTest(cfg=name):
                self.assertEqual((cfg.num_samples, cfg.sample_rate_hz), (256, 5.0e6))
                self.assertAlmostEqual(cfg.range_resolution_m, want["resolution_m"], delta=1e-5)
                self.assertEqual((cfg.num_range_bins, cfg.complex_output), (256, True))
                self.assertAlmostEqual(cfg.center_freq_hz, want["centre_hz"], delta=1e6)
                self.assertAlmostEqual(cfg.wavelength_m, want["wavelength_m"], delta=1e-6)
                self.assertAlmostEqual(cfg.chirp_period_s, 70e-6, delta=1e-12)
                self.assertEqual((cfg.chirps_per_frame, cfg.tx_order), (12, (1, 3, 2)))
                self.assertEqual(cfg.frame_rate_hz, 200)
                self.assertAlmostEqual(cfg.active_duty_cycle, 0.168, delta=1e-3)
                self.assertEqual(cfg.bytes_per_frame, 49152)
                self.assertEqual([cfg.range_bin(m) for m in (0.40, 0.45, 0.50)], [9, 10, 11])
                text = cfg.summary()
                self.assertTrue(text.startswith("256 samples x 4 RX x 12 chirps (TX 1/3/2 x 4 loops), 48 KB/frame, 200 fps, "
                                                + want["bin_text"] + ", "), text)
                self.assertTrue(text.endswith("duty 16.8%"), text)

    def test_the_two_decided_files_and_the_copy_of_the_baseline_and_no_other(self):
        self.assertEqual(sorted(p.name for p in synthetic.CONFIGS.iterdir() if p.is_file()),
                         [V2_NAME, "base_line.cfg", "rf_bp.cfg", "wave_bp.cfg"])        # v2: RawAdcV2Test below
        self.assertEqual((synthetic.CONFIGS / "rf_bp.cfg").read_bytes(), (synthetic.CONFIGS / synthetic.BASE).read_bytes())
        for name, want in DECIDED.items():
            path = synthetic.CONFIGS / name
            commands = RadarConfig.from_file(path).capture_commands(0)           # what a session's meta.json hashes
            with self.subTest(cfg=name):
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), want["file_sha256"])
                self.assertEqual(hashlib.sha256(("\n".join(commands) + "\n").encode("utf-8")).hexdigest(), want["config_sha256"])
        base, wave, old = (synthetic.commands(name) for name in (synthetic.BASE, synthetic.WAVEBP, "old"))
        differ = lambda a, b: [(x, y) for x, y in zip(a, b) if x != y]
        self.assertEqual((len(base), len(wave), len(old)), (31, 31, 31))
        self.assertEqual(differ(base, wave), [(DECIDED[synthetic.BASE]["profile"], DECIDED[synthetic.WAVEBP]["profile"])])
        # the chirp of the sessions of 2026-10-05, no file any more: those sessions are still read
        self.assertEqual(differ(old, base), [("profileCfg 0 60 7 3 24 0 0 166 1 128 6250 0 0 158", DECIDED[synthetic.BASE]["profile"])])
        before = synthetic.config("old", 0)
        self.assertEqual((before.num_samples, before.sample_rate_hz, before.bytes_per_frame), (128, 6.25e6, 24576))

    def test_the_default_cfg_of_the_commands_that_record(self):
        """The Recorder and the Data Recorder record with raw-ADC configuration v2 unless told otherwise (the owner's
        decision of 2026-10-14; from 2026-10-08 until then the Recorder's default was the WaveBP configuration);
        `collect` keeps the baseline."""
        for name, cfg in (("recorder", V2_NAME), ("datarec", V2_NAME), ("collect", synthetic.BASE)):
            parser = argparse.ArgumentParser()
            cli.COMMANDS[name].arguments(parser)
            self.assertEqual(parser.get_default("cfg"), Path("configs") / cfg, name)
            self.assertTrue((synthetic.CONFIGS / parser.get_default("cfg").name).exists(), name)

    def test_distances_are_metres_and_become_bins_through_the_config(self):
        for name in (synthetic.BASE, synthetic.WAVEBP, "old"):           # 4.50, 4.40 and 4.41 cm per bin: the same bins
            cfg = synthetic.config(name, 0)
            processor = process.Processor(cfg)
            self.assertEqual((process.GATE_M, processor.gate_m, processor.gate), ((0.30, 0.70), (0.30, 0.70), (7, 15)), name)
            self.assertEqual((process.GUARD_M, processor.guard), (0.18, 4), name)
            self.assertEqual(cfg.range_bin(detection.CfarParams().min_range_m), 8, name)
        params = stages.default_params()
        self.assertEqual((params["range_min_m"], params["range_max_m"], params["cfar"].min_range_m), (0.30, 0.70, 0.35))
        half = RadarConfig.from_commands([c.replace(" 256 5000 ", " 128 5000 ") for c in synthetic.commands()])   # 9 cm bins
        self.assertEqual((process.Processor(half).gate, process.Processor(half).guard), (half.bin_gate(0.30, 0.70), 2))


class LimitsTest(unittest.TestCase):
    """T2: what the chip, the firmware and the capture board ask of each configuration."""

    def test_each_configuration_stays_inside_its_limits(self):
        for name, want in DECIDED.items():
            cfg = RadarConfig.from_file(synthetic.CONFIGS / name)
            with self.subTest(cfg=name):
                self.assertTrue(cfg.num_loops >= 4 and cfg.num_loops % 4 == 0)               # the demo hangs otherwise
                window_us = cfg.num_samples / cfg.sample_rate_hz * 1e6
                self.assertAlmostEqual(cfg.adc_start_us + window_us, 57.2, delta=1e-9)
                self.assertLessEqual(cfg.adc_start_us + window_us, cfg.ramp_end_us)         # sampling ends inside the ramp
                sweep_end_ghz = cfg.start_freq_ghz + cfg.slope_mhz_per_us * cfg.ramp_end_us / 1e3
                self.assertAlmostEqual(sweep_end_ghz, want["sweep_end_ghz"], delta=1e-9)
                self.assertLessEqual(sweep_end_ghz, 64.0)                                   # the 60-64 GHz band
                code = int(cfg.slope_mhz_per_us / SLOPE_STEP)                               # what the chip is told
                self.assertEqual(code, want["slope_code"])       # 1795 is odd (TI asks for even codes), 1836 is even
                self.assertAlmostEqual(64.0 - (cfg.start_freq_ghz + code * SLOPE_STEP * cfg.ramp_end_us / 1e3),
                                       want["below_64_ghz"], delta=1e-4)
                beat_hz = cfg.slope_hz_per_s * 2 * 0.70 / LIGHT_SPEED                       # a reflector at the gate's far end
                self.assertAlmostEqual(beat_hz, want["beat_at_070_hz"], delta=1e3)
                self.assertLess(beat_hz, 0.9 * cfg.sample_rate_hz)
                self.assertLess(cfg.active_duty_cycle, 0.5)
                mbps = cfg.bytes_per_frame * cfg.frame_rate_hz * 8 / 1e6
                self.assertAlmostEqual(mbps, 78.6, delta=0.1)
                self.assertLess(mbps, 0.5 * DCA1000_MBPS)


class DecodeTest(unittest.TestCase):
    """T3: a made adc_data.bin of 256 samples x 4 RX x 12 chirps x 3 frames with known numbers (the layout is
    the same for both configurations: they differ in the slope only)."""

    def test_file_layout_tx_order_and_iq(self):
        for name in DECIDED:
            cfg = RadarConfig.from_file(synthetic.CONFIGS / name)
            frames, chirps, rx, samples = 3, cfg.chirps_per_frame, cfg.num_rx, cfg.num_samples
            self.assertEqual((chirps, rx, samples, cfg.sample_swap), (12, 4, 256, 1), name)
            count = np.arange(frames * chirps * rx * samples).reshape(frames, chirps, rx, samples)
            i, q = count - 18432, 18431 - count                  # every I and every Q value occurs once
            # the stream as the DCA1000 writes it (TI: two LVDS lanes, complex): chirp after chirp, within a chirp
            # one RX after the other, within an RX two samples per group of four int16; adcbufCfg sampleSwap 1 = Q first
            words = np.empty((frames, chirps, rx, samples // 2, 4), "<i2")
            words[..., 0], words[..., 1] = q[..., 0::2], q[..., 1::2]
            words[..., 2], words[..., 3] = i[..., 0::2], i[..., 1::2]
            with tempfile.TemporaryDirectory() as tmp:
                rec = Recording.create(Path(tmp), cfg, list(cfg.commands), words.tobytes(), {"synthetic": True}, name="rec")
                self.assertEqual(((rec.path / ADC_FILE).stat().st_size, rec.num_frames), (3 * 49152, 3))
                cube = Recording.load(rec.path).cube()
            self.assertEqual((cube.shape, cube.dtype), ((3, 12, 4, 256), np.complex64))
            np.testing.assert_array_equal(cube.real, i)
            np.testing.assert_array_equal(cube.imag, q)
            self.assertEqual(cube[2, 7, 3, 200], complex(i[2, 7, 3, 200], q[2, 7, 3, 200]))
            # chirp c of a frame is TX (1, 3, 2)[c % 3]; the 12 virtual channels are TX1 x RX1-4, TX3 x RX1-4, TX2 x RX1-4
            self.assertEqual((cfg.tx_per_chirp, cfg.tx_order), ((1, 3, 2), (1, 3, 2)))
            channels = slowtime.virtual_channels(cube, cfg.chirps_per_loop)
            self.assertEqual(channels.shape, (3, 12, 256))
            for k, tx in enumerate(cfg.tx_order):
                mean = cube[:, k::3].mean(axis=1)                # the 4 loops of this TX: chirps k, k + 3, k + 6, k + 9
                np.testing.assert_allclose(channels[:, 4 * k:4 * k + 4], mean, rtol=1e-6, err_msg=f"TX{tx}")


if __name__ == "__main__":
    unittest.main()
