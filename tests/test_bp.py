"""Tests of the blood-pressure package on signals with known answers.

Run from the project root:  python -m unittest discover -s tests -t .
"""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np

from radarpipe.bp import beats as bt
from radarpipe.bp import evaluate as ev
from radarpipe.dsp import angle
from radarpipe.bp import features as ft
from radarpipe.bp import models
from radarpipe.bp import signal as sig
from radarpipe.bp import workflow
from radarpipe.io.recording import Recording
from radarpipe.pipeline import bp as bp_pipelines
from radarpipe.pipeline.stage import run_pipeline
from tests import synthetic, synthetic_bp as sb


class SignalTest(unittest.TestCase):
    def test_circle_fit_recovers_dc_offset(self):
        rng = np.random.default_rng(0)
        phase = 0.8 * np.sin(np.linspace(0, 20, 500))                     # an arc, not a full circle
        z = (3 + 2j) + 5 * np.exp(1j * phase) + 0.01 * (rng.standard_normal(500) + 1j * rng.standard_normal(500))
        centre, radius = sig.circle_fit(z)
        self.assertAlmostEqual(abs(centre - (3 + 2j)), 0, delta=0.05)
        self.assertAlmostEqual(radius, 5, delta=0.05)

    def test_ellipse_fit_removes_iq_imbalance(self):
        """Six-port / CW I/Q with gain and phase imbalance: the ellipse fit recovers the phase,
        a circle fit leaves a periodic error (Erlangen dataset case)."""
        rng = np.random.default_rng(0)
        t = np.arange(0, 20, 1 / 500)
        phi = 3.0 * np.sin(2 * np.pi * 0.25 * t) + 0.2 * np.sin(2 * np.pi * 1.2 * t)
        z = (1.2 * np.cos(phi) + 0.5) + 1j * (np.sin(phi + 0.15) - 0.3)
        z = z + 0.005 * (rng.standard_normal(len(t)) + 1j * rng.standard_normal(len(t)))
        w, centre, method = sig.ellipse_to_circle(z)
        self.assertEqual(method, "ellipse")
        self.assertAlmostEqual(abs(centre - (0.5 - 0.3j)), 0, delta=0.01)
        err = lambda est: np.sqrt(np.mean((est - est.mean() - (phi - phi.mean())) ** 2))
        self.assertLess(err(np.unwrap(np.angle(w))), 0.01)
        self.assertGreater(err(np.unwrap(np.angle(z - sig.circle_fit(z)[0]))), 0.05)

    def test_vmd_separates_breathing_and_heart(self):
        fs = 20.0
        t = np.arange(0, 30, 1 / fs)
        x = 3 * np.sin(2 * np.pi * 0.25 * t) + 0.3 * np.sin(2 * np.pi * 1.2 * t)
        modes, centres = sig.vmd(x, fs, k=3)
        self.assertTrue(np.any(np.abs(centres - 0.25) < 0.05))
        self.assertTrue(np.any(np.abs(centres - 1.2) < 0.05))
        np.testing.assert_allclose(modes.sum(axis=0)[50:-50], x[50:-50], atol=0.3)

    def test_periodicity_and_pair_direction(self):
        fs = 100.0
        t = np.arange(0, 20, 1 / fs)
        score, lag = sig.periodicity(np.sin(2 * np.pi * 1.25 * t), fs)
        self.assertGreater(score, 0.9)
        self.assertAlmostEqual(lag, 0.8, delta=0.02)
        cfg = synthetic.config(synthetic.BASE, 1)
        for az, el in ((40.0, 0.0), (-25.0, 10.0)):
            w = synthetic.element_phases(cfg, az, el).ravel()
            est_az, est_el = angle.pair_direction(w, cfg.tx_order, cfg.rx_channels)
            self.assertAlmostEqual(est_az, az, delta=1.0)
            self.assertAlmostEqual(est_el, el, delta=1.0)


class BeatsFeaturesTest(unittest.TestCase):
    def setUp(self):
        self.fs = 200.0
        t = np.arange(0, 20, 1 / self.fs)
        self.feet_true = np.arange(0.3, 19, 0.8)
        self.x = sum(sb.arterial_pulse(np.clip((t - f) / 0.8, 0, None)) * ((t >= f) & (t < f + 0.8))
                     for f in self.feet_true)

    def test_ampd_and_tangent_feet(self):
        peaks = bt.ampd(self.x, max_scale=int(1.5 * self.fs))
        self.assertGreaterEqual(len(peaks), len(self.feet_true) - 1)       # AMPD skips a peak at the edge
        feet = bt.tangent_feet(self.x, bt.detect_peaks(self.x, self.fs), self.fs) / self.fs
        np.testing.assert_allclose(feet, self.feet_true[: len(feet)], atol=0.02)

    def test_pulse_wave_features_follow_the_shape(self):
        foot = int(self.feet_true[3] * self.fs)
        beat = self.x[foot: foot + int(0.8 * self.fs)]
        f = ft.pulse_wave_features(beat, self.fs)
        self.assertAlmostEqual(f["sut_s"], 0.12 * 0.8, delta=0.01)       # peak at 12 % of the period
        self.assertLess(f["sw50_s"], f["sw10_s"])
        self.assertGreater(ft.half_level_area(beat, self.fs), 0)
        r, _ = bt.template_correlation(bt.segment(self.x, (self.feet_true * self.fs).astype(int)))
        self.assertGreater(r.min(), 0.95)

    def test_inflection_finds_an_upstroke_shoulder(self):
        """Early reflection: a shoulder at ~0.10 s before the 0.19 s peak -> TR just after it
        (the old nearest-to-peak zero crossing returned 0.16 s, the steepest point of the 2nd rise)."""
        t = np.arange(0, 0.8, 1 / self.fs)
        g = lambda c, w, a: a * np.exp(-((t - c) / w) ** 2)
        f = ft.pulse_wave_features(g(0.10, 0.035, 0.75) + g(0.19, 0.05, 1.0) + g(0.45, 0.08, 0.3), self.fs)
        self.assertAlmostEqual(f["sut_s"], 0.19, delta=0.01)
        self.assertGreater(f["tr_s"], 0.10)
        self.assertLess(f["tr_s"], 0.14)
        self.assertGreater(f["augmentation"], 0)


class ModelTest(unittest.TestCase):
    def test_calibrated_log_ptt_model_recovers_bp(self):
        rng = np.random.default_rng(0)
        rows_x, rows_y, subj = [], [], []
        for s in range(6):
            offset = rng.normal(0, 8)                                       # person-specific level
            for dbp in np.linspace(65, 95, 6):
                rows_x.append([sb.ptt_from_dbp(dbp) * (1 + rng.normal(0, 0.005))])
                rows_y.append(dbp + offset)
                subj.append(f"S{s}")
        X, y, subj = np.array(rows_x), np.array(rows_y), np.array(subj)
        train = subj != "S0"
        pop = models.fit_population(X[train], y[train], subj[train], ["ptt_s"], ["log"], alpha=1e-3)
        self.assertAlmostEqual(pop["coef"][0], -60, delta=3)                # DBP = 75 - 60 ln(PTT/0.2)
        test = ~train
        model = models.calibrate(pop, X[test][:1], y[test][:1])            # one cuff reading
        err = models.predict(model, X[test]) - y[test]
        self.assertLess(np.abs(err).max(), 3)

    def test_poon_zhang_identity_at_calibration(self):
        sbp, dbp = models.poon_zhang(np.array([0.2, 0.18]), 0.2, 120, 80)
        self.assertAlmostEqual(sbp[0], 120)
        self.assertAlmostEqual(dbp[0], 80)
        self.assertGreater(sbp[1], 120)                                      # shorter PTT -> higher BP


class EvaluateTest(unittest.TestCase):
    def test_iso_limits_and_grades(self):
        self.assertAlmostEqual(ev.sd_max(0.0), 6.95, delta=0.01)
        self.assertAlmostEqual(ev.sd_max(5.0), 4.81, delta=0.01)
        self.assertTrue(np.isnan(ev.sd_max(5.5)))
        self.assertEqual(ev.bhs_grade(np.array([1, 2, 3, 4, 6, 7, 8, 9, 11, 16]))[0], "C")   # 40/80/90 %
        self.assertEqual(ev.bhs_grade(np.array([1, 2, 3, 6, 7, 8, 9, 11, 12, 16]))[0], "D")
        self.assertEqual(ev.bhs_grade(np.full(20, 2.0))[0], "A")
        rng = np.random.default_rng(1)
        ref = rng.normal(120, 15, 200)
        m = ev.metrics(ref + rng.normal(1, 4, 200), ref, np.repeat(np.arange(20), 10), "sbp")
        self.assertTrue(m["aami_criterion1"])
        self.assertGreater(m["pte"], 0.9)


class PipelineTest(unittest.TestCase):
    """bp-ptt end to end on a synthetic two-site recording in the real on-disk format."""

    def test_ptt_pipeline_recovers_transit_time(self):
        fs, seconds, ptt = 200.0, 10.0, 0.18
        frames = int(fs * seconds)
        cfg = sb.small_bp_config(frames, 1000 / fs)
        chest, wrist, _ = sb.motions(seconds, 72, ptt)
        data = synthetic.encode_2lane(sb.two_site_adc(cfg, frames, chest, wrist), iq_swap=cfg.sample_swap == 1)
        with tempfile.TemporaryDirectory() as tmp:
            rec = Recording.create(Path(tmp), cfg, list(cfg.commands), data, {}, name="rec")
            out = Path(tmp) / "out"
            ctx = run_pipeline(bp_pipelines.ALGORITHMS["bp-ptt"].stages, bp_pipelines.initial_context(rec, "bp-ptt"),
                               out, log=lambda _: None)
            self.assertAlmostEqual(ctx["sites"]["distal"].range_m, 0.15, delta=0.05)
            self.assertAlmostEqual(ctx["bp_features"]["ptt_s"], ptt, delta=0.03)   # fixed fiducial bias, see below
            self.assertAlmostEqual(ctx["bp_features"]["hr_bpm"], 72, delta=3)
            self.assertIsNone(ctx["bp"])                                     # never a BP number uncalibrated
            self.assertEqual(len(list(out.glob("*.png"))), len(bp_pipelines.ALGORITHMS["bp-ptt"].stages))


class TransitTrackingTest(unittest.TestCase):
    def test_ptt_changes_are_tracked(self):
        """The fiducials carry a constant bias (~+20 ms here: the filtered AO peak comes early),
        which a subject calibration removes; *changes* of PTT must be exact."""
        fs, seconds = 200.0, 10.0
        t = np.arange(0, seconds, 1 / fs)
        estimates = []
        for ptt in (0.15, 0.18, 0.22):
            chest, wrist, _ = sb.motions(seconds, 72, ptt)
            prox = sig.derivative(sig.polynomial_detrend(sig.bandpass(chest(t), fs, (0.5, 10)), 4), fs, 2)
            dist = sig.lowpass(sig.polynomial_detrend(sig.bandpass(wrist(t), fs, (0.5, 100)), 4), fs, 10)
            tt = ft.transit_times(prox, dist, fs)
            estimates.append(ft.smoothed_median(tt.ptt_s, tt.keep))
        np.testing.assert_allclose(np.diff(estimates), [0.03, 0.04], atol=0.004)


class WorkflowTest(unittest.TestCase):
    def test_leave_one_subject_out_beats_carry_forward(self):
        """Feature table where PTT tracks within-subject DBP changes: the calibrated model must
        beat the carry-forward baseline B0, which knows only the calibration reading."""
        rng = np.random.default_rng(3)
        rows = []
        for s in range(5):
            offset = rng.normal(0, 8)
            for k, dbp in enumerate(rng.uniform(65, 95, 8)):
                rows.append({"recording": f"r{s}{k}", "subject": f"S{s}", "role": "cal" if k == 0 else "test",
                             "sbp": dbp + 40 + offset, "dbp": dbp + offset, "inputs": None,
                             "features": {"ptt_s": sb.ptt_from_dbp(dbp) * (1 + rng.normal(0, 0.01)),
                                          "hr_bpm": 70 + rng.normal(0, 3)}})
        report, _ = workflow.evaluate(rows, "bp-ptt", log=lambda _: None)
        main = next(k for k in report["methods"] if k.startswith("bp-ptt: ptt_s"))
        dbp = report["methods"][main]["dbp"]
        b0 = report["methods"]["B0 carry calibration"]["dbp"]
        self.assertLess(dbp["mae"], 0.5 * b0["mae"])
        self.assertGreater(dbp["skill_vs_B0"], 0.5)


class NetsTest(unittest.TestCase):
    def test_networks_train_and_predict_shapes(self):
        from radarpipe.bp import nets
        rng = np.random.default_rng(0)
        cfg = nets.TrainConfig(epochs=1, batch=4)
        cases = {"trccbp": (rng.standard_normal((8, 1, 30)), {}),
                 "rfbp": (rng.standard_normal((8, 2, 200)), {"widths": (8, 16)}),
                 "dualstage": (rng.standard_normal((8, 2, 2, 300)), {"widths": (8, 16), "feat": 8, "d_model": 16})}
        for arch, (x, kwargs) in cases.items():
            y = rng.normal(100, 10, (8, 2)) if arch != "dualstage" else rng.normal(100, 10, (8, 2, 2))
            bundle = nets.train(arch, x.astype(np.float32), y, cfg, log=None, **kwargs)
            out = nets.predict(bundle, x.astype(np.float32))
            self.assertEqual(out.shape, y.shape, arch)


class WaveBPTest(unittest.TestCase):
    def test_mmformer_shapes_training_and_beats(self):
        from radarpipe.bp import wavebp
        rng = np.random.default_rng(0)
        t = np.arange(wavebp.WINDOW) / wavebp.FS
        abp = 80 + 40 * np.clip(np.sin(2 * np.pi * 1.2 * t), 0, None) ** 2           # 72 beats/min, 80-120
        sbp, dbp = wavebp.beat_values(abp)
        self.assertAlmostEqual(float(np.median(sbp)), 120, delta=1)
        self.assertAlmostEqual(float(np.median(dbp)), 80, delta=1)
        np.testing.assert_allclose(wavebp.bp_from_waveform(abp), (120, 80), atol=1)
        swing = abp + 25 * np.sin(2 * np.pi * 0.08 * t)                          # Valsalva-like slow swing
        self.assertGreaterEqual(len(wavebp.beat_values(swing)[0]), 8)
        self.assertEqual(wavebp.aha_category(118, 76), 1)
        self.assertEqual(wavebp.aha_category(145, 85), 4)
        x = rng.standard_normal((4, 2, 1, wavebp.WINDOW)).astype(np.float32)
        y = np.tile(abp.astype(np.float32), (4, 1))
        kwargs = {"widths": (4, 4, 8, 8), "d_model": 16, "layers": 1, "heads": 2}
        bundle = wavebp.train(x, y, np.ones(4, int), wavebp.TrainConfig(epochs=1, batch=2), log=None, **kwargs)
        self.assertEqual(wavebp.predict(bundle, x).shape, (4, wavebp.WINDOW))
        self.assertEqual(wavebp.predict(bundle, x, category=3).shape, (4, wavebp.WINDOW))

    def test_checkpoint_resume_and_signature_guard(self):
        from radarpipe.bp import wavebp
        rng = np.random.default_rng(1)
        x = rng.standard_normal((4, 2, 1, wavebp.WINDOW)).astype(np.float32)
        y = rng.normal(100, 10, (4, wavebp.WINDOW)).astype(np.float32)
        kwargs = {"widths": (4, 4, 8, 8), "d_model": 16, "layers": 1, "heads": 2}
        cfg = wavebp.TrainConfig(epochs=2, batch=2)
        with tempfile.TemporaryDirectory() as tmp:
            ck = Path(tmp) / "fold1.ckpt"
            first = wavebp.train(x, y, np.ones(4, int), cfg, log=None, checkpoint=ck, **kwargs)
            self.assertTrue(ck.exists())
            again = wavebp.train(x, y, np.ones(4, int), cfg, log=None, checkpoint=ck, **kwargs)  # 2/2 done
            np.testing.assert_allclose(wavebp.predict(first, x), wavebp.predict(again, x), rtol=1e-5)
            with self.assertRaises(ValueError):                            # other settings: refused
                wavebp.train(x, y, np.ones(4, int), wavebp.TrainConfig(epochs=3, batch=2), log=None,
                             checkpoint=ck, **kwargs)


class SiteTypeTest(unittest.TestCase):
    """Chest vs wrist from the physics the papers report (range, breathing, pulse size, upstroke)."""

    def setUp(self):
        self.fs = 200.0
        self.t = np.arange(0, 30, 1 / self.fs)
        self.chest, wrist, _ = sb.motions(30, 70, 0.18)
        # a resting wrist: radial pulse only, the arm barely follows breathing (30 um)
        self.wrist = lambda x: wrist(x) - 0.5 * np.sin(2 * np.pi * 0.25 * x + 0.3) + 0.03 * np.sin(2 * np.pi * 0.25 * x)

    def test_chest_and_wrist(self):
        from radarpipe.bp import site_type
        chest = site_type.detect(self.chest(self.t), self.fs, 0.55)
        wrist = site_type.detect(self.wrist(self.t), self.fs, 0.12)
        self.assertEqual(chest.kind, site_type.CHEST)
        self.assertEqual(wrist.kind, site_type.WRIST)
        self.assertGreater(min(chest.confidence, wrist.confidence), 0.9)

    def test_signal_evidence_outweighs_range(self):
        """A wrist signal at chest distance is still a wrist: range is one rule among five."""
        from radarpipe.bp import site_type
        self.assertEqual(site_type.detect(self.wrist(self.t), self.fs, 0.5).kind, site_type.WRIST)

    def test_registry_sites_and_mismatch(self):
        from radarpipe import cli
        from radarpipe.bp import site_type
        from radarpipe.pipeline import bp
        self.assertEqual(set(cli.BP_NAMES), set(bp.ALGORITHMS))          # CLI list kept import-free
        self.assertEqual({a.name for a in bp.for_site(bp.WRIST)}, {"bp-morphology", "bp-ptt"})
        self.assertIn("bp-wavebp", {a.name for a in bp.for_site(bp.CHEST)})
        wrist = site_type.detect(self.wrist(self.t), self.fs, 0.12)
        self.assertIn("wrist", bp.site_mismatch({"algorithm": "bp-wavebp", "site_types": {"target": wrist}}))
        self.assertIsNone(bp.site_mismatch({"algorithm": "bp-morphology", "site_types": {"target": wrist}}))


class PriorTest(unittest.TestCase):
    def test_level_prior_beats_the_mean_and_reports_its_error(self):
        """BP level that depends on age, BMI and heart rate: the prior recovers the trend, stores
        its leave-one-out error, and treats a missing heart rate as the average one."""
        from radarpipe.bp import prior
        rng = np.random.default_rng(0)
        n = 120
        age, male, bmi, hr = rng.uniform(22, 76, n), rng.integers(0, 2, n).astype(float), rng.normal(25, 4, n), rng.normal(70, 10, n)
        sbp = 95 + 0.4 * age + 0.8 * (bmi - 25) + 0.2 * (hr - 70) + 3 * male + rng.normal(0, 6, n)
        dbp = 60 + 0.1 * age + 0.6 * (bmi - 25) + 0.3 * (hr - 70) + rng.normal(0, 4, n)
        model = prior.fit(np.column_stack([age, male, bmi, hr]), np.column_stack([sbp, dbp]))
        for t in ("sbp", "dbp"):
            self.assertLess(model["leave_one_out"][t]["mae"], model["leave_one_out"][t]["mean_predictor_mae"])
        young, old = prior.Profile.parse("25,f,165,60"), prior.Profile.parse("65,m,170,85")
        self.assertGreater(prior.predict(model, old, 70)[0], prior.predict(model, young, 70)[0] + 10)
        self.assertAlmostEqual(prior.predict(model, young)[0], prior.predict(model, young, float(hr.mean()))[0], delta=0.5)
        self.assertIn("typical error", prior.describe(model, young))
        # no profile (a demo): population average shifted by heart rate, and labelled as such
        slow, fast = prior.predict(model, None, 55.0), prior.predict(model, None, 90.0)
        self.assertGreater(fast[1], slow[1])
        self.assertAlmostEqual(prior.predict(model)[0], float(sbp.mean()), delta=1.0)
        self.assertIn("POPULATION AVERAGE", prior.describe(model))
        with self.assertRaises(ValueError):
            prior.Profile.parse("25,x,165,60")


if __name__ == "__main__":
    unittest.main()
