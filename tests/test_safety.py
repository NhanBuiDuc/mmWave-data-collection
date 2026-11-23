"""Risk controls, security and regulatory tooling (requirements SRS-BP-002..007, SRS-SEC-*, SRS-LBL-001)."""
from __future__ import annotations

import json
from pathlib import Path
import queue
import socket
import tempfile
from datetime import datetime, timedelta
import unittest

import numpy as np

from radarpipe import audit, integrity, labeling
from radarpipe.bp import clinical, session, site_type
from radarpipe.io import dca1000
from radarpipe.live import tracking as trk
from radarpipe.live.engine import LiveEngine
from radarpipe.live.stream import Frame, FrameAssembler
from radarpipe.regulatory import bench, dossier, static_check
from tests import synthetic
from tests.test_live import scene


class _Source:
    def __init__(self, cfg):
        self.config, self.queue, self.label = cfg, queue.Queue(), "test"


def _feed(engine, cfg, cube, every: int = 20):
    """Run ingestion + the full update (tracking, validity, BP) in data time; returns snapshots."""
    raw = synthetic.encode_2lane(cube, iq_swap=cfg.sample_swap == 1)
    bpf = cfg.bytes_per_frame
    out = []
    for k in range(0, len(cube), every):
        engine._ingest([Frame(i, raw[i * bpf:(i + 1) * bpf], 0) for i in range(k, min(len(cube), k + every))])
        engine._update(engine.count / cfg.frame_rate_hz)
        out.append(engine.snapshot())
    return out


class LiveSafetyTest(unittest.TestCase):
    def setUp(self):
        self.cfg = synthetic.config(synthetic.BASE, 1)
        self.wall = {"range_m": lambda t: 2.6 + 0 * t, "amp": 4000.0}

    def _engine(self, log=None, **kwargs):
        engine = LiveEngine(_Source(self.cfg), None, "bp-wavebp", {"kind": "test"}, log=lambda _: None,
                            audit=log, **kwargs)
        engine.bp_window_s, engine.bp_every_s = 1.0, 0.3
        engine._bp = lambda person: {"bp": {"sbp": 118.0, "dbp": 76.0, "label": "test model"}, "bp_status": "ok"}
        return engine

    def test_values_are_withheld_when_radar_data_is_lost(self):
        """SRS-DAT-006: complete data -> rates and BP; every second frame missing -> the loss is
        reported, nothing is shown, the event is in the audit log; complete again -> values return."""
        breathing = lambda t: 2.0 * np.sin(2 * np.pi * 0.25 * t)
        person = {"range_m": lambda t: 0.6 + 0 * t, "disp_mm": breathing, "amp": 3000.0}
        cfg = self.cfg
        cube = scene(cfg, 12.0, [person, self.wall])
        raw = synthetic.encode_2lane(cube, iq_swap=cfg.sample_swap == 1)
        bpf, fs = cfg.bytes_per_frame, cfg.frame_rate_hz
        with tempfile.TemporaryDirectory() as tmp:
            log = audit.AuditLog(Path(tmp) / "audit.jsonl")
            engine = self._engine(log)
            snaps = []
            for k in range(0, len(cube), 20):
                t = k / fs
                keep = [i for i in range(k, min(len(cube), k + 20)) if not (4.0 <= t < 8.0 and i % 2)]
                engine._ingest([Frame(i, raw[i * bpf:(i + 1) * bpf], 0) for i in keep])
                engine._update(t)
                snaps.append((t, engine.snapshot()))
            events = [json.loads(line)["event"] for line in (Path(tmp) / "audit.jsonl").read_text().splitlines()]
        before = [s for t, s in snaps if 2.5 < t < 3.9]
        during = [s for t, s in snaps if 5.0 < t < 7.9]
        after = [s for t, s in snaps if t > 11.5]
        self.assertTrue(all(s.data_loss == 0 for s in before))
        self.assertTrue(any(s.bp for s in before))
        self.assertTrue(all(s.data_loss > 0.15 for s in during), [round(s.data_loss, 2) for s in during])
        self.assertTrue(all(0.45 < s.data_loss < 0.55 for t, s in snaps if 7.2 < t < 7.9))
        self.assertTrue(all(s.bp is None and s.heart_bpm is None and s.breath_bpm is None for s in during))
        self.assertTrue(all("radar data is lost" in s.bp_status for s in during))
        self.assertTrue(all(s.data_loss == 0 for s in after))
        self.assertTrue(any(s.bp for s in after))
        self.assertIn("data_loss", events)
        self.assertIn("data_loss_end", events)

    def test_bp_is_withheld_when_conditions_fail(self):
        """Still body -> a value; moving body -> no value and the reason; wrong body site -> no value.
        Every change is written to the audit log."""
        breathing = lambda t: 2.0 * np.sin(2 * np.pi * 0.25 * t)
        moving = lambda t: breathing(t) + np.where(t > 4.0, 4.0 * np.sin(2 * np.pi * 2.0 * t), 0.0)
        person = {"range_m": lambda t: 0.6 + 0 * t, "disp_mm": moving, "amp": 3000.0}
        with tempfile.TemporaryDirectory() as tmp:
            log = audit.AuditLog(Path(tmp) / "audit.jsonl")
            snaps = _feed(self._engine(log), self.cfg, scene(self.cfg, 7.0, [person, self.wall]))
            still = [s for s in snaps if 2.5 < s.time_s < 3.9]
            busy = [s for s in snaps if s.time_s > 5.5]
            self.assertTrue(any(s.bp for s in still))
            self.assertEqual(still[-1].bp["sbp"], 118.0)
            self.assertTrue(all(s.bp is None for s in busy))
            self.assertIn("body is moving", busy[-1].bp_status)
            self.assertIn(busy[-1].person.motion_level, (trk.MODERATE, trk.STRONG))
            events = [json.loads(line)["event"] for line in (Path(tmp) / "audit.jsonl").read_text().splitlines()]
            self.assertIn("bp_estimate", events)
            self.assertIn("bp_withheld", events)
            self.assertTrue(audit.verify(Path(tmp) / "audit.jsonl")[0])
        engine = self._engine()
        wrist = site_type.SiteDecision(site_type.WRIST, 0.95, -3.0)               # chest model, wrist in view
        engine._vitals = lambda person: setattr(engine, "_site", wrist) or {}      # the site classifier says: wrist
        still_person = {"range_m": lambda t: 0.6 + 0 * t, "disp_mm": breathing, "amp": 3000.0}
        last = _feed(engine, self.cfg, scene(self.cfg, 4.0, [still_person, self.wall]))[-1]
        self.assertIsNone(last.bp)
        self.assertIn("wrist", last.bp_status)

    def test_cuff_calibration_and_input_validation(self):
        from radarpipe.cli import _parse_cuff
        engine = self._engine(cuff=(125.0, 80.0))
        first, label = engine._bp_level(np.array([100.0, 81.0]), "model")
        np.testing.assert_allclose(first, (125.0, 80.0))
        self.assertIn("cuff 125/80", label)
        np.testing.assert_allclose(engine._bp_level(np.array([103.0, 79.0]), "model")[0], (128.0, 78.0))
        self.assertEqual(_parse_cuff("125/80"), (125.0, 80.0))
        self.assertIsNone(_parse_cuff(None))
        for bad in ("80/120", "300/100", "120", "120/80/60"):
            with self.assertRaises(SystemExit):
                _parse_cuff(bad)
        with self.assertRaises(ValueError):
            _parse_cuff("abc/def")


class LabelingTest(unittest.TestCase):
    def test_notice_identification_and_status(self):
        from radarpipe import __version__
        self.assertEqual(labeling.REGULATORY_STATUS, "investigational")
        self.assertIn("not for diagnosis", labeling.SHORT_NOTICE.lower())
        self.assertIn("cuff", labeling.SHORT_NOTICE.lower())
        self.assertIn(__version__, labeling.identification())
        self.assertTrue(any("ISO 81060-2" in line for line in labeling.LIMITATIONS))


class ClinicalProtocolTest(unittest.TestCase):
    @staticmethod
    def _cohort(n: int = 90, male_share: float = 0.5):
        rng = np.random.default_rng(0)
        subjects = np.repeat([f"S{i:03d}" for i in range(n)], 3)
        sex = np.repeat(["m" if i < n * male_share else "f" for i in range(n)], 3)
        level = np.repeat(np.linspace(88, 178, n), 3)                  # low, normal and hypertensive subjects
        sbp = level + rng.normal(0, 3, len(level))
        dbp = 0.55 * level + 8 + rng.normal(0, 2, len(level))
        return subjects, sex, sbp, dbp

    def test_iso_81060_2_population_requirements(self):
        ok = clinical.check_iso_81060_2(*self._cohort())
        self.assertTrue(all(f.passed for f in ok), clinical.report(ok))
        few = clinical.check_iso_81060_2(*self._cohort(n=30))
        self.assertFalse(few[0].passed)
        self.assertFalse(few[1].passed)
        men = {f.requirement: f.passed for f in clinical.check_iso_81060_2(*self._cohort(male_share=0.9))}
        self.assertFalse(men[">= 30% female"])
        subjects, sex, sbp, dbp = self._cohort()
        narrow = {f.requirement: f.passed
                  for f in clinical.check_iso_81060_2(subjects, sex, np.clip(sbp, 105, 135), np.clip(dbp, 65, 82))}
        self.assertFalse(narrow[">= 5% of systolic reference readings >= 160 mmHg"])
        self.assertFalse(narrow[">= 20% of diastolic reference readings >= 85 mmHg"])
        self.assertIn("does NOT meet", clinical.report(few))
        self.assertAlmostEqual(clinical.change_coverage([120, 135, 122, 100], [120, 120, 120, 120]), 0.5)


class SessionTest(unittest.TestCase):
    """SRS-BP-009: what makes a radar recording + two cuff readings a valid pair."""
    GOOD = {"presence_share": 1.0, "extra_people_share": 0.0, "motion_level": "STILL", "range_m": 0.52,
            "heart_bpm": 68.0}

    def _row(self, before="128/82", after="124/80", summary=None, complete=True):
        return session.row("rec1", "S012", "test", "rest", session.parse_reading(before),
                           session.parse_reading(after), summary or self.GOOD, complete, "Omron")

    def test_stable_pair_is_accepted_with_mean_reference(self):
        r = self._row()
        self.assertEqual((r["accepted"], r["sbp"], r["dbp"], r["reason"]), ("yes", "126.0", "81.0", ""))

    def test_unstable_reference_is_rejected(self):
        self.assertEqual(self._row("140/82", "127/80")["accepted"], "no")        # 13 > 12 systolic
        self.assertEqual(self._row("128/90", "126/81")["accepted"], "no")        # 9 > 8 diastolic
        self.assertEqual(self._row("140/82", "128/74")["accepted"], "yes")       # exactly at the limits

    def test_recovery_reference_is_interpolated_in_time_and_not_refused(self):
        t0 = datetime(2026, 10, 1, 10, 0, 0)
        before = session.Reading(160, 84, t0)
        after = session.Reading(140, 80, t0 + timedelta(seconds=120))
        mid, stop = t0 + timedelta(seconds=30), t0 - timedelta(seconds=60)
        r = session.row("rec1", "S012", "test", "recovery", before, after, self.GOOD, True, "Omron", mid, stop)
        self.assertEqual((r["accepted"], r["sbp"], r["dbp"], r["label"]), ("yes", "155.0", "83.0", "interpolated"))
        self.assertEqual((r["sbp_spread"], r["dbp_spread"], r["min_after_stop"]), ("20", "4", "1.5"))
        rest = session.row("rec1", "S012", "test", "rest", before, after, self.GOOD, True, "Omron", mid)
        self.assertEqual((rest["accepted"], rest["label"]), ("no", "mean"))      # same readings refused at rest
        moved = session.row("rec1", "S012", "test", "recovery", before, after,
                            {**self.GOOD, "motion_level": "MODERATE"}, True, "Omron", mid)
        self.assertEqual(moved["accepted"], "no")
        untimed = session.row("rec1", "S012", "test", "recovery", session.Reading(160, 84),
                              session.Reading(140, 80), self.GOOD)
        self.assertEqual((untimed["sbp"], untimed["label"]), ("150.0", "mean"))

    def test_sheet_of_another_version_is_not_extended(self):
        with tempfile.TemporaryDirectory() as tmp:
            sheet = Path(tmp) / "session.csv"
            sheet.write_text("time,recording,subject\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                session.append(sheet, self._row())

    def test_movement_absence_and_second_person_are_rejected(self):
        for change in ({"motion_level": "MODERATE"}, {"presence_share": 0.5}, {"extra_people_share": 0.4}):
            r = self._row(summary={**self.GOOD, **change})
            self.assertEqual(r["accepted"], "no", change)
            self.assertTrue(r["reason"])
        self.assertEqual(self._row(complete=False)["accepted"], "no")
        self.assertEqual(self._row(summary={**self.GOOD, "motion_level": "SLIGHT"})["accepted"], "yes")

    def test_sheet_keeps_rejected_rows_and_refuses_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            sheet = Path(tmp) / "session.csv"
            session.append(sheet, self._row())
            session.append(sheet, self._row("150/82", "127/80"))
            self.assertEqual(len(session.accepted(sheet)), 1)
            self.assertEqual(session.progress(sheet)["rejected"], 1)
            self.assertEqual(len(sheet.read_text(encoding="utf-8").splitlines()), 3)
        for name in ("Nguyen Van A", "nhan", "S01; DROP"):
            with self.assertRaises(ValueError):
                session.check_subject(name)
        for text in ("80/120", "abc", "120"):
            with self.assertRaises(ValueError):
                session.parse_reading(text)


class SecurityTest(unittest.TestCase):
    class _Socket:
        def __init__(self, datagrams):
            self.datagrams = list(datagrams)

        def recvfrom(self, size):
            if not self.datagrams:
                raise socket.timeout
            return self.datagrams.pop(0)

    def test_only_well_formed_packets_from_the_dca1000(self):
        header = (7).to_bytes(4, "little") + (1000).to_bytes(6, "little")
        dca, other = (dca1000.DCA_IP, 4098), ("192.168.33.99", 4098)
        sock = self._Socket([(header + bytes(100), dca),                        # good
                             (header + bytes(100), other),                       # wrong sender
                             (header[:6], dca),                                  # shorter than the header
                             (header, dca),                                      # no payload
                             (header + bytes(101), dca),                         # half a sample
                             (header + bytes(dca1000.MAX_BYTES_PER_PACKET + 2), dca)])   # too long
        self.assertEqual(dca1000.read_data_packet(sock), (1000, bytes(100)))
        for _ in range(5):
            self.assertIsNone(dca1000.read_data_packet(sock))
        with self.assertRaises(socket.timeout):
            dca1000.read_data_packet(sock)

    def test_assembler_survives_random_input(self):
        """Malformed-input (fuzz) test: arbitrary offsets and lengths never raise and never give
        a negative missing count or a frame of the wrong size."""
        rng = np.random.default_rng(0)
        asm = FrameAssembler(240, depth=8, lag=1)
        frames = []
        for _ in range(4000):
            offset = int(rng.integers(0, 60_000)) if rng.random() < 0.9 else int(rng.integers(0, 2 ** 40))
            asm.add(offset, bytes(rng.integers(0, 256, int(rng.integers(1, 400)), dtype=np.uint8)))
            frames += asm.pop_ready()
        frames += asm.pop_ready(flush=True)
        self.assertTrue(frames)
        self.assertTrue(all(len(f.data) == 240 and 0 <= f.missing <= 240 for f in frames))
        indices = [f.index for f in frames]
        self.assertEqual(indices, sorted(set(indices)))

    def test_model_integrity_states(self):
        with tempfile.TemporaryDirectory() as tmp:
            model, manifest = Path(tmp) / "model.pt", Path(tmp) / "manifest.json"
            model.write_bytes(b"weights v1")
            self.assertEqual(integrity.verify(model, manifest).status, integrity.UNLISTED)
            digest = integrity.register(model, "first release", manifest).sha256
            verdict = integrity.verify(model, manifest)
            self.assertEqual((verdict.status, verdict.sha256, verdict.usable), (integrity.VERIFIED, digest, True))
            model.write_bytes(b"weights v2")
            changed = integrity.verify(model, manifest)
            self.assertEqual(changed.status, integrity.MODIFIED)
            self.assertFalse(changed.usable)
            self.assertIn("refused", changed.describe("model.pt"))

    def test_audit_chain_detects_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "audit.jsonl"
            log = audit.AuditLog(path)
            for k in range(5):
                log.write("bp_estimate", sbp=118 + k, dbp=76)
            audit.AuditLog(path).write("session_end")                       # a new process continues the chain
            self.assertEqual(audit.verify(path)[:2], (True, 6))
            lines = path.read_text(encoding="utf-8").splitlines()
            edited = lines[:2] + [lines[2].replace('"sbp": 120', '"sbp": 135')] + lines[3:]
            path.write_text("\n".join(edited) + "\n", encoding="utf-8")
            intact, _, message = audit.verify(path)
            self.assertFalse(intact)
            self.assertIn("line 4", message)                                # the record after the edited one
            path.write_text("\n".join(lines[:2] + lines[3:]) + "\n", encoding="utf-8")
            self.assertFalse(audit.verify(path)[0])                          # a removed record


class StaticAnalysisTest(unittest.TestCase):
    """SRS-SEC-006."""
    BAD = {
        "S01": "eval(text)",
        "S02": "import pickle\nmodel = pickle.load(f)",
        "S03": "import torch\nm = torch.load(path)",
        "S04": "import subprocess\nsubprocess.run(cmd, shell=True)",
        "S05": "sock.bind(('0.0.0.0', 4098))",
        "S06": "import yaml\ncfg = yaml.load(f)",
        "S07": "try:\n    run()\nexcept:\n    pass",
        "S08": "api_key = 'abcdef123456'",
        "S09": "urlopen('http://example.com/model.pt')",
    }

    def test_rules_detect_their_constructs(self):
        for rule, code in self.BAD.items():
            found = static_check.check_source(code)
            self.assertEqual([f.rule for f in found], [rule], code)
            self.assertFalse(found[0].accepted)
        ok = ("import torch\nm = torch.load(path, weights_only=True)\nsock.bind(('192.168.33.30', 4098))\n"
              "try:\n    run()\nexcept OSError:\n    pass\nimport yaml\ncfg = yaml.load(f, Loader=yaml.SafeLoader)")
        self.assertEqual(static_check.check_source(ok), [])
        accepted = static_check.check_source("m = pickle.load(f)  # static-ok: file written by this process")
        self.assertEqual(accepted[0].accepted, "file written by this process")

    def test_source_tree_has_no_open_finding(self):
        root = Path(__file__).resolve().parents[1]
        for folder in ("src", "scripts"):
            open_ = [f for f in static_check.check_tree(root / folder) if not f.accepted]
            self.assertEqual(open_, [], f"{folder}: {open_}")

    def test_sockets_listen_on_the_radar_interface_only(self):
        import socket as so
        s = so.socket(so.AF_INET, so.SOCK_DGRAM)
        with self.assertRaises(OSError) as ctx:
            dca1000._bind(s, 0, host="203.0.113.7")                 # an address this PC does not have
        self.assertIn("radarpipe check", str(ctx.exception))
        s = so.socket(so.AF_INET, so.SOCK_DGRAM)
        dca1000._bind(s, 0, host="127.0.0.1")
        self.assertEqual(s.getsockname()[0], "127.0.0.1")
        s.close()


class DossierTest(unittest.TestCase):
    def test_sbom_and_generated_documents(self):
        bom = dossier.sbom()
        names = {c["name"].lower(): c for c in bom["components"]}
        self.assertIn("numpy", names)
        self.assertEqual(names["numpy"]["version"], np.__version__)
        self.assertTrue(names["numpy"]["purl"].startswith("pkg:pypi/numpy@"))
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(dossier.generate(Path(tmp), run=False, log=lambda _: None))
            srs = (Path(tmp) / "04_software_requirements.md").read_text(encoding="utf-8")
            trace = (Path(tmp) / "07_traceability.md").read_text(encoding="utf-8")
            hazards = (Path(tmp) / "03_hazard_analysis.md").read_text(encoding="utf-8")
            self.assertIn("SRS-BP-004", srs)
            self.assertIn("H-02", trace)
            self.assertIn("OPEN", hazards)
            self.assertTrue((Path(tmp) / "sbom.json").exists())

    def test_bench_scoring(self):
        summary = {"presence_share": 0.97, "nearest_m": 0.52, "azimuth_deg": 4.0, "heart_bpm": 66.0,
                   "breath_bpm": 15.0, "motion_level": "still", "motion_mm_s": 3.0}
        row = {"recording": "recordings/a", "present": "1", "true_range_m": "0.50", "true_azimuth_deg": "0",
               "true_movement": "still", "ref_heart_bpm": "64", "ref_breath_bpm": "14"}
        checks = bench.score(row, summary)
        self.assertEqual([c.item for c in checks], ["presence", "range", "azimuth", "heart", "breath", "movement"])
        self.assertTrue(all(c.passed for c in checks))
        far = bench.score({**row, "true_range_m": "0.70"}, summary)
        self.assertFalse(next(c for c in far if c.item == "range").passed)
        empty = bench.score({"recording": "recordings/b", "present": "0"}, {"presence_share": 0.30})
        self.assertFalse(empty[0].passed)
        self.assertIn("SRS-DET-004", bench.report(checks))


if __name__ == "__main__":
    unittest.main()


class ModelErrorTest(unittest.TestCase):
    """The model's own estimate is stored beside the reference, and its error is summarised."""

    def test_error_of_the_model_against_the_reference(self):
        good = SessionTest.GOOD
        with tempfile.TemporaryDirectory() as tmp:
            sheet = Path(tmp) / "session.csv"
            for reading, est in (("120/80", (110, 85)), ("140/90", (112, 84)), ("100/70", (111, 86))):
                session.append(sheet, session.row("rec", "S01", "test", "rest", session.parse_reading(reading),
                                                  session.parse_reading(reading), good, True, "Omron",
                                                  estimate={"model": "m.pt", "sbp": est[0], "dbp": est[1]}))
            session.append(sheet, session.row("rec", "S01", "test", "rest", session.parse_reading("120/80"),
                                              session.parse_reading("120/80"), good))          # no estimate
            result = session.model_error(sheet)
        self.assertEqual(result["pairs"], 3)
        self.assertAlmostEqual(result["sbp"]["mean_error"], -9.0, places=3)                    # 111 - 120
        self.assertAlmostEqual(result["sbp"]["mae"], (10 + 28 + 11) / 3, places=3)
        self.assertAlmostEqual(result["sbp"]["mae_constant"], (0 + 20 + 20) / 3, places=3)
        self.assertEqual(result["sbp"]["estimate_range"], [110.0, 112.0])


class ReadingsTest(unittest.TestCase):
    """BP is reported as readings and their average, like an upper-arm monitor."""

    def test_reading_after_thirty_seconds_and_average_of_three_within_ten_minutes(self):
        from radarpipe.bp.readings import Readings
        r = Readings()
        self.assertIsNone(r.average(0.0))
        done = [r.add(t, 120 + t, 80.0) for t in range(0, 31, 5)]             # 0, 5, ..., 30 s
        self.assertTrue(all(d is None for d in done[:-1]))
        self.assertAlmostEqual(done[-1].sbp, 135.0)                           # mean of 120 ... 150
        self.assertEqual((done[-1].estimates, r.progress_s(31.0)), (7, 0.0))
        for start, level in ((100, 110.0), (200, 100.0), (300, 90.0)):
            for t in range(start, start + 31, 10):
                r.add(float(t), level, 70.0)
        avg = r.average(331.0)
        self.assertEqual(avg.estimates, 3)                                    # the first reading dropped out
        self.assertAlmostEqual(avg.sbp, 100.0)
        self.assertEqual(r.average(330.0 + 601.0), None)                      # all older than 10 minutes

    def test_movement_discards_the_running_measurement(self):
        from radarpipe.bp.readings import Readings
        r = Readings()
        r.add(0.0, 120, 80), r.add(20.0, 120, 80)
        self.assertEqual(r.progress_s(20.0), 20.0)
        r.interrupt()
        self.assertEqual(r.progress_s(25.0), 0.0)
        self.assertIsNone(r.add(29.0, 130, 85))                               # starts again: 29 s is its first second
        self.assertIsNotNone(r.add(60.0, 130, 85))
        self.assertAlmostEqual(r.completed[-1].sbp, 130.0)


class PulseRateTest(unittest.TestCase):
    """The monitor's pulse rate is an optional third number and is compared with the radar."""

    def test_pulse_rate_is_parsed_stored_and_compared(self):
        r = session.parse_reading("128/82/71")
        self.assertEqual((r.sbp, r.dbp, r.pr), (128.0, 82.0, 71.0))
        self.assertIsNone(session.parse_reading("128/82").pr)
        for text in ("128/82/400", "128/82/x", "128/82/71/3"):
            with self.assertRaises(ValueError):
                session.parse_reading(text)
        row = session.row("rec", "S01", "test", "rest", r, session.parse_reading("124/80/69"), SessionTest.GOOD)
        self.assertEqual((row["pr_before"], row["pr_after"], row["pr"], row["hr_minus_pr"]), ("71", "69", "70.0", "-2.0"))
        without = session.row("rec", "S01", "test", "rest", session.parse_reading("128/82"),
                              session.parse_reading("124/80"), SessionTest.GOOD)
        self.assertEqual((without["pr"], without["hr_minus_pr"]), ("", ""))
