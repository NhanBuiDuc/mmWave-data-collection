"""The traceability the dossier claims must be true: requirements <-> tests <-> hazards."""
from __future__ import annotations

from pathlib import Path
import unittest

from radarpipe.regulatory import dossier
from radarpipe.regulatory.hazards import ACCEPTABLE, HAZARDS, OPEN
from radarpipe.regulatory.requirements import BY_ID, REQUIREMENTS

DOCS = Path(__file__).resolve().parents[1] / "docs" / "tfda"


class TraceabilityTest(unittest.TestCase):
    def test_every_requirement_is_verified_by_existing_tests_or_a_protocol(self):
        existing = set(dossier.all_test_ids())
        self.assertEqual(len(BY_ID), len(REQUIREMENTS), "duplicate requirement id")
        for r in REQUIREMENTS:
            self.assertTrue(r.tests or r.protocol, f"{r.id} has no verification")
            missing = [t for t in r.tests if t not in existing]
            self.assertFalse(missing, f"{r.id} names tests that do not exist: {missing}")
            self.assertTrue(r.acceptance, f"{r.id} has no acceptance criterion")

    def test_every_hazard_is_controlled_or_openly_external(self):
        for h in HAZARDS:
            unknown = [c for c in h.controls if c not in BY_ID]
            self.assertFalse(unknown, f"{h.id} names unknown requirements: {unknown}")
            if h.residual == ACCEPTABLE:
                self.assertTrue(h.controls, f"{h.id} is 'acceptable' without a risk control in the software")
            else:
                self.assertEqual(h.residual, OPEN)
                self.assertTrue(h.external, f"{h.id} is open: say which outside evidence closes it")

    def test_every_safety_requirement_controls_a_hazard(self):
        controlling = {c for h in HAZARDS for c in h.controls}
        for r in REQUIREMENTS:
            if r.id.split("-")[1] in ("BP", "SEC") and r.id != "SRS-BP-001":
                self.assertIn(r.id, controlling, f"{r.id} is a safety / security requirement tied to no hazard")

    def test_bench_protocols_are_written_down(self):
        text = (DOCS / "09_verification_validation.md").read_text(encoding="utf-8")
        for r in REQUIREMENTS:
            if r.protocol:
                self.assertIn(r.protocol, text, f"{r.id}: protocol {r.protocol} is not described in document 09")

    def test_the_eleven_tfda_documents_exist(self):
        for name in ("01_level_of_concern.md", "02_software_description.md", "03_hazard_analysis.md",
                     "04_software_requirements.md", "05_architecture.md", "06_software_design.md",
                     "07_traceability.md", "08_development_environment.md", "09_verification_validation.md",
                     "10_revision_history.md", "11_unresolved_anomalies.md"):
            self.assertTrue((DOCS / name).exists(), f"docs/tfda/{name} is missing")


if __name__ == "__main__":
    unittest.main()


class QualityCheckTest(unittest.TestCase):
    """No unused import, no unreferenced code, no duplicated function body in the package."""

    def test_rules_find_what_they_describe(self):
        import tempfile
        from radarpipe.regulatory import quality_check
        body = "    a = x + 1\n    b = a * 2\n    c = b - x\n    d = c ** 2\n    return d\n"
        with tempfile.TemporaryDirectory() as tmp:
            pkg = Path(tmp) / "pkg"
            pkg.mkdir()
            (pkg / "m.py").write_text("import os\nimport json  # quality-ok: kept for plugins\n\n\n"
                                      f"def used(x):\n{body}\n\ndef copy(x):\n{body}\n\n"
                                      "def orphan():\n    return used(1) + copy(2)\n", encoding="utf-8")
            found = quality_check.check_tree(pkg)
        self.assertEqual([(f.rule, bool(f.accepted)) for f in found],
                         [("Q01", False), ("Q01", True), ("Q03", False), ("Q02", False)])

    def test_the_package_has_no_open_finding(self):
        from radarpipe.regulatory import quality_check
        root = Path(__file__).resolve().parents[1]
        open_ = [f for f in quality_check.check_tree(root / "src" / "radarpipe", (root / "scripts", root / "tests"))
                 if not f.accepted]
        self.assertEqual([f"{f.rule} {f.path}:{f.line} {f.text}" for f in open_], [])
