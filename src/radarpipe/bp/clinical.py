"""Clinical-investigation protocol check: is a data set fit for an ISO 81060-2 accuracy claim?

Accuracy criteria (bp/evaluate.py) mean nothing on a data set that does not meet the standard's
population requirements. ISO 81060-2:2018 (+ Amd 1:2020), general population, as confirmed
against published validation studies that state the protocol:

    subjects            >= 85, each with 3 valid paired determinations -> >= 255 pairs
    sex                 >= 30 % male and >= 30 % female
    systolic reference  >= 5 % of readings <= 100, >= 5 % >= 160, >= 20 % >= 140 mmHg
    diastolic reference >= 5 % of readings <= 60,  >= 5 % >= 100, >= 20 % >= 85 mmHg

The reference must be dual-observer auscultation (or a validated device where the protocol
allows it); that cannot be checked from the numbers and is reported as a reminder. A cuffless
or continuous device additionally needs tests with BP change and over time (ISO 81060-3,
IEEE 1708a, ESH 2023): `change_coverage` reports how much of the set moved from calibration.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MIN_SUBJECTS, PAIRS_PER_SUBJECT, MIN_SEX_SHARE = 85, 3, 0.30
SBP_RULES = (("<= 100", lambda v: v <= 100, 0.05), (">= 160", lambda v: v >= 160, 0.05), (">= 140", lambda v: v >= 140, 0.20))
DBP_RULES = (("<= 60", lambda v: v <= 60, 0.05), (">= 100", lambda v: v >= 100, 0.05), (">= 85", lambda v: v >= 85, 0.20))


@dataclass(frozen=True)
class Finding:
    requirement: str
    observed: str
    passed: bool


def check_iso_81060_2(subjects, sexes, sbp_ref, dbp_ref) -> list[Finding]:
    """One entry per paired determination: subject code, sex ('m' / 'f'), reference SBP and DBP.
    Returns the findings in the order of the standard; all must pass before criteria 1 and 2
    of bp/evaluate.py may be reported as an ISO 81060-2 result."""
    subjects, sexes = np.asarray(subjects), np.array([str(s).lower()[:1] for s in sexes])
    sbp, dbp = np.asarray(sbp_ref, float), np.asarray(dbp_ref, float)
    people = np.unique(subjects)
    per_subject = np.array([np.sum(subjects == s) for s in people])
    sex_of = np.array([sexes[subjects == s][0] for s in people])
    out = [
        Finding(f">= {MIN_SUBJECTS} subjects", f"{len(people)}", len(people) >= MIN_SUBJECTS),
        Finding(f">= {MIN_SUBJECTS * PAIRS_PER_SUBJECT} paired determinations", f"{len(sbp)}",
                len(sbp) >= MIN_SUBJECTS * PAIRS_PER_SUBJECT),
        Finding(f"{PAIRS_PER_SUBJECT} valid pairs per subject",
                f"{int(np.sum(per_subject >= PAIRS_PER_SUBJECT))} of {len(people)} subjects",
                bool(len(people)) and bool(np.all(per_subject >= PAIRS_PER_SUBJECT))),
    ]
    for label, code in (("male", "m"), ("female", "f")):
        share = float(np.mean(sex_of == code)) if len(people) else 0.0
        out.append(Finding(f">= {MIN_SEX_SHARE:.0%} {label}", f"{share:.0%}", share >= MIN_SEX_SHARE))
    for name, values, rules in (("systolic", sbp, SBP_RULES), ("diastolic", dbp, DBP_RULES)):
        for text, test, minimum in rules:
            share = float(np.mean(test(values))) if len(values) else 0.0
            out.append(Finding(f">= {minimum:.0%} of {name} reference readings {text} mmHg", f"{share:.1%}",
                               share >= minimum))
    return out


def change_coverage(reference, calibration, threshold: float = 10.0) -> float:
    """Share of readings whose reference moved >= `threshold` mmHg from the subject's calibration
    value: a cuffless device validated only on readings near its calibration proves nothing."""
    ref, cal = np.asarray(reference, float), np.asarray(calibration, float)
    ok = np.isfinite(ref) & np.isfinite(cal)
    return float(np.mean(np.abs(ref[ok] - cal[ok]) >= threshold)) if ok.any() else 0.0


def report(findings: list[Finding]) -> str:
    lines = [f"  [{'PASS' if f.passed else 'FAIL'}] {f.requirement}: {f.observed}" for f in findings]
    verdict = "meets" if all(f.passed for f in findings) else "does NOT meet"
    return "\n".join(lines + [f"The data set {verdict} the ISO 81060-2 population requirements "
                              "(reference method and observer agreement must be documented separately)."])
