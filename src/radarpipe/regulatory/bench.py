"""Bench verification of the detection functions against operator-measured truth.

The unit tests prove the algorithms on simulated signals. A registration dossier also needs the
performance of the real device: this module scores recordings against what an operator
measured with a tape measure, a protractor and a reference pulse / breathing counter.

Bench sheet (CSV, one row per recording; empty cells = not assessed):

    recording,present,true_range_m,true_azimuth_deg,true_movement,ref_heart_bpm,ref_breath_bpm
    recordings/20261002_101500,1,0.50,0,still,64,14
    recordings/20261002_101800,0,,,,,

Acceptance limits (ACCEPT) are the design targets of the requirements they verify; a limit that
is changed must be changed in the SRS too.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

ACCEPT = {
    "presence": ("SRS-DET-001", "present: detected in >= 90 % of updates; absent: in <= 5 %"),
    "range": ("SRS-DET-004", "|nearest surface - true| <= 0.05 m"),
    "azimuth": ("SRS-DET-006", "|azimuth - true| <= 10 deg"),
    "movement": ("SRS-DET-007", "level equals the instructed one"),
    "heart": ("SRS-VIT-001", "|heart rate - reference| <= 5 /min"),
    "breath": ("SRS-VIT-001", "|breathing rate - reference| <= 3 /min"),
}
LIMITS = {"present_share": 0.90, "absent_share": 0.05, "range_m": 0.05, "azimuth_deg": 10.0, "heart_bpm": 5.0,
          "breath_bpm": 3.0}


@dataclass(frozen=True)
class Check:
    recording: str
    item: str                 # key of ACCEPT
    truth: str
    measured: str
    passed: bool


def _num(text: str | None) -> float | None:
    return float(text) if text not in (None, "") else None


def read_sheet(path: Path) -> list[dict]:
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        return [{k.strip(): (v or "").strip() for k, v in row.items()} for row in csv.DictReader(f)]


def score(row: dict, summary: dict) -> list[Check]:
    """Checks of one bench row against `live.offline.summarise` of its recording."""
    name, out = Path(row["recording"]).name, []
    present = row.get("present", "") not in ("0", "", "no", "false")
    share = summary["presence_share"]
    out.append(Check(name, "presence", "present" if present else "absent", f"{share:.0%} of updates",
                     share >= LIMITS["present_share"] if present else share <= LIMITS["absent_share"]))
    if not present or "nearest_m" not in summary:
        return out
    for item, key, truth_key, unit in (("range", "nearest_m", "true_range_m", "m"),
                                       ("azimuth", "azimuth_deg", "true_azimuth_deg", "deg"),
                                       ("heart", "heart_bpm", "ref_heart_bpm", "/min"),
                                       ("breath", "breath_bpm", "ref_breath_bpm", "/min")):
        truth = _num(row.get(truth_key))
        if truth is None or key not in summary:
            continue
        limit = LIMITS[{"nearest_m": "range_m"}.get(key, key)]
        out.append(Check(name, item, f"{truth:g} {unit}", f"{summary[key]:.2f} {unit}",
                         abs(summary[key] - truth) <= limit))
    if row.get("true_movement"):
        out.append(Check(name, "movement", row["true_movement"], f"{summary['motion_level']} "
                         f"({summary['motion_mm_s']:.0f} mm/s)", summary["motion_level"] == row["true_movement"]))
    return out


def run(sheet: Path, log=print) -> list[Check]:
    from radarpipe.io.recording import Recording
    from radarpipe.live.offline import summarise
    checks = []
    for row in read_sheet(sheet):
        log(f"{row['recording']} ...")
        checks += score(row, summarise(Recording.load(row["recording"])))
    return checks


def report(checks: list[Check]) -> str:
    lines = ["| Recording | Item | Requirement | Truth | Measured | Result |", "|---|---|---|---|---|---|"]
    for c in checks:
        lines.append(f"| {c.recording} | {c.item} | {ACCEPT[c.item][0]} | {c.truth} | {c.measured} | "
                     f"{'PASS' if c.passed else 'FAIL'} |")
    passed = sum(c.passed for c in checks)
    lines += ["", f"{passed} of {len(checks)} checks passed.", "", "Acceptance limits:"]
    lines += [f"- {item} ({req}): {text}" for item, (req, text) in ACCEPT.items()]
    return "\n".join(lines)
