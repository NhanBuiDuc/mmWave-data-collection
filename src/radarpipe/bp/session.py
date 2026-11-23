"""Paired data collection: one radar recording bracketed by two reference (cuff) readings.

The rules of a valid pair, kept apart from the device so they can be tested:
* the reference of a recording is the mean of the reading before and the reading after it
  (sequential method of ISO 81060-2: the test determination lies between two reference ones);
* at rest the pair is rejected when the two readings differ by more than 12 mmHg systolic or
  8 mmHg diastolic (BP was not stable: no single value describes the recording);
* in a state where BP is meant to change (recovery after exercise) the readings are not
  compared with that limit: the reference is interpolated in time at the middle of the
  recording and the difference of the readings is kept as the uncertainty of the label;
* the pair is rejected when the person moved more than slightly, was absent, or more than one
  person was in the beam (the same conditions under which the live view withholds BP);
* the subject is a code, never a name (SRS-SEC-004).
Every attempt, accepted or not, is written to the session sheet with the reason, so excluded
data stay visible (ISO 81060-2 asks for the number and reasons of exclusions).
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
import re

SBP_MAX_DIFF = 12.0
DBP_MAX_DIFF = 8.0
MIN_PRESENCE = 0.9
MAX_EXTRA_PEOPLE = 0.1
STILL_LEVELS = ("STILL", "SLIGHT")
ROLES = ("cal", "test")
CONDITIONS = ("rest", "exercise", "recovery", "other")
STABLE_CONDITIONS = ("rest",)          # states in which the two readings must agree
SUBJECT_CODE = re.compile(r"[A-Za-z]{0,4}\d{1,6}")
COLUMNS = ("time", "recording", "subject", "sbp", "dbp", "role", "condition", "accepted", "reason",
           "sbp_before", "dbp_before", "sbp_after", "dbp_after", "reference_device",
           "range_m", "motion_level", "presence_share", "heart_bpm",
           "time_before", "time_after", "time_mid", "sbp_spread", "dbp_spread", "label", "min_after_stop",
           "model", "model_sbp", "model_dbp", "error_sbp", "error_dbp",
           "pr_before", "pr_after", "pr", "hr_minus_pr")


@dataclass(frozen=True)
class Reading:
    sbp: float
    dbp: float
    time: datetime | None = None       # when the reading was finished
    pr: float | None = None            # pulse rate shown by the monitor (/min): a free heart-rate reference


def parse_reading(text: str) -> Reading:
    """'128/82' or '128/82/71' (SBP/DBP/pulse rate) -> Reading. ValueError with a usable message
    otherwise."""
    parts = text.strip().replace(" ", "").split("/")
    try:
        numbers = [float(p) for p in parts]
    except ValueError:
        numbers = []
    if len(numbers) not in (2, 3):
        raise ValueError(f"{text!r}: write SBP/DBP or SBP/DBP/PR, e.g. 128/82/71")
    sbp, dbp = numbers[:2]
    if not 30 <= dbp < sbp <= 280:
        raise ValueError(f"{text!r}: expected SBP > DBP in mmHg, e.g. 128/82")
    if len(numbers) == 3 and not 30 <= numbers[2] <= 220:
        raise ValueError(f"{text!r}: pulse rate {numbers[2]:g} /min is outside 30-220")
    return Reading(sbp, dbp, pr=numbers[2] if len(numbers) == 3 else None)


def check_subject(code: str) -> str:
    """A subject code such as S012 or 7 (letters then digits); names are refused."""
    if not SUBJECT_CODE.fullmatch(code):
        raise ValueError(f"subject {code!r}: use a code such as S012, never a name")
    return code


def reference(before: Reading, after: Reading, condition: str = "rest",
              mid: datetime | None = None) -> tuple[Reading, str, str]:
    """(reference, reason, kind of label). At rest: the mean, refused when the readings disagree.
    In a changing state: the value interpolated at `mid` (the middle of the recording) between
    the times of the two readings, never refused for their difference; the mean when a time
    is missing."""
    weight, kind = 0.5, "mean"
    if condition not in STABLE_CONDITIONS and mid and before.time and after.time and after.time > before.time:
        weight = min(1.0, max(0.0, (mid - before.time) / (after.time - before.time)))
        kind = "interpolated"
    value = Reading(before.sbp + weight * (after.sbp - before.sbp), before.dbp + weight * (after.dbp - before.dbp))
    ds, dd = abs(before.sbp - after.sbp), abs(before.dbp - after.dbp)
    if condition in STABLE_CONDITIONS and (ds > SBP_MAX_DIFF or dd > DBP_MAX_DIFF):
        return value, (f"reference unstable: readings differ by {ds:.0f}/{dd:.0f} mmHg "
                       f"(limit {SBP_MAX_DIFF:.0f}/{DBP_MAX_DIFF:.0f})"), kind
    return value, "", kind


def recording_problem(summary: dict, complete: bool = True) -> str:
    """Why a recording cannot be paired with a reference ('' when it can). `summary` is
    live.offline.summarise(recording)."""
    if not complete:
        return "recording incomplete (frames or bytes missing)"
    if summary.get("presence_share", 0.0) < MIN_PRESENCE:
        return f"person detected in only {summary.get('presence_share', 0.0):.0%} of the recording"
    if summary.get("extra_people_share", 0.0) > MAX_EXTRA_PEOPLE:
        return "more than one person in the beam"
    if summary.get("motion_level") not in STILL_LEVELS:
        return f"movement {summary.get('motion_level')}: the person must sit still"
    return ""


def row(recording: str, subject: str, role: str, condition: str, before: Reading, after: Reading,
        summary: dict, complete: bool = True, device: str = "", mid: datetime | None = None,
        exercise_stop: datetime | None = None, estimate: dict | None = None) -> dict:
    """One session-sheet row; `accepted` is yes only when reference and recording are both valid.
    `mid` is the middle of the radar recording, `exercise_stop` the end of the exercise.
    `estimate` = {"model", "sbp", "dbp"} is what the BP model said for this recording on its own
    (no reference reading used); its error against the reference is stored beside it."""
    if role not in ROLES or condition not in CONDITIONS:
        raise ValueError(f"role must be one of {ROLES}, condition one of {CONDITIONS}")
    mean, unstable, kind = reference(before, after, condition, mid)
    stamp = lambda t: t.isoformat(timespec="seconds") if t else ""
    rates = [r.pr for r in (before, after) if r.pr is not None]
    pr = sum(rates) / len(rates) if rates else None
    radar_hr = summary.get("heart_bpm")
    reason = recording_problem(summary, complete) or unstable
    return {"time": datetime.now().isoformat(timespec="seconds"), "recording": recording,
            "subject": check_subject(subject), "sbp": f"{mean.sbp:.1f}", "dbp": f"{mean.dbp:.1f}",
            "role": role, "condition": condition, "accepted": "no" if reason else "yes", "reason": reason,
            "sbp_before": f"{before.sbp:g}", "dbp_before": f"{before.dbp:g}",
            "sbp_after": f"{after.sbp:g}", "dbp_after": f"{after.dbp:g}", "reference_device": device,
            "range_m": f"{summary['range_m']:.2f}" if "range_m" in summary else "",
            "motion_level": summary.get("motion_level", ""),
            "presence_share": f"{summary.get('presence_share', 0.0):.2f}",
            "heart_bpm": f"{summary['heart_bpm']:.0f}" if summary.get("heart_bpm") else "",
            "time_before": stamp(before.time), "time_after": stamp(after.time), "time_mid": stamp(mid),
            "sbp_spread": f"{abs(before.sbp - after.sbp):g}", "dbp_spread": f"{abs(before.dbp - after.dbp):g}",
            "label": kind,
            "min_after_stop": f"{(mid - exercise_stop) / timedelta(minutes=1):.1f}" if mid and exercise_stop else "",
            "model": estimate["model"] if estimate else "",
            "model_sbp": f"{estimate['sbp']:.1f}" if estimate else "",
            "model_dbp": f"{estimate['dbp']:.1f}" if estimate else "",
            "error_sbp": f"{estimate['sbp'] - mean.sbp:+.1f}" if estimate else "",
            "error_dbp": f"{estimate['dbp'] - mean.dbp:+.1f}" if estimate else "",
            "pr_before": f"{before.pr:g}" if before.pr is not None else "",
            "pr_after": f"{after.pr:g}" if after.pr is not None else "",
            "pr": f"{pr:.1f}" if pr is not None else "",
            "hr_minus_pr": f"{radar_hr - pr:+.1f}" if pr is not None and radar_hr else ""}


def append(sheet: Path, entry: dict) -> None:
    """Add a row to the session sheet (created with its header when missing)."""
    sheet = Path(sheet)
    sheet.parent.mkdir(parents=True, exist_ok=True)
    new = not sheet.exists()
    if not new:
        with sheet.open(newline="", encoding="utf-8-sig") as f:
            if tuple(next(csv.reader(f), ())) != COLUMNS:
                raise ValueError(f"{sheet} has the columns of another radarpipe version: start a new sheet")
    with sheet.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if new:
            writer.writeheader()
        writer.writerow(entry)


def accepted(sheet: Path) -> list[dict]:
    """The accepted rows of a session sheet: what `bp-eval` and model training may use."""
    with Path(sheet).open(newline="", encoding="utf-8-sig") as f:
        return [r for r in csv.DictReader(f) if r.get("accepted") == "yes"]


def progress(sheet: Path) -> dict:
    """Counts for the operator: subjects, accepted / rejected pairs, pairs per condition."""
    with Path(sheet).open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    good = [r for r in rows if r["accepted"] == "yes"]
    return {"subjects": len({r["subject"] for r in good}), "accepted": len(good), "rejected": len(rows) - len(good),
            "by_condition": {c: sum(r["condition"] == c for r in good) for c in CONDITIONS}}


def model_error(sheet: Path) -> dict:
    """Error of the BP model on the accepted pairs that have an estimate (estimate - reference,
    mmHg): per target the mean error, its standard deviation and the mean absolute error; the
    mean absolute error of "always say the mean of these references" (what a model without skill
    achieves); and the range of the references and of the estimates (a model that follows the
    person's BP spreads like the references do)."""
    import numpy as np
    rows = [r for r in accepted(sheet) if r.get("model_sbp")]
    out = {"pairs": len(rows), "subjects": len({r["subject"] for r in rows})}
    for target in ("sbp", "dbp"):
        if not rows:
            break
        ref = np.array([float(r[target]) for r in rows])
        est = np.array([float(r[f"model_{target}"]) for r in rows])
        err = est - ref
        out[target] = {"mean_error": float(err.mean()), "sd": float(err.std(ddof=1)) if len(err) > 1 else float("nan"),
                       "mae": float(np.abs(err).mean()), "mae_constant": float(np.abs(ref - ref.mean()).mean()),
                       "reference_range": [float(ref.min()), float(ref.max())],
                       "estimate_range": [float(est.min()), float(est.max())]}
    return out
