"""The measurement-session plan: steps, plan.csv and the state machine that runs them.

Pure logic, no Qt and no clock of its own: the caller passes the current radar frame number to
every call, so all marks are frame numbers (frame / frame rate = seconds since the first frame)
and a test can run a whole plan with a virtual clock.

A step is one of
    rest / intervention   counts down by itself and moves on (chime 10 s before the end)
    radar                 Space -> 3-2-1 -> the labelled segment -> 5-4-3-2-1 -> next step
    cuff                  Space (START pressed on the Omron) -> Space (numbers shown) -> SYS/DIA/PR typed now,
                          or (`entry_later`) the step ends at the second Space: the numbers are written on
                          paper and typed after the session, and a radar step right after it starts
                          recording by itself CUFF_GUARD_S after that Space
    position              the set-up check: waits until the window reports that the chest is where the
                          radar must see it (distance and direction), then goes on
The radar records in the background all the time; a radar step only labels a segment of it.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
import math
from pathlib import Path

from radarpipe.recorder.protocols import five_min, nine_points

REST, CUFF, RADAR, INTERVENTION, POSITION = "rest", "cuff", "radar", "intervention", "position"
STEP_TYPES = (REST, CUFF, RADAR, INTERVENTION, POSITION)
PLAN_COLUMNS = ("step", "name", "type", "duration_s", "prompt")
BUILTIN_PLANS = ("calib", "step", "rest", "handgrip", "5min", "b1")    # the first one is what the window offers first
PROTOCOLS = {"calib": "wavebp_sbpdbp_v1", "5min": five_min.PROTOCOL,        # meta.json `protocol` of a built-in plan that
             "b1": nine_points.PROTOCOL}                                      # has a name of its own
FIVE_MIN_S = five_min.RADAR_S                  # '5min': Omron, 5 minutes of radar, Omron   (protocols/five_min.py)
B1_RADAR_S = nine_points.RADAR_S               # 'b1': 4 minutes of radar per position       (protocols/nine_points.py)
B1_POINTS = nine_points.POINTS                 # the 9 radar positions of Protocol B1, cm: (X distance, Y offset, + = right)
CUFF_GUARD_S = 5.0                             # entry_later: the radar step after an Omron reading starts this long after
                                               # the Omron showed its numbers (train_RF-BP/make_labels.py CUFF_GUARD_S)
CALIB_GAP_S = 60                               # [OURS] implementation plan A4: C1 and C2 are one minute apart
CALIB_REST_S = 60                              # [OURS] implementation plan section 7: S_cal, the minute of rest right after C2

# phases of the current step
IDLE, RUN, WAIT, COUNT, RECORD, INFLATE, ENTRY, DONE = ("idle", "run", "wait", "count", "record", "inflate",
                                                        "entry", "done")

# an Omron reading outside the hard limits is refused, outside the usual ones it must be confirmed
HARD_BP_MMHG = (30, 280)
HARD_PR_PER_MIN = (30, 220)
USUAL_SBP_MMHG = (80, 200)
USUAL_DBP_MMHG = (45, 120)
USUAL_PR_PER_MIN = (40, 160)


@dataclass(frozen=True)
class Step:
    number: int
    name: str
    type: str
    duration_s: float      # cuff steps: only an estimate (for the plan total and the disk check)
    prompt: str = ""


def protocol(plan: str) -> str:
    """meta.json `protocol` of a session run with the plan of this name: the protocol name of a
    built-in plan that has one, else the plan's own name (a built-in kind or the plan file)."""
    return PROTOCOLS.get(plan, plan)


b1_order = nine_points.order                    # the order of the 9 positions for one participant, drawn with a seed


def b1_point(step: Step) -> str:
    """The position ('P1'..'P9') a b1 radar step records, '' for any other step."""
    return nine_points.point(step)


def builtin_plan(kind: str, names: dict, position: bool = False, order: list[str] | None = None) -> list[Step]:
    """A built-in plan. 'calib' (the default, protocol wavebp_sbpdbp_v1; 17 steps): rest, the two
    calibration readings C1 and C2 at rest a minute apart, a minute of rest right after C2 (S_cal
    of the implementation plan, section 7: train_RF-BP/make_labels.py cuts it into a piece of its
    own), then radar steps and readings in turn around a step test, so that every radar step lies
    between two readings and the first one has C2, not the first reading of the session, before
    it. 'step' is the 14-step plan it replaces as the default (rest, 3 readings, step test, 4
    readings), 'handgrip' the same with a hand-grip instead, 'rest' without any intervention.
    '5min' (protocol omron_radar5min_v1): an Omron reading, FIVE_MIN_S of radar, an Omron reading.
    'b1' (protocol b1_nine_positions_v1, no rest): for each of the 9 positions in `order` (default
    P1..P9, only for showing the plan before a session) an Omron reading, during whose wait the radar is
    put on that position, then B1_RADAR_S of radar; a last Omron reading after the 9th. Never with the
    set-up check: it accepts one distance range, B1 moves the radar on purpose.
    `names` is the strings table (step names and prompts in the chosen language). With `position`
    the plan starts with the set-up check (its 30 s are only an estimate for the plan total)."""
    cuff, radar = (CUFF, 60, names["prompt_cuff"]), (RADAR, 60, names["prompt_radar"])
    if kind == "b1":
        return [Step(i, *row) for i, row in enumerate(nine_points.rows(names, order), 1)]
    rows = [(names["step_rest"], REST, 300, names["prompt_rest"])]
    if kind == "5min":
        rows = five_min.rows(names)
    elif kind == "calib":
        rows += [("Cuff C1", *cuff), (names["step_gap"], REST, CALIB_GAP_S, names["prompt_rest"]), ("Cuff C2", *cuff),
                 (names["step_after_c2"], REST, CALIB_REST_S, names["prompt_rest"]),
                 ("Radar S1", *radar), ("Cuff B1", *cuff), ("Radar S2", *radar), ("Cuff B2", *cuff)]
    else:
        rows += [("Cuff B1", *cuff), ("Radar S1", *radar), ("Cuff B2", *cuff), ("Radar S2", *radar), ("Cuff B3", *cuff)]
    if kind == "rest":
        rows += [("Radar S3", *radar), ("Cuff B4", *cuff)]
    elif kind != "5min":
        rows.append((names["step_grip"], INTERVENTION, 120, names["prompt_grip"]) if kind == "handgrip" else
                    (names["step_step"], INTERVENTION, 180, names["prompt_step"]))
        rows += [("Cuff R1", CUFF, 60, names["prompt_reseat"]), ("Radar S3", *radar), ("Cuff R2", *cuff),
                 ("Radar S4", *radar), ("Cuff R3", *cuff), ("Radar S5", *radar), ("Cuff R4", *cuff)]
    if position:
        rows.insert(0, (names["step_position"], POSITION, 30, names["prompt_position"]))
    return [Step(i, *row) for i, row in enumerate(rows, 1)]


def read_plan(path: Path) -> list[Step]:
    """plan.csv -> steps (renumbered from 1). ValueError names the offending line."""
    steps = []
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        for line, row in enumerate(csv.DictReader(f), 2):
            try:
                step = Step(len(steps) + 1, row["name"].strip(), row["type"].strip(), float(row["duration_s"]),
                            (row.get("prompt") or "").strip())
            except (KeyError, ValueError, AttributeError) as exc:
                raise ValueError(f"{path} line {line}: {exc!r} (columns: {', '.join(PLAN_COLUMNS)})") from None
            if step.type not in STEP_TYPES or step.duration_s <= 0 or not step.name:
                raise ValueError(f"{path} line {line}: type must be one of {STEP_TYPES} and duration_s > 0")
            steps.append(step)
    if not steps:
        raise ValueError(f"{path}: no steps")
    return steps


def write_plan(path: Path, steps: list[Step]) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        out = csv.writer(f)
        out.writerow(PLAN_COLUMNS)
        out.writerows((s.number, s.name, s.type, f"{s.duration_s:g}", s.prompt) for s in steps)


def check_reading(sbp: int, dbp: int, pr: int) -> tuple[str, str]:
    """(hard error, soft warning) as keys of the strings table, '' when there is none."""
    if sbp <= dbp:
        return "err_order", ""
    if not (HARD_BP_MMHG[0] <= dbp and sbp <= HARD_BP_MMHG[1] and HARD_PR_PER_MIN[0] <= pr <= HARD_PR_PER_MIN[1]):
        return "err_range", ""
    usual = (USUAL_SBP_MMHG[0] <= sbp <= USUAL_SBP_MMHG[1] and USUAL_DBP_MMHG[0] <= dbp <= USUAL_DBP_MMHG[1]
             and USUAL_PR_PER_MIN[0] <= pr <= USUAL_PR_PER_MIN[1])
    return "", "" if usual else "warn_unusual"


class PlanRunner:
    """Runs a plan. `sink` receives everything that happens:
        sink.event(type, frame, value, step_number)   a row of events.csv
        sink.step_done(row)                            a row of steps.csv
        sink.reading(row)                              a row of bp_readings.csv (entry_later: without numbers, at
                                                       the second Space; the numbers are typed after the session)
        sink.cue(name)                                 a sound: tick, start, end, chime
    """
    COUNT_IN_S, COUNT_OUT_S, WARN_LEFT_S, REMIND_S = 3.0, 5.0, 10.0, 120.0

    def __init__(self, steps: list[Step], fps: float, sink, entry_later: bool = False):
        self.steps, self.fps, self.sink, self.entry_later = list(steps), float(fps), sink, entry_later
        self.index, self.phase = -1, IDLE
        self.status = [""] * len(self.steps)       # done / skipped / repeated, '' = not finished yet
        self.readings = 0
        self.paused_at: int | None = None
        self._repeat: set[int] = set()
        self._entered = self._t0 = self._remind = self._beeps = 0
        self._cuff: list[int | None] = [None, None]
        self._segment: tuple[int, int] | None = None
        self._count_in = self.COUNT_IN_S           # seconds from the Space (or the Omron's numbers) to record_start

    # ------------------------------------------------------------------ helpers
    @property
    def step(self) -> Step | None:
        return self.steps[self.index] if 0 <= self.index < len(self.steps) else None

    @property
    def condition(self) -> str:
        """Of a reading taken now: 'rest' until the first intervention has been passed, then 'recovery'."""
        return "recovery" if any(s.type == INTERVENTION for s in self.steps[:max(self.index, 0)]) else "rest"

    def _frames(self, seconds: float) -> int:
        return int(round(seconds * self.fps))

    def _event(self, kind: str, frame: int, value: str = "") -> None:
        self.sink.event(kind, int(frame), value, self.step.number if self.step else 0)

    def _enter(self, index: int, frame: int, after_cuff: int | None = None) -> None:
        """Open step `index`. `after_cuff`: the frame at which the Omron showed its numbers when the step
        before was an Omron reading that ended there (entry_later): a radar step then starts by itself,
        recording from CUFF_GUARD_S after that frame."""
        if index >= len(self.steps):
            self.index, self.phase = len(self.steps), DONE
            self._event("plan_end", frame)
            self.sink.cue("end")
            return
        self.index = index
        step = self.steps[index]
        self.status[index] = ""                     # a repeated step is open again
        self._entered = self._t0 = frame
        self._remind = frame + self._frames(self.REMIND_S)
        self._beeps, self._cuff, self._segment = 0, [None, None], None
        self.phase = RUN if step.type in (REST, INTERVENTION) else WAIT
        self._count_in = self.COUNT_IN_S
        self._event("step_start", frame, step.name)
        self.sink.cue("chime")
        if after_cuff is not None and step.type == RADAR:
            self.phase, self._t0, self._beeps, self._count_in = COUNT, after_cuff, 1, CUFF_GUARD_S
            self._event("countdown_start", frame, f"auto {CUFF_GUARD_S:g} s after the Omron")

    def _leave(self, frame: int, status: str) -> None:
        """Close the current step: one row of steps.csv. A radar step that was recorded reports
        the recorded segment, every other step the time it was on screen."""
        step = self.step
        if step is None:
            return
        if self.phase == RECORD:
            self._event("record_end", frame, "aborted")
        start, end = self._segment or (self._entered, frame)
        if status == "done" and self.index in self._repeat:
            status = "repeated"
        self.status[self.index] = status
        self.sink.step_done({"step": step.number, "name": step.name, "type": step.type,
                             "t_start_s": round(start / self.fps, 3), "t_end_s": round(end / self.fps, 3),
                             "frame_start": int(start), "frame_end": int(end), "status": status})

    def _reading_row(self, frame: int, sbp, dbp, pr, note: str) -> None:
        self.readings += 1
        start = self._cuff[0] if self._cuff[0] is not None else frame
        end = self._cuff[1] if self._cuff[1] is not None else frame
        self.sink.reading({"reading_id": self.readings, "step": self.step.number, "name": self.step.name,
                           "t_start_s": round(start / self.fps, 3), "t_end_s": round(end / self.fps, 3),
                           "frame_start": int(start), "frame_end": int(end), "sbp": sbp, "dbp": dbp, "pr": pr,
                           "condition": self.condition, "note": note})

    # ------------------------------------------------------------------ the clock
    def start(self, frame: int) -> None:
        self._event("plan_start", frame)
        self._enter(0, frame)

    def tick(self, frame: int) -> None:
        """Advance timers; call it often (the marks use nominal frame numbers, so the length of a
        recorded segment does not depend on how often)."""
        step = self.step
        if step is None or self.phase in (IDLE, DONE) or self.paused_at is not None:
            return
        elapsed = (frame - self._t0) / self.fps
        if self.phase == RUN:
            left = step.duration_s - elapsed
            if left <= self.WARN_LEFT_S < step.duration_s and not self._beeps:
                self._beeps = 1
                self._event("reminder", frame, f"{self.WARN_LEFT_S:g} s left")
                self.sink.cue("chime")
            if left <= 0:
                self.sink.cue("end")
                self._leave(self._t0 + self._frames(step.duration_s), "done")
                self._enter(self.index + 1, frame)
        elif self.phase == COUNT:
            due = min(int(self._count_in), int(elapsed) + 1)
            if elapsed >= self._count_in:
                self._t0 += self._frames(self._count_in)
                self.phase, self._beeps = RECORD, 0
                self._event("record_start", self._t0, step.name)
                self.sink.cue("start")
            elif due > self._beeps:
                self._beeps = due
                self.sink.cue("tick")
        elif self.phase == RECORD:
            left = step.duration_s - elapsed
            if left <= 0:
                end = self._t0 + self._frames(step.duration_s)
                self._segment, self.phase = (self._t0, end), DONE     # DONE: _leave must not report an abort
                self._event("record_end", end, step.name)
                self.sink.cue("end")
                self._leave(end, "done")
                self._enter(self.index + 1, frame)
            elif left <= self.COUNT_OUT_S:
                due = min(int(self.COUNT_OUT_S), int(self.COUNT_OUT_S - left) + 1)
                if due > self._beeps:
                    if not self._beeps:
                        self._event("countdown_start", frame, "end")
                    self._beeps = due
                    self.sink.cue("tick")
        elif step.type == CUFF and frame >= self._remind:
            self._remind = frame + self._frames(self.REMIND_S)
            self._event("reminder", frame, "Omron not finished" if self.entry_later else "reading not entered")
            self.sink.cue("chime")

    # ------------------------------------------------------------------ the operator
    def space(self, frame: int) -> str:
        """Space = 'do what this step needs'. Returns the phase afterwards."""
        step = self.step
        if step is None or self.paused_at is not None:
            return self.phase
        if step.type == RADAR and self.phase == WAIT:
            self.phase, self._t0, self._beeps = COUNT, frame, 1
            self._event("countdown_start", frame, "start")
            self.sink.cue("tick")
        elif step.type == CUFF and self.phase == WAIT:
            self.phase, self._t0, self._cuff = INFLATE, frame, [frame, None]
            self._event("cuff_start", frame)
        elif step.type == CUFF and self.phase == INFLATE:
            self.phase, self._cuff[1] = ENTRY, frame
            self._event("cuff_end", frame)
            if self.entry_later:                     # the numbers go on paper: the step is done, on at once
                self._reading_row(frame, "", "", "", "to be typed after the session")
                self._leave(frame, "done")
                self._enter(self.index + 1, frame, after_cuff=frame)
        return self.phase

    def position_ok(self, frame: int, text: str = "") -> bool:
        """The set-up check passed (the window watches distance and direction): on to the next step."""
        if self.step is None or self.step.type != POSITION or self.paused_at is not None:
            return False
        self._event("position_ok", frame, text)
        self._leave(frame, "done")
        self._enter(self.index + 1, frame)
        return True

    def save_reading(self, frame: int, sbp: int, dbp: int, pr: int, confirmed: bool = False, note: str = "") -> str:
        """'' when the reading was stored (the plan moves on), otherwise a strings-table key:
        a hard error, or 'warn_unusual' until the same numbers are sent again with confirmed=True."""
        if self.step is None or self.step.type != CUFF or self.phase not in (INFLATE, ENTRY):
            return "err_phase"
        error, unusual = check_reading(sbp, dbp, pr)
        if error or (unusual and not confirmed):
            return error or unusual
        if self._cuff[1] is None:
            self._cuff[1] = frame
            self._event("cuff_end", frame, "at save")
        self._reading_row(frame, sbp, dbp, pr, "; ".join(x for x in ("confirmed unusual" if unusual else "", note) if x))
        self._event("reading", frame, f"{sbp}/{dbp}/{pr}")
        self._leave(frame, "done")
        self._enter(self.index + 1, frame)
        return ""

    def retry(self, frame: int) -> bool:
        """The Omron showed an error: keep the failed attempt as a row without numbers, measure again."""
        if self.step is None or self.step.type != CUFF or self.phase not in (INFLATE, ENTRY):
            return False
        self._reading_row(frame, "", "", "", "failed")
        self._event("cuff_retry", frame)
        self.phase, self._cuff = WAIT, [None, None]
        return True

    def skip(self, frame: int) -> None:
        if self.step is not None:
            self._leave(frame, "skipped")
            self._enter(self.index + 1, frame)

    def back(self, frame: int) -> None:
        """Go to the previous step and run it again (its new row gets status 'repeated')."""
        if self.index <= 0 or self.phase == IDLE:
            return
        if self.step is not None and not self.status[self.index]:
            self._leave(frame, "skipped")
        self._repeat.add(self.index - 1)
        self._enter(self.index - 1, frame)

    def pause(self, frame: int) -> bool:
        """Toggle. The radar keeps recording; refused while a segment is counted in or recorded."""
        if self.phase in (IDLE, DONE, COUNT, RECORD):
            return False
        if self.paused_at is None:
            self.paused_at = frame
            self._event("pause", frame)
        else:
            shift = frame - self.paused_at
            self._t0, self._remind, self.paused_at = self._t0 + shift, self._remind + shift, None
            self._event("resume", frame)
        return True

    def note(self, frame: int, text: str) -> None:
        self._event("note", frame, text)

    def finish(self, frame: int) -> None:
        """End the session. entry_later: an Omron measurement under way (START pressed, the numbers not yet
        marked) is kept as a measurement ending now, so that its numbers can still be typed after the session."""
        if self.entry_later and self.step is not None and self.step.type == CUFF and self.phase == INFLATE                 and self.paused_at is None:
            self._cuff[1] = frame
            self._event("cuff_end", frame, "at session end")
            self._reading_row(frame, "", "", "", "to be typed after the session; numbers not marked, ended with the session")
            self._leave(frame, "done")
        elif self.step is not None and self.phase != IDLE and not self.status[self.index]:
            self._leave(frame, "skipped")
        self._event("session_end", frame)
        self.index, self.phase, self.paused_at = len(self.steps), DONE, None

    # ------------------------------------------------------------------ for the screen
    def view(self, frame: int) -> dict:
        """What the main panel shows now: clock_s (remaining, or elapsed for a cuff step) and the
        countdown digit (0 = none)."""
        step = self.step
        out = {"index": self.index, "total": len(self.steps), "phase": self.phase, "paused": self.paused_at is not None,
               "name": step.name if step else "", "type": step.type if step else "",
               "prompt": step.prompt if step else "", "clock_s": 0.0, "count": 0}
        if step is None:
            return out
        elapsed = ((self.paused_at if self.paused_at is not None else frame) - self._t0) / self.fps
        left = max(0.0, step.duration_s - elapsed)
        if self.phase == RUN:
            out["clock_s"] = left
        elif self.phase == COUNT:
            out["clock_s"], out["count"] = step.duration_s, max(1, math.ceil(self._count_in - elapsed))
        elif self.phase == RECORD:
            out["clock_s"] = left
            out["count"] = max(1, math.ceil(left)) if left <= self.COUNT_OUT_S else 0
        elif self.phase == INFLATE:
            out["clock_s"] = elapsed
        elif self.phase == ENTRY:
            out["clock_s"] = (self._cuff[1] - self._cuff[0]) / self.fps
        elif step.type == RADAR:
            out["clock_s"] = step.duration_s
        return out
