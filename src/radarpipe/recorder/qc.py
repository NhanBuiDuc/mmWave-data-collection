"""Live QC of the radar steps (implementation plan A6).

Right after a radar step has been recorded to its end a worker thread reads the frames of that
step from the session file and checks them; the window shows PASS or FAIL while the next step
runs, and qc_segments.csv keeps one row per recording of a radar step (a step that is recorded
again keeps the row of every run, the newest last). The numbers and the four checks are those
of `radarpipe.bp.prepare.step_qc`, the function `radarpipe bp prepare` uses on the same frames
later, so the two cannot disagree:
    frames      the planned number of frames, lost ones within what a segment may lose
    chest_bin   the chest bin (most mean power in 0.30-0.70 m) within one bin of the typed distance
    adc         no ADC word at an int16 limit
    hr          the radar heart rate within 5 /min of the Omron pulse of the reading before the step
                and of the reading after it (done again when that reading is saved)
A check that cannot be decided (no distance typed, no reading next to the step, a step shorter
than the heart-rate estimator needs) stays empty and does not fail the step.

A failed step is kept as it is: nothing is deleted or relabelled, the operator decides whether to
record another one. No blood pressure is computed or shown; the Omron pulse rate is the only
Omron number used.

The check must not disturb the capture: it reads the file in chunks of 32 MiB and sleeps
`throttle_s` after each, one step at a time, and whatever fails in it ends as a row
"qc error: ...", never in the recording. Measured on 2026-10-08 with made frames of wave_bp.cfg
(a 60 s step = 12 000 frames = 590 MB, the file still in the system's cache): 4 to 5 s of one
processor core, and with 0.5 s after each of the 18 chunks the answer came 14.5 s after the step.
Whether this costs UDP packets on the recording PC has not been measured (no radar was connected
when it was written): `radarpipe recorder --no-live-qc` switches it off.

No Qt here: a worker hands its answer to a callable (the window's inbox).
"""
from __future__ import annotations

from dataclasses import dataclass
import itertools
from pathlib import Path
import threading
import time

from radarpipe.io.recording import ADC_FILE
from radarpipe.recorder.plan import INTERVENTION
from radarpipe.recorder.store import QC_COLUMNS, QC_SESSION_COLUMNS

THROTTLE_S = 0.5             # [OURS] pause after every chunk the check reads: disk and processor go to the capture
ON_DISK_WAIT_S = 10.0        # [OURS] how long a worker waits for the step's last frames (the store flushes once a second)
POLL_S = 0.1
PENDING, ERROR = "pending", "qc error"       # `reasons` of a row whose check has not ended / did not work
CHECK_COLUMNS = {"frames": "qc_frames", "chest_bin": "qc_chest_bin", "adc": "qc_adc", "hr": "qc_hr"}
_runs = itertools.count(1)                   # every check that is started gets its own number


@dataclass
class StepCheck:
    """One radar step as the live QC knows it."""
    step: int
    name: str
    frame_start: int
    frame_end: int                   # the first frame after the step
    run: int                         # which recording of the step this is: an answer goes to the row of its own run
    pr_before: float | None = None   # Omron pulse of the reading before / after the step
    pr_after: float | None = None
    result: dict | None = None       # what step_qc found, its heart-rate check done for both pulse rates
    error: str = ""                  # why there is no result


def with_pulses(result: dict, pr_before, pr_after) -> dict:
    """A result of `prepare.step_qc` with the heart-rate check and the verdict done for these Omron
    pulse rates: the reading after a radar step is saved after its frames were checked. The rule is
    prepare's own (`qc_checks`, `qc_verdict`), fed with the numbers the check found."""
    from radarpipe.bp import prepare
    edge = prepare.EDGE in result["reasons"]
    rate = float("nan") if result["hr_bpm"] is None else result["hr_bpm"]
    found = prepare.Stretch(prof=None, lost=None, frames_ok=result["checks"]["frames"], saturated=result["saturated"],
                            adc_peak=result["adc_peak"], k=result["chest_bin"], edge=edge, block_bins=None, hr_bpm=rate,
                            stored=0, meta={})
    checks = prepare.qc_checks(found, result["laser_bin"], pr_before, pr_after)
    qc_pass, reasons = prepare.qc_verdict(checks, edge)
    return {**result, "checks": checks, "qc_pass": qc_pass, "reasons": reasons}


def _cell(value):
    """A value as it stands in the table: empty for None, 1 / 0 for a check."""
    return "" if value is None else int(value) if isinstance(value, bool) else value


def as_row(check: StepCheck, laser_m: float | None, session: dict | None = None) -> dict:
    """The row of qc_segments.csv (every one of `store.QC_COLUMNS`) of one recording of a radar
    step. Until its check has ended the numbers are empty and `reasons` says "pending"; when it did
    not work, "qc error: ...". `session`: the meta.json of the session, of which the row repeats
    config_sha256 and calib_id (empty when it has none)."""
    ids = {key: _cell((session or {}).get(key)) for key in QC_SESSION_COLUMNS}
    out = {**dict.fromkeys(QC_COLUMNS, ""), **ids, "step": check.step, "name": check.name,
           "frame_start": check.frame_start, "frame_end": check.frame_end, "laser_m": _cell(laser_m),
           "pr_before": _cell(check.pr_before), "pr_after": _cell(check.pr_after), "reasons": check.error or PENDING}
    found = check.result
    if found is not None:
        rate = found["hr_bpm"]
        out.update(frames=found["frames"], frames_expected=found["frames_expected"], lost_frames=found["lost_frames"],
                   chest_bin=found["chest_bin"], chest_m=round(found["chest_m"], 4), adc_at_limit=found["saturated"],
                   adc_peak=found["adc_peak"], hr_bpm=_cell(None if rate is None else round(rate, 1)),
                   qc_pass=_cell(bool(found["qc_pass"])), reasons=", ".join(found["reasons"]))
        out.update({column: _cell(found["checks"][name]) for name, column in CHECK_COLUMNS.items()})
    return out


def verdict(row: dict) -> str:
    """"pass", "fail", "error" or "pending" of a row (as made by `as_row` or read back from the file)."""
    if row.get("qc_pass") in (0, 1):
        return "pass" if row["qc_pass"] else "fail"
    return "error" if str(row.get("reasons", "")).startswith(ERROR) else "pending"


def _shown(row: dict, key: str, form: str = "{}") -> str:
    value = row.get(key, "")
    if value == "" or value is None:
        return "--"
    return form.format(value) if isinstance(value, (int, float)) else str(value)


def line(row: dict, t: dict) -> str:
    """One line of text for a row: PASS, or FAIL with the failed checks, and the numbers. `t` is
    the strings table."""
    state, name = verdict(row), row.get("name", "")
    if state == "pending":
        return t["qc_pending"].format(name=name)
    if state == "error":
        return t["qc_error"].format(name=name, why=row.get("reasons", ""))
    numbers = t["qc_numbers"].format(
        frames=_shown(row, "frames"), expected=_shown(row, "frames_expected"), lost=_shown(row, "lost_frames"),
        chest=_shown(row, "chest_m", "{:.2f} m"), laser=_shown(row, "laser_m", "{:.2f} m"), peak=_shown(row, "adc_peak"),
        limit=_shown(row, "adc_at_limit"), hr=_shown(row, "hr_bpm", "{:.0f}"), before=_shown(row, "pr_before", "{:g}"),
        after=_shown(row, "pr_after", "{:g}"))
    word = t["qc_pass"] if state == "pass" else f"{t['qc_fail']} ({row.get('reasons', '')})"
    return t["qc_line"].format(name=name, verdict=word, numbers=numbers)


def mark(row: dict, t: dict) -> str:
    """What the plan list writes beside the step: PASS, FAIL with the failed checks, or that there
    is no verdict (yet)."""
    return {"pass": t["qc_pass"], "fail": f"{t['qc_fail']} {row.get('reasons', '')}", "error": "QC ?",
            "pending": "QC …"}[verdict(row)]


def wait_on_disk(path: Path, size: int, timeout_s: float) -> bool:
    """Wait until the file holds at least `size` bytes (the store writes through a buffer); False
    when it does not within `timeout_s`."""
    deadline = time.monotonic() + timeout_s
    while path.stat().st_size < size:
        if time.monotonic() >= deadline:
            return False
        time.sleep(POLL_S)
    return True


class LiveQC:
    """The QC of the radar steps of one running session (`store`: its SessionStore, `steps`: its
    plan, `laser_m`: the typed chest distance or None). Every method is called from one thread, the
    window's; only `_work` runs in the worker threads, and it answers through
    `report(step, run, outcome)`, outcome = the dict of `step_qc` or the text of what went wrong.
    The window passes that answer on to `result`."""

    def __init__(self, store, steps: list, laser_m: float | None, report, throttle_s: float = THROTTLE_S,
                 wait_s: float = ON_DISK_WAIT_S):
        self.store, self.steps, self.laser_m, self.report = store, list(steps), laser_m, report
        self.throttle_s, self.wait_s = throttle_s, wait_s
        self.runs: list[StepCheck] = []                  # every recording of a radar step, in the order they ended
        self.latest: StepCheck | None = None             # the radar step that ended last
        self.failed = ""                                 # why qc_segments.csv could not be written; '' when it was
        self._pulse: tuple[int, float] | None = None     # (step number, pulse) of the newest Omron reading
        self._open: StepCheck | None = None              # the radar step that waits for the reading after it
        self._turn = threading.Lock()                    # one check at a time

    @property
    def checks(self) -> dict[int, StepCheck]:
        """Step number -> the newest recording of that step."""
        return {check.step: check for check in self.runs}

    def _exercise_between(self, first: int, last: int) -> bool:
        """Whether an exercise step lies between two plan steps: a pulse taken on the other side of
        it says nothing about the heart rate of the radar step."""
        low, high = sorted((first, last))
        return any(step.type == INTERVENTION for step in self.steps[low:high - 1])

    def _planned(self, step: int) -> int | None:
        """Frames the plan gives this step (as the plan runner counts them)."""
        return int(round(self.steps[step - 1].duration_s * self.store.fps)) if 0 < step <= len(self.steps) else None

    def step_done(self, done: dict) -> None:
        """A radar step has been recorded to its end (`done`: its row of steps.csv): note it and
        check its frames in a worker thread. A step that is recorded again gets a row of its own and
        the earlier run keeps its row, as the plan keeps a segment that did not pass."""
        check = StepCheck(int(done["step"]), done["name"], int(done["frame_start"]), int(done["frame_end"]), next(_runs))
        if self._pulse is not None and not self._exercise_between(self._pulse[0], check.step):
            check.pr_before = self._pulse[1]
        self.runs.append(check)
        self.latest = self._open = check
        self.write()
        threading.Thread(target=self._work, args=(check,), daemon=True, name=f"qc {check.name}").start()

    def _work(self, check: StepCheck) -> None:
        """Worker thread: wait for the step's frames, check them, answer. Whatever goes wrong here
        must not reach the recording, so every exception becomes the answer."""
        try:
            from radarpipe.bp.prepare import step_qc
            with self._turn:
                if not wait_on_disk(self.store.path / ADC_FILE, check.frame_end * self.store.bpf, self.wait_s):
                    raise TimeoutError(f"the last frames of the step were not in {ADC_FILE} after {self.wait_s:g} s")
                outcome = step_qc(self.store.path, check.frame_start, check.frame_end, self.laser_m, check.pr_before,
                                  meta=self.store.loss_lists(), throttle=self.throttle_s,
                                  frames_planned=self._planned(check.step))
        except Exception as exc:
            outcome = f"{type(exc).__name__}: {exc}"
        self.report(check.step, check.run, outcome)

    def _settle(self, check: StepCheck) -> None:
        """The heart-rate check and the verdict of a checked step for the pulse rates known now."""
        try:
            check.result = with_pulses(check.result, check.pr_before, check.pr_after)
        except Exception as exc:                         # a result this code cannot read: say so, do not stop
            check.result, check.error = None, f"{ERROR}: {type(exc).__name__}: {exc}"

    def result(self, step: int, run: int, outcome) -> bool:
        """The answer of a worker, put in the row of the run it was asked for (also when the step
        has been recorded again since). False when no run of this step has that number."""
        check = next((c for c in self.runs if c.step == step and c.run == run), None)
        if check is None:
            return False
        if isinstance(outcome, dict):
            check.result = outcome
            self._settle(check)
        else:
            check.error = f"{ERROR}: {outcome}"
        self.write()
        return True

    def reading(self, step: int, pulse: float) -> None:
        """An Omron reading with this pulse rate was saved in plan step `step`: it is the reading
        after the radar step that ended last and the reading before the next one, each unless an
        exercise lies between."""
        self._pulse = (int(step), float(pulse))
        check, self._open = self._open, None
        if check is None or self._exercise_between(check.step, step):
            return
        check.pr_after = float(pulse)
        if check.result is not None:
            self._settle(check)
        self.write()

    def pulses(self, readings: list[dict]) -> None:
        """The Omron numbers were typed after the session (rows of bp_readings.csv): every radar step
        gets the pulse of the last reading with numbers before it and of the first one after it, each
        unless an exercise lies between, and its verdict again."""
        typed = sorted((int(r["step"]), float(r["pr"])) for r in readings if r.get("pr") not in ("", None))
        for check in self.runs:
            before = [p for p in typed if p[0] < check.step and not self._exercise_between(p[0], check.step)]
            after = [p for p in typed if p[0] > check.step and not self._exercise_between(check.step, p[0])]
            check.pr_before = before[-1][1] if before else None
            check.pr_after = after[0][1] if after else None
            if check.result is not None:
                self._settle(check)
        self.write()

    def rows(self) -> list[dict]:
        """The table as it stands: in the order of the plan, the runs of one step in the order they
        were recorded."""
        order = sorted(self.runs, key=lambda check: (check.step, check.run))
        return [as_row(check, self.laser_m, self.store.meta) for check in order]

    def latest_row(self) -> dict | None:
        """The row of the radar step that ended last."""
        return None if self.latest is None else as_row(self.latest, self.laser_m, self.store.meta)

    def write(self) -> None:
        """Rewrite qc_segments.csv. When that fails the rows stay in memory and `failed` says why."""
        try:
            self.store.write_qc(self.rows())
            self.failed = ""
        except OSError as exc:
            self.failed = str(exc)
