"""The session folder: what the Recorder writes and how to read it back.

    adc_data.bin      raw ADC of the whole session; frame k starts at byte k * bytes_per_frame
    config_used.cfg   the commands sent to the radar   } these three make the folder an ordinary
    meta.json         capture statistics                } radarpipe recording (process, live --replay)
    config_file.cfg   the cfg file as it was given, byte for byte (sha256 = meta.json file_sha256);
                      only when the program that records passes it
    frame_times.f64   PC time (float64 seconds since 1970) of every frame when the writer stored it, 0 where none
                      arrived (time.time(): steps of 15.6 ms on Windows; kept for older readers)
    frame_clock.csv   frame, pc_perf_s, missing_bytes: the PC clock at which the first packet of every frame arrived
                      (radarpipe.timebase, as the Data Recorder writes it; meta.json frame_clock holds the fit).
                      This is the clock the Polar H10 packets are stamped with
    h10/              with a Polar H10: its packets and the reference tables on the radar's time axis (radarpipe.h10.sync)
    session.json      who / how: subject, distance, posture, Omron model, notes
    plan.csv          the plan that was run
    steps.csv         one row per finished step, in radar frames and seconds
    events.csv        every mark: cuff_start, cuff_end, record_start, note, warning, bin_change ...
    bp_readings.csv   the Omron readings with the radar frames of cuff start / end (the two Space presses);
                      screen_hidden: 1 = the person could not see the Omron display, 0 = could; entered:
                      when the numbers were typed after the session (the Recorder's default: written on
                      paper, a row without numbers at the second Space, filled in later by
                      `SessionStore.fill_readings` or the review program)
    qc_segments.csv   one row per recording of a radar step (a repeated step has one row per run, the
                      newest last): the check made right after it (recorder.qc), with the config_sha256
                      and calib_id of the session; only when the live QC ran

meta.json names what the session was recorded with (implementation plan A5): config_sha256 (the
commands), config_file and file_sha256 (the cfg file as given), calib_file and calib_id (the phase
calibration, null when there is none), subject_id, protocol, distance_m (typed), cuff_arm,
screen_hidden, recorder_version. The window adds them through `extra`; the store itself writes
config_sha256 and recorder_version.

Time base: the radar frame number. t_s = frame / frame rate; the PC time is stored beside it.
Raw data are never rewritten. Tables are appended and synced row by row, the ADC file is flushed
every second and meta.json and qc_segments.csv are replaced atomically, so a killed program loses
at most the last second of radar data and no Omron reading.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import threading

import numpy as np

from radarpipe import __version__, labeling
from radarpipe.config import RadarConfig
from radarpipe.io.recording import ADC_FILE, CFG_FILE, META_FILE, Recording
from radarpipe.recorder.plan import Step, read_plan, write_plan
from radarpipe.timebase import FrameClockLog

FRAME_TIMES_FILE, SESSION_FILE, PLAN_FILE = "frame_times.f64", "session.json", "plan.csv"
STEPS_FILE, EVENTS_FILE, READINGS_FILE = "steps.csv", "events.csv", "bp_readings.csv"
TABLES = {
    STEPS_FILE: ("step", "name", "type", "t_start_s", "t_end_s", "frame_start", "frame_end", "status"),
    EVENTS_FILE: ("t_s", "frame", "pc_time", "step", "type", "value"),
    READINGS_FILE: ("reading_id", "step", "name", "t_start_s", "t_end_s", "frame_start", "frame_end",
                    "sbp", "dbp", "pr", "condition", "note", "screen_hidden", "entered"),
}
CFG_COPY_FILE = "config_file.cfg"
QC_FILE = "qc_segments.csv"
# the four checks are 1 (passed), 0 (failed) or empty (could not be decided); qc_pass is empty until the check ran;
# the session columns repeat meta.json: a derived file names the cfg hash and calibration of its session (plan 0.3, rule 4)
QC_SESSION_COLUMNS = ("config_sha256", "calib_id")
QC_COLUMNS = ("step", "name", "frame_start", "frame_end", "frames", "frames_expected", "lost_frames", "chest_bin",
              "chest_m", "laser_m", "adc_at_limit", "adc_peak", "hr_bpm", "pr_before", "pr_after",
              "qc_frames", "qc_chest_bin", "qc_adc", "qc_hr", "qc_pass", "reasons", *QC_SESSION_COLUMNS)
DEFAULT_FOLDER = "{date}_{subject}_lan{n}"
FORBIDDEN = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')          # not allowed in a Windows folder name
FLUSH_S = 1.0
MAX_GAP_S = 600.0            # a longer jump of the frame index is a fault, not an outage
MAX_LISTED = 1000            # gaps / lossy runs listed in meta.json


def commands_text(config: RadarConfig) -> str:
    """The commands a session sends to the radar, as config_used.cfg holds them (frame count 0 = endless)."""
    return "\n".join(config.capture_commands(0)) + "\n"


def config_sha256(config: RadarConfig) -> str:
    """The name of a radar configuration in meta.json: sha256 of `commands_text` (comment lines of
    the cfg file and its frame count are not part of it). Known before anything is recorded, so a
    session with a configuration that is not allowed can be refused."""
    return hashlib.sha256(commands_text(config).encode("utf-8")).hexdigest()


def recorder_version() -> str:
    """"radarpipe <version>+<12 hex>": the package version and the sha256 over the source files of
    the Recorder (this folder, in the order of their names, line ends normalised). No folder of the
    project is a git repository, so this stands in for a commit in meta.json."""
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).resolve().parent.glob("*.py")):
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return f"radarpipe {__version__}+{digest.hexdigest()[:12]}"


def folder_name(template: str, root: Path, subject: str, when: datetime | None = None) -> str:
    """Name of a new session folder from a template such as "{date}_{subject}_lan{n}":
        {date} YYYYMMDD   {time} HHMMSS   {subject} what was typed for the person
        {n}    the run number 1, 2, 3 ...: the first one whose folder does not exist under root
    Characters Windows does not allow in a folder name become '_'. A template without {n} gets
    _2, _3 ... appended when its folder exists. ValueError for an unknown field."""
    when = when or datetime.now()
    fields = {"date": when.strftime("%Y%m%d"), "time": when.strftime("%H%M%S"), "subject": subject.strip() or "S000"}

    def build(n: int) -> str:
        try:
            text = (template or DEFAULT_FOLDER).format(n=n, **fields)
        except (KeyError, IndexError, ValueError) as exc:
            raise ValueError(f"{template} ({exc!r}); use date, time, subject, n in braces") from None
        if n > 1 and "{n" not in (template or DEFAULT_FOLDER):
            text += f"_{n}"
        return FORBIDDEN.sub("_", text).strip(" .") or "session"

    n = 1
    while (Path(root) / build(n)).exists():
        n += 1
    return build(n)


class SessionStore:
    """Writer side. `write_frame` belongs to the engine's writer thread; `event`, `step_done`,
    `reading`, `write_meta`, `write_qc` and `loss_lists` may be called from any other thread.
    `extra` are more keys of meta.json (see the module text); `cfg_file` the bytes of the cfg file
    that `config` was read from, kept as config_file.cfg so that file_sha256 can be checked later."""

    def __init__(self, root: Path, name: str, config: RadarConfig, info: dict, steps: list[Step],
                 extra: dict | None = None, cfg_file: bytes | None = None):
        self.config, self.info = config, dict(info)
        self.fps, self.bpf = config.frame_rate_hz, config.bytes_per_frame
        self.path = Path(root) / name                # from folder_name(): never an existing folder
        self.path.mkdir(parents=True)
        (self.path / CFG_FILE).write_text(commands_text(config), encoding="utf-8")
        if cfg_file is not None:
            (self.path / CFG_COPY_FILE).write_bytes(cfg_file)
        (self.path / SESSION_FILE).write_text(json.dumps(self.info, indent=2, ensure_ascii=False), encoding="utf-8")
        write_plan(self.path / PLAN_FILE, steps)
        self._lock = threading.Lock()
        self._tables = {}
        for name, columns in TABLES.items():
            self._tables[name] = (self.path / name).open("w", newline="", encoding="utf-8")
            csv.writer(self._tables[name]).writerow(columns)
            self._tables[name].flush()
        self._adc = (self.path / ADC_FILE).open("wb", buffering=1 << 20)
        self._times = (self.path / FRAME_TIMES_FILE).open("wb")
        self.clock = FrameClockLog(self.path)        # frame_clock.csv
        self._flushed = 0.0
        self.frames = self.missing_bytes = self.lossy_frames = self.skipped_frames = 0
        self.last_index = -1
        self.first_time = self.last_time = None
        self.readings: list[dict] = []             # the rows of bp_readings.csv, as written
        self.gaps: list[list[int]] = []            # [first missing frame, count]: nothing arrived at all
        self.lossy: list[list[int]] = []           # [first frame, count, missing bytes]: partly arrived
        self.meta = {"software": f"radarpipe {__version__}", "regulatory_status": labeling.REGULATORY_STATUS,
                     "started": datetime.now().isoformat(timespec="seconds"), "git_hash": None,
                     "recorder_version": recorder_version(), "config_sha256": config_sha256(config),
                     "config_summary": config.summary(), "frame_rate_hz": self.fps, "bytes_per_frame": self.bpf,
                     "background_recording": True, "h10": {"attached": False}, **(extra or {})}
        self.write_meta()

    # ------------------------------------------------------------------ radar frames
    def write_frame(self, frame, pc_time: float) -> None:
        """Every frame, in index order. Frames the assembler gave up on leave a hole of zeros, so
        the byte offset of a frame is always index * bytes_per_frame."""
        gap = frame.index - self.last_index - 1
        if gap:
            if gap < 0 or gap > MAX_GAP_S * self.fps:
                raise OSError(f"frame index jumped from {self.last_index} to {frame.index}")
            if len(self.gaps) < MAX_LISTED:
                self.gaps.append([self.last_index + 1, gap])
            self.skipped_frames += gap
            self._adc.seek(frame.index * self.bpf)
            self._times.seek(frame.index * 8)
        self._adc.write(frame.data)
        self._times.write(struct.pack("<d", pc_time))
        self.clock.add(frame.index, getattr(frame, "arrival", 0.0), frame.missing)
        if frame.missing:
            self.missing_bytes += frame.missing
            if self.lossy and self.lossy[-1][0] + self.lossy[-1][1] == frame.index:
                self.lossy[-1][1] += 1
                self.lossy[-1][2] += frame.missing
            elif len(self.lossy) < MAX_LISTED:
                self.lossy.append([frame.index, 1, frame.missing])
            self.lossy_frames += 1                 # after its list, as for the gaps: see `loss_lists`
        self.frames += 1
        self.last_index = frame.index
        self.last_time = pc_time
        if self.first_time is None:
            self.first_time = pc_time
        if pc_time - self._flushed >= FLUSH_S:
            self._adc.flush()
            self._times.flush()
            self._flushed = pc_time

    # ------------------------------------------------------------------ tables
    def _append(self, name: str, row: dict) -> None:
        with self._lock:
            f = self._tables[name]
            if f.closed:
                return
            csv.writer(f).writerow([row.get(c, "") for c in TABLES[name]])
            f.flush()
            os.fsync(f.fileno())

    def event(self, kind: str, frame: int, value: str = "", step: int = 0) -> None:
        self._append(EVENTS_FILE, {"t_s": round(frame / self.fps, 3), "frame": int(frame), "step": step, "type": kind,
                                   "pc_time": datetime.now().isoformat(timespec="milliseconds"), "value": value})

    def step_done(self, row: dict) -> None:
        self._append(STEPS_FILE, row)

    def reading(self, row: dict) -> None:
        """A row of bp_readings.csv. Its last column repeats for every reading what the session
        says about the Omron display (meta.json screen_hidden): 1 = the person could not see it,
        0 = could, empty = a session whose program did not ask."""
        hidden = self.meta.get("screen_hidden")
        row = {**row, "screen_hidden": "" if hidden is None else int(bool(hidden))}
        with self._lock:
            self.readings.append(row)
        self._append(READINGS_FILE, row)

    def fill_readings(self, values: dict) -> list[dict]:
        """The numbers written on paper, typed after the session: {reading_id: (sbp, dbp, pr)}. The rows
        keep their frames (the two Space presses); bp_readings.csv is replaced whole. Also after `close`."""
        with self._lock:
            self.readings = fill_readings(self.readings, values)
            rows = list(self.readings)
        save_readings(self.path, rows)
        return rows

    def write_qc(self, rows: list[dict]) -> None:
        """qc_segments.csv with these rows (keys QC_COLUMNS), whole and in one step, so that the
        file is never half written. Also works after `close`."""
        with self._lock:
            tmp = self.path / (QC_FILE + ".tmp")
            with tmp.open("w", newline="", encoding="utf-8") as f:
                out = csv.writer(f)
                out.writerow(QC_COLUMNS)
                out.writerows([row.get(c, "") for c in QC_COLUMNS] for row in rows)
            os.replace(tmp, self.path / QC_FILE)

    def loss_lists(self) -> dict:
        """The lost-frame lists under their meta.json keys, copied now: for a reader of the
        session while it is recorded (meta.json itself may be 10 s old). The totals are read
        before the lists and the writer extends a list before its total, so a copy never holds
        fewer frames than its total says (a reader takes that for a list cut off at MAX_LISTED)."""
        skipped, lossy = self.skipped_frames, self.lossy_frames
        return {"frames_skipped": skipped, "lossy_frames": lossy, "gaps": [list(run) for run in list(self.gaps)],
                "lossy_runs": [list(run) for run in list(self.lossy)]}

    # ------------------------------------------------------------------ meta
    def expected_frames(self) -> int:
        """Frames the radar should have produced between the first and the newest frame by the PC clock."""
        return 0 if self.first_time is None else int(round((self.last_time - self.first_time) * self.fps)) + 1

    def free_bytes(self) -> int:
        return shutil.disk_usage(self.path).free

    def write_meta(self, clean_exit: bool = False) -> None:
        meta = {**self.meta, "updated": datetime.now().isoformat(timespec="seconds"), "clean_exit": clean_exit,
                "frames_complete": self.last_index + 1,          # frames in adc_data.bin (holes are zeros)
                "frames_received": self.frames, "frames_expected": self.expected_frames(),
                "frames_skipped": self.skipped_frames, "lossy_frames": self.lossy_frames,
                "bytes_missing": self.missing_bytes + self.skipped_frames * self.bpf,
                "missing_bytes": self.missing_bytes + self.skipped_frames * self.bpf,
                "gaps": self.gaps, "lossy_runs": self.lossy,
                "first_frame_pc_time": None if self.first_time is None else
                datetime.fromtimestamp(self.first_time).isoformat(timespec="milliseconds")}
        with self._lock:
            tmp = self.path / (META_FILE + ".tmp")
            tmp.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, self.path / META_FILE)

    def close(self) -> None:
        for f in (self._adc, self._times):
            if not f.closed:
                f.flush()
                f.close()
        self.meta["frame_clock"] = self.clock.close(1.0 / self.fps)
        self.write_meta(clean_exit=True)
        with self._lock:
            for f in self._tables.values():
                f.close()


def fill_readings(rows: list[dict], values: dict) -> list[dict]:
    """Rows of bp_readings.csv with the typed numbers {reading_id: (sbp, dbp, pr)} put in, and `entered`
    the time they were typed. A row without numbers in `values` is left as it is."""
    when = datetime.now().isoformat(timespec="seconds")
    out = []
    for row in rows:
        typed = values.get(int(row["reading_id"]))
        if typed is not None:
            row = {**row, "sbp": typed[0], "dbp": typed[1], "pr": typed[2], "entered": when}
        out.append(row)
    return out


def save_readings(folder: Path, rows: list[dict]) -> None:
    """bp_readings.csv with these rows, whole and in one step (the file is never half written)."""
    tmp = Path(folder) / (READINGS_FILE + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        out = csv.writer(f)
        out.writerow(TABLES[READINGS_FILE])
        out.writerows([row.get(c, "") for c in TABLES[READINGS_FILE]] for row in rows)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, Path(folder) / READINGS_FILE)


# ---------------------------------------------------------------------- reading a session
@dataclass
class Session:
    """A recorded session. Radar data are read on demand: `adc(start, stop)`."""
    path: Path
    recording: Recording
    meta: dict
    info: dict
    plan: list[Step]
    steps: list[dict]
    events: list[dict]
    readings: list[dict]
    frame_times: np.ndarray        # PC time of every frame (s since 1970), NaN where no frame arrived
    qc: list[dict] = field(default_factory=list)       # rows of qc_segments.csv; [] when the session has none

    @property
    def config(self) -> RadarConfig:
        return self.recording.config

    @property
    def num_frames(self) -> int:
        return self.recording.num_frames

    def adc(self, start: int = 0, stop: int | None = None) -> np.ndarray:
        """complex64 [frame, chirp, rx, sample] of frames start .. stop-1 (base_line.cfg: 9.8 MB
        per second on disk, twice that in memory - ask for the stretch you need, not the whole session)."""
        return self.recording.cube(slice(start, stop))

    def frames_of(self, row: dict, before_s: float = 0.0) -> tuple[int, int]:
        """(start, stop) frames of a row of steps or readings, optionally with a lead-in."""
        fps = self.config.frame_rate_hz
        return max(0, int(row["frame_start"] - before_s * fps)), min(self.num_frames, int(row["frame_end"]) + 1)


def _number(text: str):
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    return text


def _rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8-sig") as f:
        return [{k: _number(v) for k, v in row.items()} for row in csv.DictReader(f)]


def load_session(path: Path) -> Session:
    """Open a session folder (also one whose program was killed: meta.json may then be up to
    10 s old, the number of frames comes from the size of adc_data.bin)."""
    path = Path(path)
    recording = Recording.load(path)
    info = json.loads((path / SESSION_FILE).read_text(encoding="utf-8")) if (path / SESSION_FILE).exists() else {}
    plan = read_plan(path / PLAN_FILE) if (path / PLAN_FILE).exists() else []
    times = np.fromfile(path / FRAME_TIMES_FILE, dtype="<f8") if (path / FRAME_TIMES_FILE).exists() else np.zeros(0)
    times = np.where(times > 0, times, np.nan)
    return Session(path, recording, recording.meta, info, plan, _rows(path / STEPS_FILE), _rows(path / EVENTS_FILE),
                   _rows(path / READINGS_FILE), times, _rows(path / QC_FILE))
