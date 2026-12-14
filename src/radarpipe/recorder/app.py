"""The Recorder window (PyQt5).

Left: the plan. Middle: one panel that follows the current step (big clock / radar recording /
Omron entry). Top: what is being recorded. Bottom: data-quality status.

The recording panel is numbers only (ADC level, lost frames, target, chest motion, rates): a few
labels four times a second, so the program stays light while it records. The pictures of the
signal chain are in a second window, the pipeline explorer (`explorer.PipelineWindow`, F7), and
are computed and drawn only while that window is open.

The window only shows and asks: the plan logic is `plan.PlanRunner`, files are `store.SessionStore`,
signal processing is `process.Processor`, threads are `engine.Engine`, Windows switches are
`system`. Nothing here can delay the writer thread. No blood pressure is estimated or shown.

Before a session starts (F5, before any device is touched) `settings` decides whether it may be
recorded at all: only with a radar configuration of the allowed list, and never with a phase
calibration of another configuration. What the session was recorded with goes into meta.json,
and the cfg file itself is kept in the session folder. The device buttons that send the cfg to the
radar for their stream test (check, reset, boost) obey the same list.
After every radar step `qc.LiveQC` checks the frames of that step in a worker thread; the verdict
is one line under the step panel and a mark in the plan list.

Omron readings (default since 2026-10-29): Space when START is pressed on the Omron, Space when it
shows its numbers; the numbers are written on paper and the step ends there. A radar step right after
it starts recording by itself plan.CUFF_GUARD_S after that second Space. When the session has ended
the entry page asks for the numbers of every measurement (also later: radarpipe review). With
--omron-now (and for a program that builds the window with a namespace of its own) the numbers are
typed at the second Space, as before.

Polar H10 belt (radarpipe.h10, as in the Data Recorder): 'Connect + check H10' on the set-up page starts
the Bluetooth link and checks for 10 s what arrives. While the link runs, the session gets <session>/h10
with the belt's Heart Rate packets, stamped with the PC clock the radar's frames carry (frame_clock.csv),
and h10/hr.csv puts them on the radar's frames a few seconds after the session ends. What the top bar
shows is the belt's heart rate, never the radar's. Nothing waits for the belt and nothing is refused
because of it.
"""
from __future__ import annotations

from collections import deque
from datetime import datetime
import hashlib
import html
import math
from pathlib import Path
import queue
import secrets
import shutil
import sys
import tempfile
import threading
import time
import wave

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets
import pyqtgraph as pg

from radarpipe import calibration, labeling
from radarpipe.config import RadarConfig
from radarpipe.recorder.protocols.nine_points_view import PointGrid
from radarpipe.h10.service import CHECK_S, POST_ROLL_S, H10Service
from radarpipe.h10.sync import check_lines, describe as describe_h10
from radarpipe.recorder import plan as P, qc as Q, settings as S, system
from radarpipe.live.stream import LiveOptions, RadarSource
from radarpipe.recorder.engine import Engine, FileSource, quiet_radar, stream_test
from radarpipe.recorder.explorer import PipelineWindow, label as _label
from radarpipe.recorder.process import GATE_M, LOSS_LIMIT, Processor
from radarpipe.recorder.store import SessionStore, config_sha256, folder_name, load_session
from radarpipe.recorder.strings import texts
from radarpipe.timebase import FrameClock
from radarpipe.viz.style import GRID, INK, INK_2, MUTED, RAMPS, SERIES, SURFACE

ACCENT, GREEN, YELLOW, RED = SERIES[0], SERIES[2], SERIES[3], RAMPS["diverging"][3]
QC_COLOURS = {"pass": GREEN, "fail": RED, "error": RED, "pending": INK_2, "stored": INK}
ARMS = ("left", "right")     # meta.json cuff_arm for the two entries of the arm box (the box speaks the operator's language)
TICK_MS = 40
QUALITY_S, META_S, MOTION_CUE_S = 0.5, 10.0, 5.0
NO_DATA_S = 2.0
SATURATION_LIMIT, DISTANCE_LIMIT_CM, FRAME_COUNT_LIMIT, PR_LIMIT_PER_MIN = 0.001, 5.0, 0.01, 5.0
DISK_STOP_BYTES = 1e9
AUTO_END_S = 30.0            # after the last step the recording stops by itself, unless told otherwise
ALARM_MIN_S = 120.0          # a radar step at least this long (the 5-minute one) calls the operator back when it ends:
ALARM_EVERY_S, ALARM_MAX_S = 1.5, 600.0        # "tin tin tin" every 1.5 s until any key or button, at most 10 minutes
SPEEDS = (0.5, 1.0, 2.0, 4.0)
STREAM_CHECK, CFG_CHECK = "Radar data stream", "Radar configuration"
DISTANCE_CM, ANGLE_DEG = (40.0, 50.0), 3.0     # set-up check: where the chest must be, and how straight in front
POSITION_HOLD_S = 3.0        # ... for this long without a break, before Space starts the measurement
COHERENCE_MIN = 0.8          # below this the 12 antennas do not see one reflector: no direction is shown
STALE_S = 1.5                # an "in position" older than this is not accepted (snapshots come four times a second)
ZERO_TOLD_S = 8.0            # how long "zero set, saved to ..." stays on the set-up page
DEFAULT_OUT = Path("recordings/sessions")      # where session folders go when neither --out nor the last choice says
H10_WAIT_S = 60.0            # 'Connect + check H10': how long the check waits for the first packet


def _clock(seconds: float) -> str:
    seconds = max(0, int(math.ceil(seconds - 1e-6)))
    return f"{seconds // 60}:{seconds % 60:02d}"


def _number(text: str) -> float | None:
    """The number typed in a set-up field (a comma or a point is the decimal sign); None when the
    field is empty or holds no finite number."""
    try:
        value = float(text.replace(",", "."))
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _button(text: str, slot, primary: bool = False, tip: str = ""):
    button = QtWidgets.QPushButton(text)
    button.setFocusPolicy(QtCore.Qt.NoFocus)            # Space must stay 'do this step', never 'click'
    button.clicked.connect(lambda _=False: slot())
    button.setToolTip(tip)
    button.setStyleSheet(f"QPushButton {{ padding: 7px 14px; border: 1px solid {ACCENT if primary else MUTED}; "
                         f"border-radius: 6px;{' background: #dce9f9; font-weight: 600;' if primary else ''} }} "
                         f"QPushButton:disabled {{ color: {MUTED}; border-color: {GRID}; background: #eeeeec; }}")
    # never narrower than its text: a crowded row makes the layout wider instead of cutting the words off
    button.setSizePolicy(QtWidgets.QSizePolicy.Minimum, QtWidgets.QSizePolicy.Fixed)
    return button


def _card(title: str, rows: list[tuple[str, str]]):
    """A box of numbers: (frame, {key: the label that holds the value})."""
    frame = QtWidgets.QFrame()
    frame.setStyleSheet(f"QFrame {{ border: 1px solid {GRID}; border-radius: 8px; }}")
    grid = QtWidgets.QGridLayout(frame)
    grid.setContentsMargins(10, 6, 10, 6)
    grid.setVerticalSpacing(1)
    grid.addWidget(_label(title, 12, bold=True, color=INK_2), 0, 0, 1, 2)
    values = {}
    for row, (key, caption) in enumerate(rows, 1):
        values[key] = _label("--", 16, bold=True)
        values[key].setAlignment(QtCore.Qt.AlignRight)
        grid.addWidget(_label(caption, 12, color=INK_2), row, 0)
        grid.addWidget(values[key], row, 1)
    return frame, values


class Sounds:
    """Short tones written once as WAV files and played without blocking (Windows only)."""
    TONES = {"tick": (880, 0.09), "start": (1320, 0.35), "end": (660, 0.45), "chime": (523, 0.25)}
    ALARM = (2000, 0.12, 0.08, 3)    # "tin tin tin": Hz, beep, gap, beeps; full scale, to be heard across the room

    def __init__(self, enabled: bool = True):
        self.files = {}
        if not enabled or sys.platform != "win32":
            return
        folder, rate = Path(tempfile.mkdtemp(prefix="radar_recorder_")), 22050
        for name, (hz, seconds) in self.TONES.items():
            t = np.arange(int(rate * seconds)) / rate
            tone = 0.5 * np.sin(2 * np.pi * hz * t) * np.minimum(1.0, np.minimum(t, seconds - t) / 0.01)
            with wave.open(str(folder / f"{name}.wav"), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(rate)
                w.writeframes((tone * 32767).astype("<i2").tobytes())
            self.files[name] = str(folder / f"{name}.wav")
        hz, beep, gap, count = self.ALARM
        t = np.arange(int(rate * beep)) / rate
        one = np.sin(2 * np.pi * hz * t) * np.minimum(1.0, np.minimum(t, beep - t) / 0.005)
        tone = np.concatenate([np.concatenate([one, np.zeros(int(rate * gap))]) for _ in range(count)])
        with wave.open(str(folder / "alarm.wav"), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes((tone * 32000).astype("<i2").tobytes())
        self.files["alarm"] = str(folder / "alarm.wav")

    def play(self, name: str) -> None:
        if name in self.files:
            import winsound
            winsound.PlaySound(self.files[name], winsound.SND_FILENAME | winsound.SND_ASYNC | winsound.SND_NODEFAULT)


class _Refused(ValueError):
    """A session may not be recorded as things are; the message is the text for the operator."""


class _Sink:
    """What the plan runner reports: events go to the session folder, cues to the loudspeaker; a
    finished step and an Omron reading go through the window (`step_done`, `reading`), which
    stores them and tells the live QC."""

    def __init__(self, store: SessionStore, sounds: Sounds, step_done, reading):
        self.event, self.step_done, self.reading, self.cue = store.event, step_done, reading, sounds.play


class StatusPanel(QtWidgets.QWidget):
    """The recording screen: numbers only. The level of the newest ADC frame, then four boxes:
    ADC signal, target, chest motion, rates. The pictures are in the pipeline explorer."""

    def __init__(self, t: dict):
        super().__init__()
        self.t, self._drawn, self._state, self._intruder = t, None, "", False
        box = QtWidgets.QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        row = QtWidgets.QHBoxLayout()
        self.stats = {}
        for key in ("s_ipeak", "s_qpeak", "s_rms", "s_peakfs", "s_clip", "s_dc"):
            cell = QtWidgets.QVBoxLayout()
            self.stats[key] = _label("--", 20, bold=True)
            cell.addWidget(_label(t[key], 12, color=INK_2))
            cell.addWidget(self.stats[key])
            row.addLayout(cell)
        box.addLayout(row)
        cards = QtWidgets.QHBoxLayout()
        self.values = {}
        for title, keys in (("c_signal", ("r_adc", "r_rate", "r_lost", "r_time", "r_data")),
                            ("c_target", ("r_bin", "r_dist", "r_conf", "r_lock", "r_other")),
                            ("c_motion", ("r_disp", "r_speed", "r_level")), ("c_vitals", ("r_breath", "r_heart"))):
            frame, values = _card(t[title], [(key, t[key]) for key in keys])
            self.values.update(values)
            cards.addWidget(frame)
        box.addLayout(cards)
        box.addWidget(_label(t["explorer_hint"], 13, color=INK_2, centre=True))
        box.addStretch(1)

    def show_signal(self, state: str, colour: str, rate: str, lost: str, recorded: str, data: str) -> None:
        """The ADC SIGNAL box (the window knows these, not the processor)."""
        v = self.values
        if state != self._state:
            self._state = state
            v["r_adc"].setStyleSheet(f"font-size: 16px; font-weight: 600; color: {colour}; border: none;")
        for key, text in (("r_adc", state), ("r_rate", rate), ("r_lost", lost), ("r_time", recorded), ("r_data", data)):
            v[key].setText(text)

    def show_snapshot(self, snap, hide_rates: bool = False) -> None:
        """Write a snapshot's numbers once (the engine makes four a second)."""
        if snap is None or snap is self._drawn:
            return
        self._drawn, t, v = snap, self.t, self.values
        for key, text in (("s_ipeak", f"{snap.i_peak:,.0f}"), ("s_qpeak", f"{snap.q_peak:,.0f}"),
                          ("s_rms", f"{snap.rms:,.0f}"), ("s_peakfs", f"{snap.peak_fs:.0%}"),
                          ("s_clip", f"{snap.saturation:.2%}"), ("s_dc", f"{snap.dc.real:+,.0f} / {snap.dc.imag:+,.0f}")):
            self.stats[key].setText(text)
        found = snap.bin >= 0
        rate = lambda value: "--" if value is None or hide_rates else f"{value:.0f} {t['per_min']}"
        choice = t["lock_idle"] if not snap.tracking else t["lock_manual"] if snap.locked else t["lock_auto"]
        others = "--" if not found else f"{snap.other_m:.2f} m ({snap.other_db:+.0f} dB)" if snap.intruder else t["other_none"]
        if snap.intruder != self._intruder:
            self._intruder = snap.intruder
            v["r_other"].setStyleSheet(f"font-size: 16px; font-weight: 600; color: {RED if snap.intruder else INK}; border: none;")
        for key, text in (("r_bin", str(snap.bin) if found else "--"),
                          ("r_dist", f"{snap.range_m:.2f} m" if found else "--"),
                          ("r_conf", f"{snap.confidence:.0%}" if found else "--"), ("r_lock", choice), ("r_other", others),
                          ("r_disp", f"{snap.disp_pp_mm:.1f} mm" if found else "--"),
                          ("r_speed", f"{snap.motion_mm_s / 1000:.3f} m/s" if found else "--"),
                          ("r_level", t["motion"][snap.motion] if found else "--"),
                          ("r_breath", rate(snap.breath_bpm)), ("r_heart", rate(snap.heart_bpm))):
            v[key].setText(text)


class RecorderWindow(QtWidgets.QMainWindow):
    """`args` is the namespace of `radarpipe recorder`. Tests replace `sounds`, `confirm`,
    `source` (a callable: config -> frame source, used instead of the radar) and `h10` (a callable:
    log -> the Polar H10 service, used instead of the Bluetooth belt).

    A program that builds the window with a namespace of its own (the quick test of train_RF-BP)
    gets, for what its namespace does not have: no settings file and so no list of allowed radar
    configurations (`settings`), the newest fitting phase calibration (`phase_calib`), no live QC
    (`no_live_qc`), no Polar H10 belt (`h10`)."""

    def __init__(self, args, sounds: Sounds | None = None, confirm=None, source=None, h10=None):
        super().__init__()
        self.args, self.t = args, texts(args.lang)
        self.sounds = sounds or Sounds(not args.no_sound)
        self._confirm = confirm or self._ask
        self._make_source = source or self._radar_source
        self._make_h10 = h10 or (lambda log: H10Service(log=log))
        self.h10 = None                                              # the H10 service while the belt is connected
        self._h10_check = None                                       # ("wait" | "measure", until when): the check the button started
        self._h10_lines: list[str] = []                              # what the last check said, for the set-up page
        self._later = not getattr(args, "omron_now", True)           # Omron numbers on paper, typed after the session
        self._entered = True                                         # every Omron measurement of the session has numbers
        self.mode = "setup"                      # setup -> starting -> running -> finished, or review
        self.engine = self.store = self.runner = self.session = self.explorer = None
        self.reviews: list = []                                      # Data Review windows opened from here
        self._settings_file = getattr(args, "settings", None)       # None: no list of allowed radar configurations
        self._live_qc = not getattr(args, "no_live_qc", True)
        self.qc = None                                               # qc.LiveQC of the session that runs
        self._qc_marks: dict = {}                                    # step number -> (mark in the plan list, the whole line)
        self._qc_throttle_s, self._laser_m = Q.THROTTLE_S, None      # of the session that starts: QC pause, typed distance
        self._inbox: queue.SimpleQueue = queue.SimpleQueue()        # worker threads -> GUI thread
        self._shown = self._unusual = None
        self._warnings: dict[str, tuple[int, str]] = {}
        self._waiting_first = False
        self._auto_end_at: float | None = None                      # when a finished plan ends the session by itself
        self._quality_at = self._meta_at = self._cue_at = 0.0
        self._loss_seen, self._distance_cm, self._marks, self._readings = 0, 0.0, [], []
        self._rate: deque = deque(maxlen=5)                         # (time, frames received): the measured frame rate
        self._limits = (*sorted(getattr(args, "distance_cm", DISTANCE_CM)), abs(getattr(args, "angle_deg", ANGLE_DEG)))
        self._zero_file = Path(getattr(args, "zero_file", None) or calibration.DEFAULT_PATH)
        self.position_page = None                                    # built when a plan first asks for it
        self._placed = self._place_since = self._place_drawn = None  # the snapshot that passed, since when, last drawn
        self._zero_told = 0.0
        self._alarm_at = self._alarm_end = None                     # the call back after a long radar step
        self.b1_grids: list[PointGrid] = []                          # the 9 positions on the Omron and radar pages (plan b1)
        self._b1 = False                                             # the session that runs is a b1 session
        self._build()
        for keys, slot in (("Space", self.on_space), ("F5", self.start), ("F6", self.on_note), ("F8", self.on_finish),
                           ("Right", self.on_skip), ("Left", self.on_back), ("P", self.on_pause), ("R", self.on_retry),
                           ("Ctrl+O", self.on_open), ("F7", self.on_explorer)):
            shortcut = QtWidgets.QShortcut(QtGui.QKeySequence(keys), self)
            shortcut.setContext(QtCore.Qt.ApplicationShortcut)
            shortcut.activated.connect(slot)
        self.timer = QtCore.QTimer(self)
        self.timer.setTimerType(QtCore.Qt.PreciseTimer)
        self.timer.timeout.connect(self._tick)
        self.timer.start(TICK_MS)
        self._remember = QtCore.QSettings("radarpipe", "recorder")     # whether the belt was on (not recorder_settings.json)
        if not getattr(args, "out", None) and self._remember.value("out"):    # no --out: the folder chosen last time
            self.out_box.setText(str(self._remember.value("out")))
        # --h10 on / off / last (as it was when the window closed). A namespace without it gets "off"; a review never connects.
        wanted = getattr(args, "h10", "off")
        if not args.replay and (wanted == "on" or (wanted == "last" and str(self._remember.value("h10", "")) == "on")):
            QtCore.QTimer.singleShot(200, self.on_h10)
        self.fields["operator"].setText(getattr(args, "operator", "") or str(self._remember.value("operator", "") or ""))
        if args.replay:
            self.open_session(args.replay)

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        t = self.t
        self.setWindowTitle(t["title"])
        self.resize(1360, 880)
        self.setStyleSheet(f"QWidget {{ background: {SURFACE}; color: {INK}; font-size: 13px; }} "
                           f"QLineEdit, QComboBox {{ background: white; border: 1px solid {MUTED}; border-radius: 4px; "
                           f"padding: 4px; }} QLineEdit:disabled {{ background: #eeeeec; }}")
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        root = QtWidgets.QVBoxLayout(central)
        top = QtWidgets.QHBoxLayout()
        self.l_session, self.l_rec = _label("", 12, color=INK_2), _label(t["rec_off"], 14, bold=True)
        self.l_rec.setAlignment(QtCore.Qt.AlignRight)
        top.addWidget(_label(t["title"], 17, bold=True))
        top.addWidget(self.l_session, 1)
        self.l_h10 = _label("", 12, color=INK_2)            # the belt's line: its heart rate, never the radar's
        self.l_h10.hide()
        top.addWidget(self.l_h10)
        self.b_explorer = _button(t["btn_explorer"], self.on_explorer, tip=t["explorer_hint"])
        self.b_explorer.setCheckable(True)
        top.addWidget(self.b_explorer)
        top.addWidget(self.l_rec, 2)
        root.addLayout(top)
        self.l_banner = _label("", 14, bold=True, centre=True)
        self.l_banner.hide()
        root.addWidget(self.l_banner)
        body = QtWidgets.QHBoxLayout()
        side = QtWidgets.QVBoxLayout()
        side.addWidget(_label(t["plan_title"], 14, bold=True))
        self.plan_list = QtWidgets.QTreeWidget()
        self.plan_list.setColumnCount(2)
        self.plan_list.setHeaderHidden(True)
        self.plan_list.setRootIsDecorated(False)
        self.plan_list.setFocusPolicy(QtCore.Qt.NoFocus)
        self.plan_list.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection)
        self.plan_list.setFixedWidth(250)
        self.plan_list.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.plan_list.header().setStretchLastSection(False)
        self.plan_list.header().setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        self.plan_list.header().setSectionResizeMode(1, QtWidgets.QHeaderView.ResizeToContents)
        side.addWidget(self.plan_list, 1)
        body.addLayout(side)
        middle = QtWidgets.QVBoxLayout()
        self.stack = QtWidgets.QStackedWidget()
        for page in (self._setup_page(), self._clock_page(), self._radar_page(), self._cuff_page()):
            self.stack.addWidget(page)
        self.entry_page = self._entry_page()
        self.stack.addWidget(self.entry_page)
        middle.addWidget(self.stack, 1)
        self.l_qc = _label("", 13, bold=True)                # QC of the radar step that ended last; review: the stored table
        self.l_qc.hide()
        middle.addWidget(self.l_qc)
        self.nav = QtWidgets.QWidget()                       # back / pause / next: on every step of a running plan
        nav = QtWidgets.QHBoxLayout(self.nav)
        nav.setContentsMargins(0, 0, 0, 0)
        self.b_pause = _button(t["btn_pause"], self.on_pause)
        nav.addWidget(_button(t["btn_back"], self.on_back))
        nav.addWidget(self.b_pause)
        nav.addStretch(1)
        nav.addWidget(_button(t["btn_end"], self.on_finish))
        nav.addWidget(_button(t["btn_next"], self.on_skip, True))
        self.nav.hide()
        middle.addWidget(self.nav)
        self.after_row = QtWidgets.QWidget()                 # once the session has ended: home, or look at the data
        after = QtWidgets.QHBoxLayout(self.after_row)
        after.setContentsMargins(0, 0, 0, 0)
        after.addStretch(1)
        after.addWidget(_button(t["btn_review"], self.on_review, tip=t["tip_review"]))
        after.addWidget(_button(t["btn_home"], self.on_home, True, tip=t["tip_home"]))
        self.after_row.hide()
        middle.addWidget(self.after_row)
        body.addLayout(middle, 1)
        root.addLayout(body, 1)
        self.l_status = _label("", 12, color=INK_2)
        root.addWidget(self.l_status)
        root.addWidget(_label(f"{t['keys']}    |    {labeling.identification()} · {labeling.SHORT_NOTICE}", 11, color=MUTED))
        self._preview_plan()

    def _preview_plan(self) -> None:
        try:
            self._show_plan(self._plan()[1], [], -1)
        except (OSError, ValueError) as exc:
            self._say(self.t["bad_plan"].format(why=exc))

    def _setup_page(self):
        t, args = self.t, self.args
        page, inner = QtWidgets.QWidget(), QtWidgets.QWidget()
        inner.setMaximumWidth(900)
        QtWidgets.QHBoxLayout(page).addWidget(inner, 0, QtCore.Qt.AlignTop)
        form = QtWidgets.QFormLayout(inner)
        form.addRow(_label(t["setup_title"], 18, bold=True))
        self.fields = {key: QtWidgets.QLineEdit() for key in ("subject", "operator", "distance_cm", "radar_height_cm",
                                                              "radar_tilt_deg", "omron_model", "clothing", "notes")}
        self.fields["subject"].setText(args.subject)
        self.fields["omron_model"].setText(args.omron)
        for key, choices in (("posture", t["posture"]), ("cuff_arm", t["arm"])):
            self.fields[key] = QtWidgets.QComboBox()
            self.fields[key].addItems(choices)
        self.plan_box = QtWidgets.QComboBox()
        if args.plan:
            self.plan_box.addItem(t["plan_file"].format(name=Path(args.plan).name))
        self.plan_box.addItems([t[f"plan_{kind}"] for kind in P.BUILTIN_PLANS])
        if getattr(args, "builtin", None) in P.BUILTIN_PLANS:      # the plan offered first (RadarBP5min.bat: 5min)
            self.plan_box.setCurrentIndex(P.BUILTIN_PLANS.index(args.builtin) + (1 if args.plan else 0))
        self.plan_box.currentIndexChanged.connect(lambda _: self._preview_plan())
        for key, text in (("subject", "f_subject"), ("operator", "f_operator"), ("distance_cm", "f_distance"),
                          ("radar_height_cm", "f_height"),
                          ("radar_tilt_deg", "f_tilt"), ("posture", "f_posture"), ("cuff_arm", "f_arm"),
                          ("omron_model", "f_omron"), ("clothing", "f_clothing"), ("notes", "f_notes")):
            form.addRow(t[text], self.fields[key])
        self.c_hidden = QtWidgets.QCheckBox(t["hidden_box"])     # asked, not enforced: the answer goes into the files
        self.c_hidden.setFocusPolicy(QtCore.Qt.NoFocus)          # Space must stay 'do this step'
        form.addRow(t["f_hidden"], self.c_hidden)
        form.addRow(t["f_plan"], self.plan_box)
        self.out_box = QtWidgets.QLineEdit(str(getattr(args, "out", None) or DEFAULT_OUT))
        out_row = QtWidgets.QHBoxLayout()
        self.out_box.editingFinished.connect(lambda: self._remember_out())
        out_row.addWidget(self.out_box, 1)
        out_row.addWidget(_button(t["btn_browse"], self.on_browse_out, tip=t["tip_out"]))
        form.addRow(t["f_out"], out_row)
        self.folder_box, self.l_folder = QtWidgets.QLineEdit(args.folder), _label("", 13, bold=True)
        form.addRow(t["f_folder"], self.folder_box)
        form.addRow("", _label(t["folder_hint"], 11, color=INK_2))
        form.addRow("", self.l_folder)
        for box in (self.folder_box, self.fields["subject"], self.out_box):
            box.textChanged.connect(lambda _: self._preview_folder())
        self._preview_folder()
        self.l_calib = _label("", 12)
        self.l_calib.setTextFormat(QtCore.Qt.RichText)
        form.addRow("", self.l_calib)
        if not getattr(args, "replay", None):                    # a review records nothing and needs no settings
            self._preview_calibration()
        self.b_check = _button(t["btn_check"], self.on_check)
        self.device_buttons = [self.b_check, _button(t["btn_reset"], self.on_reset, tip=t["tip_reset"]),
                               _button(t["btn_private"], self.on_private, tip=t["tip_private"]),
                               _button(t["btn_uro"], self.on_uro, tip=t["tip_uro"]),
                               _button(t["btn_boost"], self.on_boost, tip=t["tip_boost"])]
        self.b_start = _button(t["btn_start"], self.start, True)
        self.b_h10 = _button(t["btn_h10"], self.on_h10, tip=t["tip_h10"])
        self.b_h10_off = _button(t["btn_h10_off"], self.on_h10_off)
        self.b_h10_off.setEnabled(False)
        for caption, buttons in ((t["f_device"], self.device_buttons[:2]),          # two short rows, not one
                                 (t["f_admin"], self.device_buttons[2:]),           # row too long for its words
                                 (t["f_h10"], [self.b_h10, self.b_h10_off]),
                                 ("", [self.b_start, _button(t["btn_open"], self.on_open),
                                       _button(t["btn_review"], self.on_review, tip=t["tip_review"])])):
            row = QtWidgets.QHBoxLayout()
            for button in buttons:
                row.addWidget(button)
            row.addStretch(1)
            form.addRow(caption, row)
        self.l_check = _label("", 13)
        self.l_check.setTextFormat(QtCore.Qt.RichText)
        form.addRow(self.l_check)
        return page

    def _clock_page(self):
        page = QtWidgets.QWidget()
        box = QtWidgets.QVBoxLayout(page)
        self.l_step = _label("", 13, color=INK_2)
        self.l_clock, self.l_prompt = _label("", 120, bold=True, centre=True), _label("", 30, bold=True, centre=True)
        self.l_sub = _label("", 15, color=INK_2, centre=True)
        box.addWidget(self.l_step)
        box.addStretch(1)
        for widget in (self.l_clock, self.l_prompt, self.l_sub):
            box.addWidget(widget)
        self.done_row = QtWidgets.QWidget()                  # only when the plan is finished
        row = QtWidgets.QHBoxLayout(self.done_row)
        row.addStretch(1)
        row.addWidget(_button(self.t["btn_end_now"], self._finish, True))
        row.addWidget(_button(self.t["btn_keep"], self._keep_recording))
        row.addStretch(1)
        self.done_row.hide()
        box.addWidget(self.done_row)
        box.addStretch(2)
        return page

    def _position_page(self):
        """The set-up check before the measurement: where the chest is against where it must be."""
        t, (lo, hi, deg) = self.t, self._limits
        page = QtWidgets.QWidget()
        box = QtWidgets.QVBoxLayout(page)
        self.l_pstep, self.l_pprompt = _label("", 13, color=INK_2), _label("", 26, bold=True, centre=True)
        box.addWidget(self.l_pstep)
        box.addWidget(self.l_pprompt)
        box.addStretch(1)
        grid = QtWidgets.QGridLayout()
        grid.setHorizontalSpacing(28)
        self.place = {}
        for row, (key, need) in enumerate((("pos_distance", t["pos_need_cm"].format(lo=lo, hi=hi)),
                                           ("pos_side", t["pos_need_deg"].format(deg=deg)),
                                           ("pos_up", t["pos_need_deg"].format(deg=deg)))):
            self.place[key] = _label("--", 56, bold=True)
            self.place[key].setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
            self.place[key].setMinimumWidth(260)
            grid.addWidget(_label(t[key], 20, bold=True), row, 0)
            grid.addWidget(self.place[key], row, 1)
            grid.addWidget(_label(need, 16, color=INK_2), row, 2)
        middle = QtWidgets.QHBoxLayout()
        middle.addStretch(1)
        middle.addLayout(grid)
        middle.addStretch(1)
        box.addLayout(middle)
        self.l_place, self.l_place_sub = _label("", 22, bold=True, centre=True), _label("", 14, color=INK_2, centre=True)
        self.l_place_sub.setWordWrap(True)
        box.addWidget(self.l_place)
        box.addWidget(self.l_place_sub)
        row = QtWidgets.QHBoxLayout()
        self.b_begin = _button(t["btn_begin"], self.on_space, True)
        self.b_zero = _button(t["btn_zero"], self.on_zero, tip=t["tip_zero"])
        row.addStretch(1)
        row.addWidget(self.b_begin)
        row.addWidget(self.b_zero)
        row.addStretch(1)
        box.addLayout(row)
        box.addStretch(2)
        return page

    def _radar_page(self):
        t = self.t
        page = QtWidgets.QWidget()
        box = QtWidgets.QVBoxLayout(page)
        head = QtWidgets.QHBoxLayout()
        self.l_rstep, self.l_rprompt = _label("", 13, color=INK_2), _label("", 22, bold=True)
        self.l_rclock = _label("", 44, bold=True, color=ACCENT)
        self.b_radar = _button(t["btn_start_radar"], self.on_space, True)
        left = QtWidgets.QVBoxLayout()
        left.addWidget(self.l_rstep)
        left.addWidget(self.l_rprompt)
        head.addLayout(left, 1)
        head.addWidget(self.l_rclock)
        head.addWidget(self.b_radar)
        self.b1_grids.append(PointGrid(t, 340, 280))
        head.addWidget(self.b1_grids[-1])
        box.addLayout(head)
        tools = QtWidgets.QHBoxLayout()                      # the chest bin by hand
        self.b_lock = _button(t["btn_lock"], self.on_lock, tip=t["tip_lock"])
        self.b_lock.setCheckable(True)
        tools.addStretch(1)
        for widget in (self.b_lock, _button("−", lambda: self._nudge(-1)), _button("+", lambda: self._nudge(1))):
            tools.addWidget(widget)
        box.addLayout(tools)
        self.review_bar = QtWidgets.QWidget()               # review mode only
        bar = QtWidgets.QHBoxLayout(self.review_bar)
        bar.setContentsMargins(0, 0, 0, 0)
        self.b_play = _button(t["play"], self.on_space, True)
        self.speed_box, self.marks_box = QtWidgets.QComboBox(), QtWidgets.QComboBox()
        self.speed_box.addItems([f"{s:g}x" for s in SPEEDS])
        self.speed_box.setCurrentIndex(SPEEDS.index(1.0))
        self.speed_box.currentIndexChanged.connect(self._set_speed)
        self.marks_box.activated.connect(self._jump)
        self.slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.sliderReleased.connect(lambda: self._seek(self.slider.value()))
        self.l_position = _label("", 13)
        self.b_rhome = _button(t["btn_home_menu"], self.on_home, tip=t["tip_home_menu"])
        for widget, stretch in ((self.b_play, 0), (self.speed_box, 0), (self.slider, 1), (self.l_position, 0),
                                (self.marks_box, 0), (self.b_rhome, 0)):
            widget.setFocusPolicy(QtCore.Qt.NoFocus)
            bar.addWidget(widget, stretch)
        self.review_bar.hide()
        box.addWidget(self.review_bar)
        self.raw = StatusPanel(t)
        box.addWidget(self.raw, 1)
        self.explorer_slot = QtWidgets.QVBoxLayout()           # review: the pipeline explorer sits here, not in a window
        box.addLayout(self.explorer_slot, 1)
        self.radar_page = page
        return page

    def _cuff_page(self):
        t = self.t
        page = QtWidgets.QWidget()
        box = QtWidgets.QVBoxLayout(page)
        self.l_cstep, self.l_cprompt = _label("", 13, color=INK_2), _label("", 30, bold=True, centre=True)
        self.l_csub, self.l_ctimer = _label("", 16, centre=True), _label("", 14, color=INK_2, centre=True)
        box.addWidget(self.l_cstep)
        box.addStretch(1)
        self.b1_grids.append(PointGrid(t, 520, 430))         # plan b1: where the radar goes before this reading
        box.addWidget(self.b1_grids[-1], 0, QtCore.Qt.AlignHCenter)
        for widget in (self.l_cprompt, self.l_csub, self.l_ctimer):
            box.addWidget(widget)
        grid = QtWidgets.QGridLayout()
        self.cuff_fields = []
        for column, key in enumerate(("lab_sys", "lab_dia", "lab_pr")):
            field = QtWidgets.QLineEdit()
            field.setValidator(QtGui.QIntValidator(0, 999))
            field.setMaxLength(3)
            field.setFixedSize(150, 56)
            field.setStyleSheet("font-size: 26px;")
            field.setAlignment(QtCore.Qt.AlignCenter)
            field.returnPressed.connect(self.on_enter)
            field.installEventFilter(self)
            grid.addWidget(_label(t[key], 13, color=INK_2), 0, column)
            grid.addWidget(field, 1, column)
            self.cuff_fields.append(field)
        buttons = QtWidgets.QHBoxLayout()
        b_save = _button(t["btn_save"], self.on_enter, True)
        for button in (b_save, _button(t["btn_retry"], self.on_retry)):
            buttons.addWidget(button)
        if self._later:                                      # the numbers go on paper: nothing to type here
            b_save.hide()
            for field in self.cuff_fields:
                field.hide()
            for k in range(grid.count()):
                grid.itemAt(k).widget().hide()
        self.l_cmsg = _label("", 15, bold=True, color=RED, centre=True)
        for layout in (grid, buttons):
            row = QtWidgets.QHBoxLayout()
            row.addStretch(1)
            row.addLayout(layout)
            row.addStretch(1)
            box.addLayout(row)
        box.addWidget(self.l_cmsg)
        pill = _label(t["pill_later" if self._later else "pill"], 12, centre=True)
        pill.setStyleSheet("background: #eeeeec; border-radius: 12px; padding: 6px; font-size: 12px;")
        box.addWidget(pill)
        box.addWidget(_label(t["sync_note"], 12, color=INK_2, centre=True))
        box.addStretch(2)
        for grid in self.b1_grids:                           # shown only while a b1 session runs
            grid.hide()
        return page

    def _entry_page(self):
        """After the session: the numbers written on paper, one line per Omron measurement."""
        t = self.t
        page = QtWidgets.QWidget()
        box = QtWidgets.QVBoxLayout(page)
        self.l_estep = _label("", 13, color=INK_2)
        box.addWidget(self.l_estep)
        box.addWidget(_label(t["entry_title"], 24, bold=True, centre=True))
        box.addWidget(_label(t["entry_sub"], 14, color=INK_2, centre=True))
        self.entry_grid = QtWidgets.QGridLayout()
        self.entry_grid.setHorizontalSpacing(14)
        middle = QtWidgets.QHBoxLayout()
        middle.addStretch(1)
        middle.addLayout(self.entry_grid)
        middle.addStretch(1)
        box.addLayout(middle)
        self.entry_rows: list[tuple[dict, list]] = []        # (row of bp_readings.csv, its SYS / DIA / PR fields)
        row = QtWidgets.QHBoxLayout()
        row.addStretch(1)
        row.addWidget(_button(t["btn_entry_save"], self.on_entry_save, True))
        row.addStretch(1)
        box.addLayout(row)
        self.l_emsg = _label("", 14, bold=True, centre=True)
        self.l_emsg.setWordWrap(True)
        box.addWidget(self.l_emsg)
        box.addStretch(1)
        return page

    def _show_entry(self) -> None:
        """Fill the entry page with the Omron measurements of the session that has just ended."""
        t, grid = self.t, self.entry_grid
        while grid.count():
            grid.takeAt(0).widget().deleteLater()
        self.entry_rows = []
        for column, key in enumerate(("lab_sys", "lab_dia", "lab_pr"), 1):
            grid.addWidget(_label(t[key], 13, color=INK_2), 0, column)
        measured = [row for row in self.store.readings if row["note"] != "failed"]
        for line, row in enumerate(measured, 1):
            grid.addWidget(_label(t["entry_row"].format(name=row["name"], start=_clock(row["t_start_s"]),
                                                         end=_clock(row["t_end_s"])), 15, bold=True), line, 0)
            fields = []
            for column, key in enumerate(("sbp", "dbp", "pr"), 1):
                field = QtWidgets.QLineEdit("" if row[key] in ("", None) else str(row[key]))
                field.setValidator(QtGui.QIntValidator(0, 999))
                field.setMaxLength(3)
                field.setFixedSize(120, 44)
                field.setStyleSheet("font-size: 22px;")
                field.setAlignment(QtCore.Qt.AlignCenter)
                grid.addWidget(field, line, column)
                fields.append(field)
            self.entry_rows.append((row, fields))
        self.l_estep.setText(f"{self.store.path.name} · {self.t['finished']}")
        self.l_emsg.setText(t["entry_missing"].format(n=len(measured)) if measured else "")
        self.stack.setCurrentWidget(self.entry_page)
        if self.entry_rows:
            self.entry_rows[0][1][0].setFocus()

    def on_entry_save(self) -> None:
        """Check every line (all three numbers or none), ask once about unusual ones, then write
        bp_readings.csv and complete the heart-rate check of the radar steps."""
        t, values, unusual = self.t, {}, []
        for row, fields in self.entry_rows:
            typed = [field.text().strip() for field in fields]
            if not any(typed):
                continue
            if not all(typed):
                return self.l_emsg.setText(t["entry_bad"].format(name=row["name"], why=t["err_fields"]))
            sbp, dbp, pr = (int(x) for x in typed)
            error, odd = P.check_reading(sbp, dbp, pr)
            if error:
                return self.l_emsg.setText(t["entry_bad"].format(name=row["name"], why=t[error]))
            if odd:
                unusual.append(f"{row['name']} {sbp}/{dbp} PR {pr}")
            values[int(row["reading_id"])] = (sbp, dbp, pr)
        if unusual and not self._confirm(t["ask_unusual"].format(which="; ".join(unusual))):
            return
        try:
            rows = self.store.fill_readings(values)
        except OSError as exc:
            return self.l_emsg.setText(f"bp_readings.csv: {exc}")
        missing = sum(1 for row in rows if row["note"] != "failed" and row["sbp"] in ("", None))
        self._entered = not missing
        if self.qc is not None:
            self._qc("pulses", rows)
        self._readings = [t["reading_mark"].format(clock=_clock(row["t_start_s"]), **row) for row in rows if row["sbp"] != ""]
        text = t["entry_saved"].format(n=len(values), path=self.store.path / "bp_readings.csv")
        self.l_emsg.setText(text + ("   " + t["entry_missing"].format(n=missing) if missing else ""))
        self.l_emsg.setStyleSheet(f"font-size: 14px; font-weight: 600; color: {YELLOW if missing else GREEN}; border: none;")

    def _b1_state(self, index: int) -> tuple[str, set]:
        """Plan b1, at step `index`: (the position of the radar step that comes now: that step itself or the one
        after the Omron reading under way, '' after the 9th; the positions recorded so far)."""
        steps, status = self.runner.steps, self.runner.status
        now = next((P.b1_point(s) for s in steps[max(index, 0):] if P.b1_point(s)), "")
        return now, {P.b1_point(s) for s, state in zip(steps, status) if P.b1_point(s) and state in ("done", "repeated")}

    def _show_plan(self, steps, status, current: int) -> None:
        self.plan_list.clear()
        # plan b1: a position is shown when its turn comes (the order was drawn at Start), never before
        hide = self.mode in ("setup", "starting", "running")
        reveal = next((i for i in range(max(current, 0), len(steps)) if P.b1_point(steps[i])), -1) if current >= 0 else -1
        for i, step in enumerate(steps):
            state = status[i] if i < len(status) else ""
            mark = "▶" if i == current else {"done": "●", "repeated": "●", "skipped": "–"}.get(state, "○")
            length = ("≈" if step.type == P.CUFF else "") + _clock(step.duration_s)
            verdict, whole = self._qc_marks.get(step.number, ("", ""))       # of a radar step that was checked
            name = step.name
            if hide and P.b1_point(step) and i > reveal and not state:
                name = name.replace(P.b1_point(step), self.t["b1_hidden"])
            item = QtWidgets.QTreeWidgetItem([f"{mark}  {step.number}  {name}" + f" · {verdict}" * bool(verdict),
                                              length])
            item.setToolTip(0, whole)
            item.setTextAlignment(1, QtCore.Qt.AlignRight)
            colour = QtGui.QBrush(QtGui.QColor(INK if i == current or not state else MUTED))
            font = item.font(0)
            font.setBold(i == current)
            for column in (0, 1):
                item.setForeground(column, colour)
                item.setFont(column, font)
                if i == current:
                    item.setBackground(column, QtGui.QBrush(QtGui.QColor("#dce9f9")))
            self.plan_list.addTopLevelItem(item)
        if 0 <= current < len(steps):
            self.plan_list.scrollToItem(self.plan_list.topLevelItem(current))

    def _banner(self) -> None:
        if not self._warnings:
            self.l_banner.hide()
            return
        worst = max(level for level, _ in self._warnings.values())
        self.l_banner.setText("   |   ".join(text for _, text in sorted(self._warnings.values(), reverse=True)))
        self.l_banner.setStyleSheet(f"background: {RED if worst >= 2 else YELLOW}; color: {'white' if worst >= 2 else INK};"
                                    f" font-size: 14px; font-weight: 600; padding: 6px; border-radius: 4px;")
        self.l_banner.show()

    def _warn(self, key: str, on: bool, level: int, text: str, frame: int | None = None) -> None:
        """Show / clear a warning strip; with a frame the change is also written to events.csv."""
        if on == (key in self._warnings) and (not on or self._warnings[key][1] == text):
            return
        changed = on != (key in self._warnings)
        if on:
            self._warnings[key] = (level, text)
        else:
            del self._warnings[key]
        if changed and frame is not None and self.store is not None:
            step = self.runner.step.number if self.runner.step else 0
            self.store.event("warning", frame, f"{key}: {text if on else 'cleared'}", step)
        self._banner()

    def _ask(self, question: str) -> bool:
        return QtWidgets.QMessageBox.question(self, self.t["title"], question) == QtWidgets.QMessageBox.Yes

    def _say(self, text: str) -> None:
        self.l_check.setText(f"<span style='color:{RED}'>{text}</span>")

    # ------------------------------------------------------------------ set-up
    def _plan(self, seed: int | None = None) -> tuple[str, list]:
        """(name, steps) of the plan chosen in the combo box; ValueError for a bad plan file. Plan b1: the
        order of the 9 positions drawn with `seed` (Start), P1..P9 without one (the plan shown before Start)."""
        index = self.plan_box.currentIndex() if hasattr(self, "plan_box") else 0
        if self.args.plan and index == 0:
            return Path(self.args.plan).name, P.read_plan(self.args.plan)
        kind = P.BUILTIN_PLANS[index - (1 if self.args.plan else 0)]
        order = P.b1_order(seed) if kind == "b1" and seed is not None else None
        return kind, P.builtin_plan(kind, self.t, not getattr(self.args, "no_position", False), order)

    def _folder(self) -> str:
        """Name of the next session folder from the template field (ValueError for a bad template)."""
        return folder_name(self.folder_box.text().strip(), self._out(), self.fields["subject"].text())

    def _out(self) -> Path:
        """The folder the session folders go into (the set-up page; --out or the last choice fills it in)."""
        return Path(self.out_box.text().strip() or DEFAULT_OUT)

    def on_browse_out(self) -> None:
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, self.t["f_out"], str(self._out()))
        if folder:
            self.out_box.setText(folder)
            self._remember_out()

    def _remember_out(self) -> None:
        """A folder the operator chose (Browse, or typed): offered first next time the window opens without --out."""
        self._remember.setValue("out", self.out_box.text().strip())

    def _preview_folder(self) -> None:
        try:
            self.l_folder.setText(self.t["folder_preview"].format(path=self._out() / self._folder()))
        except ValueError as exc:
            self.l_folder.setText(f"<span style='color:{RED}'>{self.t['bad_folder'].format(why=exc)}</span>")

    def _gate(self, config) -> tuple:
        """(settings, config_sha256) for a radar that would be sent `config`. _Refused when the
        settings file cannot be used or the configuration is not in its list: no cfg goes to the
        radar then, by Start or by a device button."""
        t, args = self.t, self.args
        try:
            settings = S.load(self._settings_file)
        except S.SettingsError as exc:
            raise _Refused(t["settings_bad"].format(path=self._settings_file, why=exc)) from None
        sha = config_sha256(config)
        if not settings.allows(sha):
            allowed = "; ".join(f"{key[:12]}… ({what})" for key, what in settings.allowed.items())
            raise _Refused(t["cfg_refused"].format(cfg=args.cfg, sha=sha, settings=settings.path, allowed=allowed))
        return settings, sha

    def _carried(self, config) -> tuple:
        """(settings, what meta.json will say of the cfg file and the phase calibration, the line
        about that calibration, the bytes of the cfg file) for a session started now with `config`.
        _Refused when it may not be recorded: the settings file cannot be used, the configuration
        is not in its list, or --phase-calib names a calibration of another radar configuration.
        No device is touched."""
        t, args = self.t, self.args
        settings, sha = self._gate(config)
        given = getattr(args, "phase_calib", None)
        try:
            file, calib_id, folder = S.choose_calibration(sha, given, settings.calib_dir)
        except ValueError as exc:
            raise _Refused(t["calib_refused"].format(file=given, why=exc)) from None
        line = f"<b>{t['calib_none'].format(sha=sha[:12], folder=folder)}</b>" if calib_id is None else \
            t["calib_line"].format(calib_id=calib_id, file=file)
        cfg_file = Path(args.cfg).read_bytes()               # read once: file_sha256 is that of the copy kept
        return settings, {"config_file": Path(args.cfg).as_posix(), "calib_file": file, "calib_id": calib_id,
                          "file_sha256": hashlib.sha256(cfg_file).hexdigest()}, line, cfg_file

    def _preview_calibration(self) -> None:
        """The set-up page says before F5 which phase calibration a session would name, that there
        is none for this radar configuration, or why no session would be recorded."""
        try:
            line = self._carried(RadarConfig.from_file(self.args.cfg))[2]
        except _Refused as exc:
            line = f"<span style='color:{RED}'>{exc}</span>"
        except (OSError, ValueError, IndexError):
            line = ""                                            # a cfg that cannot be read: F5 says so
        self.l_calib.setText(line)

    # ------------------------------------------------------------------ device jobs (worker thread, list of CheckResult)
    def _device_job(self, message: str, job) -> None:
        if self.mode != "setup" or not self.b_check.isEnabled():
            return
        for button in self.device_buttons:
            button.setEnabled(False)
        self.l_check.setText(message)
        threading.Thread(target=lambda: self._inbox.put(("check", self._guarded(job))), daemon=True).start()

    @staticmethod
    def _guarded(job) -> list:
        from radarpipe.io.diagnostics import CheckResult, FAIL
        try:
            return job()
        except Exception as exc:
            return [CheckResult("device", FAIL, repr(exc))]

    def on_check(self) -> None:
        """Is the radar connected, and completely? USB, serial port, Ethernet profile, DCA1000, real frames."""
        self._device_job(self.t["checking"], lambda: self._run_check(stream=True))

    def on_reset(self) -> None:
        """Reset everything on the ports: programs holding them, the DCA1000 FPGA, the radar; then check."""
        self._device_job(self.t["resetting"], self._reset_devices)

    def on_private(self) -> None:
        """After every re-plug Windows puts the Ethernet adapter on the Public profile, which blocks the DCA1000."""
        self._device_job(self.t["private_asking"], lambda: system.set_private(self.t["declined"]))

    def on_uro(self) -> None:
        self._device_job(self.t["uro_asking"], lambda: system.disable_uro(self.t["declined"]))

    def on_boost(self) -> None:
        """Nothing may limit this program's share of the network: disable the Lenovo Network Boost
        filter driver for good, then prove it with the stream test."""
        self._device_job(self.t["boost_asking"], self._boost)

    def _boost(self) -> list:
        stopped = system.stop_boost(self.t["boost_stuck"], self.t["declined"])
        return stopped + [r for r in self._run_check(stream=True) if r.name != stopped[0].name]

    def _reset_devices(self) -> list:
        from radarpipe.io.reset import run_reset
        done = [r for r in run_reset() if not r.name.startswith(("USB", "Ethernet"))]     # the check repeats those
        return done + self._run_check(stream=True)

    def _options(self) -> LiveOptions:
        return LiveOptions(cli_port=self.args.port, packet_delay_us=self.args.packet_delay)

    def _radar_source(self, config) -> RadarSource:
        """The radar through the DCA1000 (radarpipe's own live source), with this program boosted."""
        self._inbox.put(("log", system.boost_process()))
        return RadarSource(config, self._options(), log=lambda message: self._inbox.put(("log", str(message))))

    def _run_check(self, stream: bool = False) -> list:
        """USB, radar serial port, Ethernet profile, DCA1000 reply, the Lenovo limiter; with
        `stream` also a few seconds of real raw-ADC frames (the buttons do that, Start does not:
        it streams anyway). The stream test sends --cfg to the radar, so a configuration that the
        settings do not allow ends as a FAIL line and the radar is not started."""
        from radarpipe.io.diagnostics import CheckResult, FAIL, PASS, run_all
        results = run_all() + [system.boost_check(self.t["boost_hint"], self.t["boost_later"])]
        if stream and not any(r.status == FAIL for r in results):
            config = RadarConfig.from_file(self.args.cfg)
            try:
                self._gate(config)
            except _Refused as exc:
                return results + [CheckResult(CFG_CHECK, FAIL, str(exc))]
            self._inbox.put(("log", self.t["checking_stream"]))
            passed, seen = stream_test(config, self._options(), log=lambda message: None)
            results.append(CheckResult(STREAM_CHECK, PASS if passed else FAIL, seen,
                                       "" if passed else self.t["stream_hint"]))
        return results

    # ------------------------------------------------------------------ Polar H10 belt: its heart rate, never the radar's
    def on_h10(self) -> None:
        """The button. Not connected: start the link (it searches, connects and reconnects by itself from then on).
        Then, and whenever it is pressed again: check for CHECK_S seconds what arrives and how it is timed. Nothing
        waits for the belt: a session starts with or without it, and every packet that comes is written."""
        if self.mode not in ("setup", "running"):
            return
        if self.h10 is None:
            self.h10 = self._make_h10(lambda text: self._inbox.put(("h10_log", str(text))))
            self.h10.start()
            self._remember.setValue("h10", "on")
            self._h10_say(self.t["h10_searching"])
            self._attach_h10()                                  # a session that runs now gets whatever comes from here on
        self.b_h10.setText(self.t["btn_h10_again"])
        self.b_h10_off.setEnabled(self.mode == "setup")         # the belt is not disconnected during a session
        self._h10_check = ("wait", time.monotonic() + H10_WAIT_S)

    def on_h10_off(self) -> None:
        if self.h10 is None or self.mode == "running":
            return
        service, self.h10, self._h10_check = self.h10, None, None
        self._remember.setValue("h10", "off")
        threading.Thread(target=service.stop, daemon=True).start()  # disconnecting takes a moment
        self.b_h10.setText(self.t["btn_h10"])
        self.b_h10_off.setEnabled(False)
        self.l_h10.hide()
        self._h10_say(self.t["h10_disconnected"])

    def _h10_say(self, text: str) -> None:
        """A line about the belt: in events.csv while a session runs, else on the status line (and, before a
        session, kept for the set-up page)."""
        if self.mode == "running" and self.store is not None:
            self.store.event("h10", self.engine.frame_now(), text, self.runner.step.number if self.runner.step else 0)
            return
        if self.mode in ("setup", "starting"):
            self._h10_lines = (self._h10_lines + [text])[-12:]
        self.l_status.setText(text)

    def _attach_h10(self) -> None:
        """A session runs and the belt's link runs: the belt's packets go into the session folder from now on
        (with those of the 30 s before, if there are any); meta.json says so."""
        if self.h10 is None or self.store is None or self.mode != "running" or self.store.meta["h10"].get("attached"):
            return
        try:
            self.store.meta["h10"] = self.h10.attach(self.store.path)
        except OSError as exc:
            return self._h10_say(self.t["h10_attach_failed"].format(why=exc))
        self.store.write_meta()
        self._h10_say(self.t["h10_attached"].format(folder=self.store.path.name, link=self.store.meta["h10"]["link_when_attached"]))

    def _live_frame_clock(self):
        """The radar's frame clock from the newest 30 s of frames while a session runs; else None."""
        if self.mode != "running" or self.engine is None:
            return None
        recent = list(self.engine.recent_arrivals)
        try:
            return FrameClock([r[0] for r in recent], [r[1] for r in recent], 1.0 / self.engine.fps) if len(recent) >= 200 else None
        except Exception:
            return None

    def _show_h10(self) -> None:
        """Every tick: the belt's line in the top bar, and the check the button started."""
        if self.h10 is None:
            return
        ok, _ = self.h10.ready()
        self.l_h10.setText(self.h10.text())
        self.l_h10.setStyleSheet(f"font-size: 12px; color: {GREEN if ok else YELLOW}; border: none;")
        self.l_h10.show()
        if self._h10_check is None:
            return
        phase, until = self._h10_check
        if phase == "wait" and ok:
            self._h10_check = ("measure", time.monotonic() + CHECK_S)
            self._h10_say(self.t["h10_measuring"].format(s=CHECK_S))
        elif time.monotonic() >= until:                         # the check is over, or no packet came in H10_WAIT_S
            self._h10_check = None
            lines = check_lines(self.h10.check(CHECK_S, self._live_frame_clock() if phase == "measure" else None))
            for line in lines:
                self._h10_say(line)
            if self.mode == "setup":
                self.l_check.setText("<br>".join(html.escape(line) for line in self._h10_lines))

    def _show_check(self, results: list) -> bool:
        colours = {"PASS": GREEN, "WARN": YELLOW, "FAIL": RED}
        lines = [f"<b style='color:{colours.get(r.status, INK)}'>{r.status}</b>&nbsp; {r.name}: {r.detail}"
                 + (f"<br>&nbsp;&nbsp;&nbsp;&nbsp;<span style='color:{INK_2}'>→ {r.hint}</span>" if r.hint else "")
                 for r in results]
        ready = not any(r.status == "FAIL" for r in results)
        if not ready or any(r.name == STREAM_CHECK for r in results):      # 'ready' only after the full check
            lines.append(f"<b>{self.t['check_ok'] if ready else self.t['check_fail']}</b>")
        self.l_check.setText("<br>".join(lines))
        return ready

    # ------------------------------------------------------------------ start
    def start(self) -> None:
        """F5: decide whether the session may be recorded (allowed radar configuration, fitting
        phase calibration), then check the device, bring the radar up and run the plan from the
        first frame. A refusal comes before any device is touched and leaves no folder."""
        if self.mode != "setup":
            return
        t, args = self.t, self.args
        info = {key: w.currentText() if isinstance(w, QtWidgets.QComboBox) else w.text().strip()
                for key, w in self.fields.items()}
        if not info["subject"]:
            return self._say(t["bad_subject"])
        try:
            folder = self._folder()
        except ValueError as exc:
            return self._say(t["bad_folder"].format(why=exc))
        seed = secrets.randbits(32)                          # plan b1: this participant's order of the 9 positions
        try:
            name, steps = self._plan(seed)
            config = RadarConfig.from_file(args.cfg)
            settings, carried, line, cfg_file = self._carried(config)
        except _Refused as exc:
            return self._say(str(exc))
        except (OSError, ValueError, IndexError) as exc:
            return self._say(t["bad_plan"].format(why=exc))
        self.l_calib.setText(line)
        typed = info["distance_cm"]
        for key in ("distance_cm", "radar_height_cm", "radar_tilt_deg"):
            info[key] = _number(info[key])
        lo, hi = self._limits[:2]
        if typed and not (info["distance_cm"] is not None and lo <= info["distance_cm"] <= hi):
            return self._say(t["bad_distance"].format(typed=typed, lo=lo, hi=hi))     # e.g. metres typed as cm
        info.update(plan=name, cfg=str(args.cfg), lang=args.lang, background_recording=True, folder=folder,
                    folder_template=self.folder_box.text().strip(),
                    position_limits={"distance_cm": list(self._limits[:2]), "angle_deg": self._limits[2]})
        self._distance_cm = info["distance_cm"] or 0.0
        self._laser_m = None if info["distance_cm"] is None else round(info["distance_cm"] / 100, 4)
        self._qc_throttle_s = settings.qc_throttle_s
        meta = {**carried, "subject_id": info["subject"], "protocol": P.protocol(name), "distance_m": self._laser_m,
                "cuff_arm": ARMS[self.fields["cuff_arm"].currentIndex()], "screen_hidden": self.c_hidden.isChecked(),
                "operator": info["operator"], "omron_entry": "after the session (paper)" if self._later else "at once",
                "omron_guard_s": P.CUFF_GUARD_S if self._later else None}
        if any(P.b1_point(s) for s in steps):
            meta["b1"] = {"seed": seed, "order": [P.b1_point(s) for s in steps if P.b1_point(s)], "radar_s": P.B1_RADAR_S,
                          "points_cm": {k: {"x": x, "y": y} for k, (x, y) in P.B1_POINTS.items()},
                          "y_positive": "participant's right"}
        if info["operator"]:
            self._remember.setValue("operator", info["operator"])
        root = self._out()
        root.mkdir(parents=True, exist_ok=True)
        need = sum(s.duration_s for s in steps) * config.frame_rate_hz * config.bytes_per_frame
        free = shutil.disk_usage(root).free
        if free < 2 * need:
            return self._say(t["disk_low_start"].format(free=free / 1e9, need=need / 1e9))
        self.mode = "starting"
        for button in (self.b_start, *self.device_buttons):
            button.setEnabled(False)
        self.l_rec.setText(t["rec_starting"])
        self.l_check.setText(t["rec_starting"] if args.no_check else t["checking"])
        threading.Thread(target=self._bring_up, args=(config, info, steps, meta, cfg_file), daemon=True).start()

    def _bring_up(self, config, info: dict, steps: list, meta: dict, cfg_file: bytes) -> None:
        """Worker thread (the radar takes seconds to boot): no Qt calls here, results go to the inbox.
        `meta`: what meta.json says of the session besides what the store itself knows; `cfg_file`:
        the bytes of the cfg file that `meta` hashed, kept in the session folder."""
        args = self.args
        if not args.no_check:
            results = self._guarded(self._run_check)
            self._inbox.put(("check", results))
            if any(r.status == "FAIL" for r in results):
                return self._inbox.put(("failed", ""))
        source = self._make_source(config)
        store = SessionStore(self._out(), info["folder"], config, info, steps, {**meta, "source": source.label}, cfg_file)
        engine = Engine(source, Processor(config), store)
        try:
            engine.start()
        except Exception as exc:
            engine.stop()
            if isinstance(source, RadarSource):
                quiet_radar()
            shutil.rmtree(store.path, ignore_errors=True)        # nothing was recorded: leave no empty session
            return self._inbox.put(("failed", f"{type(exc).__name__}: {exc}"))
        store.meta["firmware"] = getattr(source, "firmware", "")
        store.meta["chest_gate_m"] = list(engine.processor.gate_m)
        self._inbox.put(("started", (engine, store, steps)))

    def _poll_inbox(self) -> None:
        while True:
            try:
                kind, value = self._inbox.get_nowait()
            except queue.Empty:
                return
            if kind == "check":
                self._show_check(value)
                if self.mode == "setup":
                    for button in self.device_buttons:
                        button.setEnabled(True)
            elif kind == "log" and self.mode in ("setup", "starting"):
                self.l_status.setText(value)
            elif kind == "h10_log":
                self._h10_say(value)
            elif kind == "h10_done":                             # h10/hr.csv and h10/sync.json of the session are built
                folder, result = value
                self.l_status.setText(f"{folder.name}: {describe_h10(result)}")
            elif kind == "failed":
                self.mode = "setup"
                for button in (self.b_start, *self.device_buttons):
                    button.setEnabled(True)
                self._preview_folder()
                self.l_rec.setText(self.t["rec_off"])
                if value:
                    self._say(self.t["start_failed"].format(why=value))
            elif kind == "started":
                self.engine, self.store, steps = value
                self._attach()
                self._qc_marks = {}
                self.qc = Q.LiveQC(self.store, steps, self._laser_m, lambda *answer: self._inbox.put(("qc", answer)),
                                   self._qc_throttle_s) if self._live_qc else None
                self.runner = P.PlanRunner(steps, self.engine.fps,
                                           _Sink(self.store, self.sounds, self._step_done, self._reading), self._later)
                self.l_session.setText(f"   {self.store.path.name} · {self.t['plan_of'].format(plan=self.store.info['plan'])}")
                self.mode, self._waiting_first = "running", True
                self._b1 = any(P.b1_point(s) for s in steps)
                for grid in self.b1_grids:
                    grid.setVisible(self._b1)
                if self.h10 is not None:                         # never a reason not to record: only said, so that it is known
                    self.b_h10_off.setEnabled(False)
                    self._attach_h10()
                    ready, why = self.h10.ready()
                    if not ready:
                        self._h10_say(self.t["h10_not_ready"].format(why=why))
                self.nav.show()
                self.stack.setCurrentIndex(1)
                self.l_prompt.setText(self.t["rec_starting"])
            elif kind == "qc":
                self._qc("result", *value)

    # ------------------------------------------------------------------ live QC of the radar steps
    def _call_back(self) -> None:
        """A long radar step has ended: beep until the operator, away from the screen, presses anything."""
        self._alarm_at = time.perf_counter()
        self._alarm_end = self._alarm_at + ALARM_MAX_S
        self._warn("call_back", True, 1, self.t["w_call_back"])

    def _quiet(self) -> None:
        """Any key or button of the operator: the beeping stops."""
        if self._alarm_at is not None:
            self._alarm_at = self._alarm_end = None
            self._warn("call_back", False, 1, "")

    def _step_done(self, row: dict) -> None:
        """The plan runner left a step: its row of steps.csv. A radar step that was recorded to its
        end is checked (never an aborted or skipped one: those end as "skipped")."""
        self.store.step_done(row)
        if row["type"] == P.RADAR and row["status"] in ("done", "repeated") and                 row["frame_end"] - row["frame_start"] >= ALARM_MIN_S * self.engine.fps:
            self._call_back()
        if row["type"] == P.RADAR and row["status"] in ("done", "repeated"):
            self._qc("step_done", row)

    def _reading(self, row: dict) -> None:
        """An Omron reading, or a failed attempt (no numbers): its row of bp_readings.csv. The pulse
        rate of a reading completes the heart-rate check of the radar step before it."""
        if self._later and row["note"] != "failed":        # the radar's heart rate when the Omron showed its numbers
            snap = self.engine.snapshot
            heart = snap.heart_bpm if snap is not None and "loss" not in self._warnings else None
            if heart is not None:
                row = {**row, "note": f"{row['note']}; radar_hr={heart:.0f}"}
            self._entered = False
        self.store.reading(row)
        if row["pr"] != "":
            self._qc("reading", row["step"], row["pr"])

    def _qc(self, tell: str, *what) -> None:
        """Pass something on to the live QC (`tell`: one of its methods) and show what it says now.
        The QC never stops the recording: whatever goes wrong here ends as its line."""
        if self.qc is None:
            return
        try:
            if getattr(self.qc, tell)(*what) is not False:       # False: an answer nobody waits for
                self._show_qc()
        except Exception as exc:
            self._qc_text(f"QC: {type(exc).__name__}: {exc}", "error")

    def _qc_text(self, text: str, state: str) -> None:
        self.l_qc.setText(text)
        self.l_qc.setStyleSheet(f"font-size: 13px; font-weight: 600; color: {QC_COLOURS[state]}; border: none;")
        self.l_qc.setVisible(bool(text))

    def _show_qc(self) -> None:
        """The live QC has something new: the line of the radar step that ended last, under the
        step panel while the following steps run, and the verdicts in the plan list."""
        t, newest = self.t, self.qc.latest_row()
        self._qc_marks = {row["step"]: (Q.mark(row, t), Q.line(row, t)) for row in self.qc.rows()}
        if newest is not None:
            unsaved = f"   ·   {t['qc_file'].format(why=self.qc.failed)}" if self.qc.failed else ""
            self._qc_text(Q.line(newest, t) + unsaved, Q.verdict(newest))
        self._show_plan(self.runner.steps, self.runner.status, self.runner.index if self.mode == "running" else -1)

    # ------------------------------------------------------------------ the 25 Hz tick
    def _tick(self) -> None:
        self._poll_inbox()
        self._show_h10()
        if self.mode == "running":
            engine = self.engine
            if self._waiting_first:
                if engine.latest_frame < 0:
                    return
                self._waiting_first = False
                self.runner.start(engine.frame_now())
            frame = engine.frame_now()
            self.runner.tick(frame)
            self._refresh(frame)
            if self.mode != "running":                           # a finished plan has just ended the session
                return
            step = self.runner.step.number if self.runner.step else 0
            while not engine.processor.events.empty():
                kind, at, text = engine.processor.events.get()
                self.store.event(kind, at, text, step)
                if kind == "angle_zero":
                    self._zero()
            now = time.perf_counter()
            if now - self._quality_at >= QUALITY_S:
                self._quality_at = now
                self._quality(frame, now)
                if self.mode != "running":
                    return
            if self._alarm_at is not None and now >= self._alarm_at:
                self.sounds.play("alarm")
                self._alarm_at = now + ALARM_EVERY_S if now < self._alarm_end else None
            if now - self._meta_at >= META_S:
                self._meta_at = now
                self.store.write_meta()
            if self.stack.currentIndex() == 2:
                self.raw.show_snapshot(engine.snapshot, hide_rates="loss" in self._warnings)
            elif self.position_page is not None and self.stack.currentWidget() is self.position_page:
                self._show_position(self._place_now(), now)
            self._feed_explorer()
        elif self.mode == "review":
            self._review_tick()
            self._feed_explorer()

    def _refresh(self, frame: int) -> None:
        t, view = self.t, self.runner.view(frame)
        key = (view["index"], view["phase"], view["paused"], tuple(self.runner.status))
        if key != self._shown:
            self._shown = key
            self._show_step(view)
        phase = view["phase"]
        if self.stack.currentIndex() == 1 and phase == P.RUN:
            self.l_clock.setText(_clock(view["clock_s"]))
        elif self.stack.currentIndex() == 2:
            self.l_rclock.setText(str(view["count"]) if view["count"] else _clock(view["clock_s"]))
        elif self.stack.currentIndex() == 3:
            self.l_ctimer.setText(t["cuff_timer"].format(clock=_clock(view["clock_s"]))
                                  if phase in (P.INFLATE, P.ENTRY) else "")
        self.l_rec.setText("●  " + t["rec_on"].format(clock=_clock(frame / self.engine.fps)))
        if phase == P.DONE and self._auto_end_at is not None:    # nobody has to remember to stop the radar
            left = self._auto_end_at - time.perf_counter()
            self.l_sub.setText(t["auto_end"].format(s=max(0, math.ceil(left))))
            if left <= 0:
                self.store.event("auto_end", frame, f"plan finished {AUTO_END_S:g} s ago")
                self._finish()

    def _keep_recording(self) -> None:
        """The plan is finished but the operator wants the radar to go on (until F8)."""
        self._auto_end_at = None
        self.l_sub.setText(self.t["plan_done_sub"])

    def _show_step(self, view: dict) -> None:
        """A step or phase changed: choose the panel and its texts."""
        t, phase, kind = self.t, view["phase"], view["type"]
        self._show_plan(self.runner.steps, self.runner.status, view["index"])
        head = t["step_of"].format(i=view["index"] + 1, n=view["total"], name=view["name"])
        self._warn("paused", view["paused"], 1, t["paused"])
        self.b_pause.setText(t["btn_resume"] if view["paused"] else t["btn_pause"])
        processor = self.engine.processor                    # the chest is tracked while it matters: a radar
        processor.want_rates = kind in (P.RADAR, P.CUFF)     # segment (sit-still and distance warnings, rates), an
        processor.active = processor.want_rates or kind == P.POSITION    # Omron reading (radar heart rate beside
        #                                                      its PR) and the set-up check
        if kind != P.POSITION:
            processor.zero_wanted = False                    # asked for on the set-up page, not taken there: dropped
        self.done_row.setVisible(phase == P.DONE)
        self._auto_end_at = time.perf_counter() + AUTO_END_S if phase == P.DONE else None
        if self._b1:
            now, done = self._b1_state(view["index"])
            for grid in self.b1_grids:
                grid.show_points(now, done)
        if phase == P.DONE:
            self.stack.setCurrentIndex(1)
            for label, text in ((self.l_step, ""), (self.l_clock, "✓"), (self.l_prompt, t["plan_done"]),
                                (self.l_sub, t["plan_done_sub"])):
                label.setText(text)
        elif kind == P.POSITION:
            if self.position_page is None:
                self.position_page = self._position_page()
                self.stack.addWidget(self.position_page)
            self.stack.setCurrentWidget(self.position_page)
            self.l_pstep.setText(head)
            self.l_pprompt.setText(view["prompt"])
            self._placed = self._place_since = self._place_drawn = None
        elif kind == P.RADAR:
            self.stack.setCurrentIndex(2)
            self.l_rstep.setText(head)
            words = {P.WAIT: t["radar_wait"], P.COUNT: t["radar_count"], P.RECORD: t["radar_record"]}[phase]
            self.l_rprompt.setText(f"{words}   ·   {view['prompt']}" if view["prompt"] else words)
            self.b_radar.setEnabled(phase == P.WAIT)
        elif kind == P.CUFF:
            self.stack.setCurrentIndex(3)
            self.l_cstep.setText(head)
            later = "_later" if self._later else ""
            prompt, sub = {P.WAIT: (view["prompt"] or t["cuff_wait"], t["cuff_wait_sub" + later]),
                           P.INFLATE: (t["cuff_inflate"], t["cuff_inflate_sub" + later].format(s=P.CUFF_GUARD_S)),
                           P.ENTRY: (t["cuff_entry"], t["cuff_entry_sub"])}[phase]
            self.l_cprompt.setText(prompt)
            self.l_csub.setText(sub)
            for field in self.cuff_fields:
                field.setEnabled(phase == P.ENTRY)
                if phase == P.WAIT:
                    field.clear()
            if phase == P.WAIT:
                self.l_cmsg.setText("")
                self._unusual = None
                self.setFocus()
            elif phase == P.ENTRY:
                self.cuff_fields[0].setFocus()
        else:
            self.stack.setCurrentIndex(1)
            for label, text in ((self.l_step, head), (self.l_prompt, view["prompt"]), (self.l_sub, t["auto_next"])):
                label.setText(text)

    def _quality(self, frame: int, now: float) -> None:
        """Twice a second: the data-quality checks and the ADC SIGNAL numbers. A warning never
        stops the recording; only a nearly full disk does."""
        t, store, engine, runner = self.t, self.store, self.engine, self.runner
        snap = engine.snapshot
        no_data = now - engine.last_arrival > NO_DATA_S
        self._warn("no_data", no_data, 2, t["w_no_data"], frame)
        self.l_rec.setStyleSheet(f"font-size: 14px; font-weight: 600; color: {RED if no_data else INK}; border: none;")
        self._warn("writer", engine.failed is not None, 2, t["w_writer"].format(why=engine.failed), frame)
        lost = store.missing_bytes + store.skipped_frames * store.bpf
        if lost != self._loss_seen:
            self._loss_seen = lost
            store.event("warning", frame, f"data_loss: {lost} bytes missing so far ({store.lossy_frames} damaged, "
                                          f"{store.skipped_frames} skipped frames)", runner.step.number if runner.step else 0)
        got, want = store.last_index + 1, store.expected_frames()
        self._warn("frames", want > 10 * engine.fps and abs(got - want) > FRAME_COUNT_LIMIT * want, 2, t["w_frames"], frame)
        free = store.free_bytes()
        rest = sum(s.duration_s for s in runner.steps[max(runner.index, 0):]) * engine.fps * store.bpf
        self._warn("disk", free < 2 * rest, 1, t["w_disk"].format(free=free / 1e9), frame)
        self.l_status.setText(t["status"].format(got=got, want=want, missing=lost, free=free / 1e9)
                              + (f"   |   plots: {engine.problem}" if engine.problem else ""))
        self._rate.append((now, store.frames))
        rate = (self._rate[-1][1] - self._rate[0][1]) / max(self._rate[-1][0] - self._rate[0][0], 1e-3)
        losing = snap is not None and snap.loss > LOSS_LIMIT
        clipping = snap is not None and snap.saturation > SATURATION_LIMIT
        state, colour = (t["adc_none"], RED) if no_data else (t["adc_loss"], RED) if losing else \
            (t["adc_clip"], YELLOW) if clipping else (t["adc_ok"], GREEN)
        self.raw.show_signal(state, colour, f"{rate:.0f} Hz", f"{store.skipped_frames + store.lossy_frames:,}",
                             _clock(frame / engine.fps), f"{got * store.bpf / 1e9:.2f} GB")
        if snap is not None and not no_data:
            engine.processor.wide_band = runner.condition == "recovery"
            ref, found = self._distance_cm, snap.bin >= 0 and not self._at_position()
            kind_is_radar = runner.step is not None and runner.step.type == P.RADAR
            self._warn("saturation", clipping, 1, t["w_saturation"].format(value=snap.saturation), frame)
            self._warn("distance", found and ref > 0 and abs(snap.range_cm - ref) > DISTANCE_LIMIT_CM, 1,
                       t["w_distance"].format(now=snap.range_cm, ref=ref), frame)
            self._warn("loss", losing, 2, t["w_loss"], frame)
            moving = runner.phase == P.RECORD and snap.motion in ("moderate", "strong")
            self._warn("motion", moving, 1, f"{t['sit_still']} · " + t["w_motion"].format(level=t["motion"][snap.motion]), frame)
            if moving and now - self._cue_at > MOTION_CUE_S:
                self._cue_at = now
                self.sounds.play("chime")
            # the radar has not seen the heartbeat for a while (SP heart-rate chains only, process.WEAK_*): set the
            # subject up again (posture, the cuff arm in front of the chest, loose clothes) rather than record on
            self._warn("heart_weak", snap.heart_weak and kind_is_radar, 1, t["w_heart_weak"], frame)
            # somebody or something else in range. The processor writes intruder_start / intruder_end to
            # events.csv whenever it tracks; the strip is shown while a radar step is on (during an Omron
            # reading the cuff arm and the operator are expected to move)
            crowded = found and snap.intruder and kind_is_radar
            if crowded and "intruder" not in self._warnings:
                self.sounds.play("chime")
            self._warn("intruder", crowded, 2, t["w_intruder"].format(
                other=snap.other_m if crowded else 0.0, subject=snap.range_m if crowded else 0.0,
                side=t["side_front"] if snap.other_m < snap.range_m else t["side_back"]))
            if self.b_lock.isChecked() != snap.locked:
                self.b_lock.setChecked(snap.locked)
        if free < DISK_STOP_BYTES:
            self._finish(t["w_disk_stop"])

    # ------------------------------------------------------------------ the set-up check
    def _place_checks(self, snap) -> tuple[dict, list]:
        """({row: passed}, what is wrong) for a snapshot: distance and direction against the limits.
        An angle counts only when the board has a zero for it and the antennas see one clear reflector."""
        t, (lo, hi, deg) = self.t, self._limits
        found = snap is not None and snap.bin >= 0 and np.isfinite(snap.fine_m)
        if not found:
            return {"pos_distance": False, "pos_side": False, "pos_up": False}, [t["pos_none"]]
        cm, clear, zero = round(snap.fine_m * 100, 1), snap.coherence >= COHERENCE_MIN, bool(calibration.active().phase_deg)
        checks = {"pos_distance": lo <= cm <= hi, "pos_side": clear and zero and abs(round(snap.azimuth_deg, 1)) <= deg,
                  "pos_up": clear and zero and abs(round(snap.elevation_deg, 1)) <= deg}       # judged as shown
        wrong = [t["pos_far"].format(cm=math.ceil(cm - hi))] if cm > hi else \
            [t["pos_near"].format(cm=math.ceil(lo - cm))] if cm < lo else []
        if not (checks["pos_side"] and checks["pos_up"]):
            wrong.append(t["pos_unclear"] if not clear else t["pos_no_zero"] if not zero else t["pos_angle"])
        return checks, wrong

    def _place_text(self, snap) -> str:
        """One line for events.csv and meta.json: what was measured and what was asked for."""
        lo, hi, deg = self._limits
        if snap is None or snap.bin < 0 or not np.isfinite(snap.fine_m):
            return f"no chest found; limits {lo:g}-{hi:g} cm, +-{deg:g} deg"
        return (f"{snap.fine_m * 100:.1f} cm, horizontal {snap.azimuth_deg:+.1f} deg, vertical {snap.elevation_deg:+.1f} deg, "
                f"coherence {snap.coherence:.2f}, angle zero {'set' if calibration.active().phase_deg else 'not set'}; "
                f"limits {lo:g}-{hi:g} cm, +-{deg:g} deg")

    def _place_now(self):
        """The newest snapshot while the radar is sending; None when the last one is older than STALE_S
        (a stream that stopped must not leave the last "in position" standing)."""
        snap = self.engine.snapshot
        return snap if snap is not None and self.engine.frame_now() - snap.frame <= STALE_S * self.engine.fps else None

    def _show_position(self, snap, now: float) -> None:
        """The set-up page, on every new snapshot (four a second; None = no data now): the three numbers
        green or red, and whether the position has held long enough for Space."""
        drawn = snap if snap is not None else False
        if drawn is self._place_drawn:
            return
        self._place_drawn, t = drawn, self.t
        checks, wrong = self._place_checks(snap)
        found = snap is not None and snap.bin >= 0 and np.isfinite(snap.fine_m)
        clear, zero = found and snap.coherence >= COHERENCE_MIN, bool(calibration.active().phase_deg)
        shown = {"pos_distance": f"{snap.fine_m * 100:.1f} cm" if found else "--",
                 "pos_side": f"{snap.azimuth_deg:+.1f}°" if clear else "--",
                 "pos_up": f"{snap.elevation_deg:+.1f}°" if clear else "--"}
        for key, label in self.place.items():
            colour = GREEN if checks[key] else YELLOW if key != "pos_distance" and clear and not zero else RED
            label.setText(shown[key])
            label.setStyleSheet(f"font-size: 56px; font-weight: 600; color: {colour}; border: none;")
        paused = self.runner.paused_at is not None
        good = all(checks.values()) and not paused               # the 3 s start again after a pause
        self._place_since = (self._place_since or now) if good else None
        left = POSITION_HOLD_S - (now - self._place_since) if good else None
        self._placed = snap if good and left <= 0 else None
        text, colour = (t["paused"], INK) if paused else (t["pos_wrong"].format(what=" · ".join(wrong)), RED) if not good else \
            (t["pos_ok"], GREEN) if left <= 0 else (t["pos_hold"].format(s=math.ceil(left)), INK)
        self.l_place.setText(text)
        self.l_place.setStyleSheet(f"font-size: 22px; font-weight: 600; color: {colour}; border: none;")
        note = calibration.active().note
        if now >= self._zero_told:                               # "saved to ..." stays readable for a while
            self.l_place_sub.setText(t["pos_cal"].format(note=note or self._zero_file.name) if zero else t["pos_uncal"])
        self.b_begin.setEnabled(not paused)                      # never held back: the position is only written down
        self.b_zero.setEnabled(bool(found))                      # also over a zero that turned out wrong

    def _position_done(self) -> None:
        """Space (or Next) on the set-up page: on to the measurement at once, wherever the chest is. In position
        (green now, or held for POSITION_HOLD_S): position_ok. Not in position: no question, the measurement starts
        all the same; events.csv gets position_override with what was measured and what was wrong, meta.json
        position.passed = false, and the step counts as skipped."""
        if self._placed is not None and self._place_now() is None:
            self._placed = self._place_since = None
        snap = self._placed if self._placed is not None else self._place_now()
        checks, wrong = self._place_checks(snap)
        if self._placed is not None or all(checks.values()):
            self._keep_position(snap, True)
            self._act("position_ok", self._place_text(snap))
            return
        self.store.event("position_override", self.engine.frame_now(), f"{self._place_text(snap)}; {' · '.join(wrong)}",
                         self.runner.step.number)
        self._keep_position(snap, False)
        self._act("skip")

    def _keep_position(self, snap, passed: bool) -> None:
        """Write the position the measurement starts from to meta.json; later distance warnings refer to it
        (they compare the centre of the tracked range bin, so that is what is kept for them)."""
        found = snap is not None and snap.bin >= 0 and np.isfinite(snap.fine_m)
        if found:
            self._distance_cm = round(snap.range_cm, 1)
        self.store.meta["position"] = {
            "passed": passed, "limits": {"distance_cm": list(self._limits[:2]), "angle_deg": self._limits[2]},
            "angle_zero_set": bool(calibration.active().phase_deg),
            **({"distance_cm": round(snap.fine_m * 100, 1), "horizontal_deg": round(snap.azimuth_deg, 1),
                "vertical_deg": round(snap.elevation_deg, 1), "coherence": round(snap.coherence, 2)} if found else {})}
        self.store.write_meta()

    def on_zero(self) -> None:
        """The operator says the radar is square to the chest now: the direction measured next becomes 0 / 0."""
        snap = self._place_now() if self._at_position() else None
        if snap is not None and snap.bin >= 0 and self._confirm(self.t["ask_zero"]):
            self.engine.processor.zero_wanted = True

    def _zero(self) -> None:
        """The processor has measured the phases for the new zero: keep them for this and later sessions."""
        old = calibration.active()
        new = calibration.Calibration(old.range_bias_m, dict(self.engine.processor.zero),
                                      f"set in the Recorder on {datetime.now():%Y-%m-%d %H:%M}, session {self.store.path.name}")
        new.save(self._zero_file)
        calibration.use(new)
        self._place_since = self._place_drawn = None
        if self.position_page is not None:
            self._zero_told = time.perf_counter() + ZERO_TOLD_S
            self.l_place_sub.setText(self.t["pos_zero_done"].format(path=self._zero_file.resolve()))

    # ------------------------------------------------------------------ keys and buttons
    def eventFilter(self, obj, event) -> bool:
        """R and P typed into a number field are commands, not text."""
        if event.type() == QtCore.QEvent.KeyPress and obj in self.cuff_fields:
            slot = {QtCore.Qt.Key_R: self.on_retry, QtCore.Qt.Key_P: self.on_pause}.get(event.key())
            if slot:
                slot()
                return True
        return super().eventFilter(obj, event)

    def _act(self, method: str, *extra):
        """Call a plan-runner method at the current frame, then redraw."""
        if self.mode != "running" or self.runner.phase == P.IDLE:
            return None
        frame = self.engine.frame_now()
        result = getattr(self.runner, method)(frame, *extra)
        self._refresh(frame)
        return result

    def on_space(self) -> None:
        if self._alarm_at is not None:                           # the operator has come back: this Space only
            self._quiet()                                        # silences the beeping, it is not START on the Omron
            return
        if self.mode == "review":
            source = self.engine.source
            source.paused = not source.paused
            self.b_play.setText(self.t["play"] if source.paused else self.t["stop"])
        elif self._at_position():
            if self.runner.paused_at is None:
                self._position_done()
        else:
            self._act("space")

    def _at_position(self) -> bool:
        return self.mode == "running" and self.runner.step is not None and self.runner.step.type == P.POSITION

    def on_skip(self) -> None:
        self._quiet()
        if self._at_position():                                 # Next on the set-up page is Space
            if self.runner.paused_at is None:
                self._position_done()
            return
        self._act("skip")

    def on_back(self) -> None:
        self._quiet()
        self._act("back")

    def on_pause(self) -> None:
        self._quiet()
        self._act("pause")

    def on_retry(self) -> None:
        self._act("retry")

    def on_note(self) -> None:
        if self.mode == "running":
            frame = self.engine.frame_now()                      # the mark is the key press, not the end of typing
            text, ok = QtWidgets.QInputDialog.getText(self, self.t["title"], self.t["ask_note"])
            if ok:
                self.runner.note(frame, text.strip())

    def on_enter(self) -> None:
        """Enter in a number field: next empty field, or save when all three are filled."""
        if self.mode != "running" or self.runner.phase != P.ENTRY:
            return
        empty = [field for field in self.cuff_fields if not field.text()]
        if empty:
            stuck = QtWidgets.QApplication.focusWidget() in empty          # Enter pressed in a field still empty
            empty[0].setFocus()
            return self.l_cmsg.setText(self.t["err_fields"] if stuck else "")
        values = tuple(int(field.text()) for field in self.cuff_fields)
        snap = self.engine.snapshot
        heart = snap.heart_bpm if snap is not None and "loss" not in self._warnings else None
        note = "" if heart is None else f"radar_hr={heart:.0f}" + (
            f" differs from PR by more than {PR_LIMIT_PER_MIN:g}" if abs(heart - values[2]) > PR_LIMIT_PER_MIN else "")
        problem = self._act("save_reading", *values, values == self._unusual, note)
        self._unusual = values if problem == "warn_unusual" else None
        if problem:
            self.l_cmsg.setText(self.t[problem])
        else:
            self.l_status.setText(self.t["saved"].format(sbp=values[0], dbp=values[1], pr=values[2]))
            self._readings.append(f"{_clock(self.engine.frame_now() / self.engine.fps)}   {values[0]}/{values[1]} mmHg   "
                                  f"PR {values[2]} /min   {note}")
            self._attach()

    def on_explorer(self) -> None:
        """F7: open / close the pipeline explorer. Its pictures are computed only while it is open. In a review
        it is part of the window (`_embed_explorer`) and stays open."""
        if self.mode == "review":
            return
        if self.explorer is None:
            self.explorer = PipelineWindow(f"{self.t['title']} · pipeline explorer")
        self.explorer.setVisible(not self.explorer.isVisible())
        self._attach()

    def _embed_explorer(self, inside: bool) -> None:
        """Review: the pipeline explorer in the window, in place of the numbers. Otherwise a window of its own (F7)."""
        if inside:
            if self.explorer is None:
                self.explorer = PipelineWindow(f"{self.t['title']} · pipeline explorer")
            self.explorer.setParent(self.radar_page, QtCore.Qt.Widget)
            self.explorer_slot.addWidget(self.explorer)
            self.raw.hide()
            self.explorer.show()
        elif self.explorer is not None and self.explorer.parent() is not None:
            self.explorer_slot.removeWidget(self.explorer)
            self.explorer.hide()
            self.explorer.setParent(None, QtCore.Qt.Window)
            self.explorer.resize(1080, 720)
            self.raw.show()

    def _attach(self) -> None:
        """Give the explorer the processor of the session that runs (or is reviewed) now."""
        if self.explorer is not None:
            self.explorer.readings = "\n".join(self._readings)
            self.explorer.attach(self.engine.processor if self.engine is not None and self.mode != "finished" else None)

    def _feed_explorer(self) -> None:
        open_ = self.explorer is not None and self.explorer.isVisible()
        if self.b_explorer.isChecked() != open_:
            self.b_explorer.setChecked(open_)
        if open_:
            self.explorer.show_snapshot(self.engine.snapshot)

    def on_lock(self) -> None:
        """Keep the chest bin the program has now (or let it choose again)."""
        snap = self.engine.snapshot if self.engine is not None else None
        if snap is not None and snap.bin >= 0:
            self.engine.processor.lock_bin(None if snap.locked else snap.bin)
        self.b_lock.setChecked(bool(snap is not None and not snap.locked and snap.bin >= 0))

    def _nudge(self, step: int) -> None:
        """Move the chest bin by hand (and lock it there)."""
        snap = self.engine.snapshot if self.engine is not None else None
        if snap is not None and snap.bin >= 0:
            self.engine.processor.lock_bin(snap.bin + step)

    def on_finish(self) -> None:
        self._quiet()
        if self.mode == "running" and self._confirm(self.t["ask_finish"]):
            self._finish()

    def _finish(self, reason: str = "") -> None:
        """Close the session: last step row, radar stop, files closed."""
        self._quiet()
        frame = self.engine.frame_now()
        if reason:
            self.store.event("warning", frame, reason)
        if self.runner.phase != P.IDLE:
            self.runner.finish(frame)
        attached = self.h10 is not None and self.store.meta["h10"].get("attached")
        if attached:                                             # in events.csv while it is still open
            self.store.event("h10", frame, self.t["h10_post"].format(s=POST_ROLL_S))
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            self.engine.stop()
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
        if self.qc is not None:
            self.qc.write()                                      # the table as it stands; a check still running adds its row
        if attached:                                             # the belt reports a beat about 2.3 s late: keep a few seconds more
            self.h10.detach(self.store.path, done=lambda result, folder=self.store.path: self._inbox.put(("h10_done", (folder, result))))
        self.mode, self._auto_end_at = "finished", None
        self.done_row.hide()
        self._attach()
        self._warnings.clear()
        self._banner()
        self.nav.hide()
        self._show_plan(self.runner.steps, self.runner.status, -1)
        self.stack.setCurrentIndex(1)
        self.l_rec.setText(self.t["rec_done"])
        for label, text in ((self.l_step, reason), (self.l_clock, "✓"), (self.l_prompt, self.t["finished"]),
                            (self.l_sub, self.t["finished_sub"].format(path=self.store.path))):
            label.setText(text)
        if self._later and any(row["note"] != "failed" for row in self.store.readings):
            self._show_entry()                                   # the numbers written on paper
        self.after_row.show()

    def _missing(self) -> int:
        """Omron measurements of the session that ended that still have no numbers."""
        if self.store is None or self._entered:
            return 0
        try:                                                     # the Data Review may have filled them in meanwhile
            rows = load_session(self.store.path).readings
        except (OSError, ValueError, KeyError):
            rows = self.store.readings
        return sum(1 for row in rows if row["note"] != "failed" and row["sbp"] in ("", None))

    def on_home(self) -> None:
        """After a session, or from the review of a recorded session: back to the set-up page. The fields keep what
        was typed; the folder name counts on; the Polar H10 stays connected."""
        if self.mode == "review":
            self.engine.stop()                                   # the session file is closed when this returns
            self.session, self._marks = None, []
            self.marks_box.clear()
            self.review_bar.hide()
            for widget in (self.b_radar, self.l_rclock):
                widget.show()
            self._embed_explorer(False)
        elif self.mode == "finished":
            missing = self._missing()
            if missing and not self._confirm(self.t["ask_home_unentered"].format(n=missing)):
                return
        else:
            return
        t = self.t
        self.engine = self.store = self.runner = self.qc = None
        self.mode, self._entered, self._auto_end_at, self._shown = "setup", True, None, None
        self._warnings.clear()
        self._qc_marks, self._readings, self._loss_seen, self._waiting_first = {}, [], 0, False
        self._rate.clear()
        self._placed = self._place_since = self._place_drawn = None
        self._banner()
        self._qc_text("", "stored")
        for widget in (self.after_row, self.nav, self.done_row):
            widget.hide()
        for button in (self.b_start, *self.device_buttons):
            button.setEnabled(True)
        self.b_h10_off.setEnabled(self.h10 is not None)
        self.l_session.setText("")
        self.l_rec.setText(t["rec_off"])
        self.l_rec.setStyleSheet(f"font-size: 14px; font-weight: 600; color: {INK}; border: none;")
        self.l_check.setText("")
        self.l_status.setText("")
        self._preview_plan()
        self._preview_folder()
        self._preview_calibration()
        self._attach()
        self.stack.setCurrentIndex(0)

    def on_review(self) -> None:
        """Open the Data Review (recorder.review) on the session that has just ended, else on the newest one."""
        import argparse
        from radarpipe.recorder.review import ReviewWindow
        session = self.store.path if self.mode == "finished" and self.store is not None else None
        window = ReviewWindow(argparse.Namespace(out=str(self._out()), lang=self.args.lang,
                                                 session=None if session is None else str(session)), back=self._back_from_review)
        window.show()
        self.reviews = [w for w in self.reviews if w.isVisible()] + [window]

    def _back_from_review(self) -> None:
        """'← back to recording' in a Data Review opened from here: this window to the front, home for the next session."""
        self.showNormal()
        self.raise_()
        self.activateWindow()
        self.on_home()

    def closeEvent(self, event) -> None:
        if self.mode == "starting" or (self.mode == "running" and not self._confirm(self.t["ask_finish"])):
            return event.ignore()
        if self.mode == "running":
            self._finish()
        elif self.mode == "review":
            self.engine.stop()
        if self.mode == "finished" and not self._entered:
            missing = sum(1 for row in self.store.readings if row["note"] != "failed" and row["sbp"] in ("", None))
            if missing and not self._confirm(self.t["ask_close_unentered"].format(n=missing)):
                return event.ignore()
        if self.h10 is not None:
            self.h10.stop(wait_s=3.0)                            # finishes the folder that is still attached; does not hold the window
        self.timer.stop()
        if self.explorer is not None:
            self.explorer.close()
        event.accept()

    # ------------------------------------------------------------------ review of a recorded session
    def on_open(self) -> None:
        if self.mode == "setup":
            folder = QtWidgets.QFileDialog.getExistingDirectory(self, self.t["pick_session"], str(self._out()))
            if folder:
                self.open_session(Path(folder))

    def open_session(self, path: Path) -> None:
        """Review mode: the same panel fed from the file; a slider and a list of marks to jump to."""
        t = self.t
        try:
            session = load_session(path)
            if session.num_frames == 0:
                raise ValueError("adc_data.bin holds no frame")
        except (OSError, ValueError, KeyError, IndexError) as exc:
            return self._say(t["not_session"].format(why=exc))
        self.session, self.mode = session, "review"
        fps = session.config.frame_rate_hz
        gate = session.meta.get("chest_gate_m") or GATE_M        # the gate the session was recorded with, if it says
        self.engine = Engine(FileSource(session.recording), Processor(session.config, gate_m=tuple(gate)))
        self.engine.processor.active = self.engine.processor.want_rates = True      # a review has the CPU to itself
        self._readings = [t["reading_mark"].format(clock=_clock(row["t_start_s"]), **row) for row in session.readings]
        self._embed_explorer(True)
        self._attach()
        self.engine.start()
        status = [""] * len(session.plan)
        for row in session.steps:
            if 1 <= row["step"] <= len(status):
                status[row["step"] - 1] = row["status"]
        self._qc_marks = {row.get("step"): (Q.mark(row, t), Q.line(row, t)) for row in session.qc}
        if session.qc:                                           # the QC the session stored; nothing is computed again
            self._qc_text("\n".join([t["qc_stored"]] + [Q.line(row, t) for row in session.qc]), "stored")
        self._show_plan(session.plan, status, -1)
        marks = [(row["frame_start"], t["reading_mark"].format(clock=_clock(row["t_start_s"]), **row))
                 for row in session.readings if row["sbp"] != ""]
        marks += [(row["frame_start"], t["step_mark"].format(clock=_clock(row["t_start_s"]), **row)) for row in session.steps]
        self._marks = sorted(marks)
        self.marks_box.clear()
        self.marks_box.addItems([t["marks"]] + [text for _, text in self._marks])
        self.slider.setRange(0, session.num_frames - 1)
        self.l_session.setText(f"   {session.info.get('subject', '')} · {session.info.get('plan', '')}")
        self.l_rec.setText(t["review"].format(name=session.path.name))
        self.l_rec.setStyleSheet(f"font-size: 14px; font-weight: 600; color: {SERIES[1]}; border: none;")
        self.l_rstep.setText(session.meta.get("config_summary", ""))
        self.l_rprompt.setText(t["review"].format(name=session.path.name))
        for widget in (self.b_radar, self.l_rclock, *self.b1_grids):
            widget.hide()
        self.review_bar.show()
        self.stack.setCurrentIndex(2)
        self._seek(min(session.num_frames - 1, int(20 * fps)))

    def _seek(self, frame: int) -> None:
        self.engine.source.seek(frame)

    def _jump(self, index: int) -> None:
        """A mark from the list: start 10 s before it and play."""
        if index > 0:
            self._seek(max(0, self._marks[index - 1][0] - int(10 * self.engine.fps)))
            if self.engine.source.paused:
                self.on_space()

    def _set_speed(self, index: int) -> None:
        if self.mode == "review":
            self.engine.source.speed = SPEEDS[index]

    def _review_tick(self) -> None:
        engine, session, t = self.engine, self.session, self.t
        self.raw.show_snapshot(engine.snapshot)
        frame = max(0, engine.latest_frame)
        if not self.slider.isSliderDown():
            self.slider.blockSignals(True)
            self.slider.setValue(frame)
            self.slider.blockSignals(False)
        fps, meta = engine.fps, session.meta
        here = next((row["name"] for row in session.steps if row["frame_start"] <= frame <= row["frame_end"]), "")
        self.l_position.setText(f"{_clock(frame / fps)} / {_clock(session.num_frames / fps)}   {here}")
        lost = meta.get("frames_skipped", 0) + meta.get("lossy_frames", 0)
        self.raw.show_signal(t["adc_loss"] if lost else t["adc_ok"], RED if lost else GREEN, f"{fps:g} Hz", f"{lost:,}",
                             _clock(frame / fps), f"{session.num_frames * session.config.bytes_per_frame / 1e9:.2f} GB")


def run(args) -> int:
    """Entry point of `radarpipe recorder`."""
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    pg.setConfigOptions(antialias=False, foreground=INK_2)
    window = RecorderWindow(args)
    window.show()
    return app.exec_()
