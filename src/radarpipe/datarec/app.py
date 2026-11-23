"""Data Recorder window: pick a radar cfg, Start, watch seven pictures, Stop. Records raw ADC and nothing else from the radar.

    radarpipe datarec [--cfg configs/hpf_test/HPF_test_A.cfg]        (or double-click DataRecorder.bat)

For trying radar configurations and for debugging the set-up: any cfg file may be chosen (there is no list of
allowed ones), the pictures show where the receiver high-pass filters cut, and what was received is written
beside the data. It shows no vital signs and no blood pressure from the radar.

Polar H10 belt (the box of its own in the side panel; radarpipe.h10): 'Connect + check H10' starts the Bluetooth link and
checks for 10 s what arrives and how it is timed; pressed again it checks again. While the link runs, every recording
gets <recording>/h10 with the belt's Heart Rate packets, each stamped on arrival with the PC clock the radar's frames
carry (frame_clock.csv), and h10/hr.csv puts them on the radar's frames. What the box shows is the belt's heart rate,
never the radar's. The belt is not a steady source (dry electrodes send nothing): a recording never waits for it and is
never refused because of it; whatever comes is written, what did not come is listed in h10/sync.json.
"""
from __future__ import annotations

from pathlib import Path
import re
import shutil
import threading
import time

import numpy as np
import pyqtgraph as pg
from PyQt5 import QtCore, QtGui, QtWidgets

from radarpipe import calibration
from radarpipe.config import RadarConfig
from radarpipe.datarec.process import RANGE_TIME_S, Analyzer
from radarpipe.datarec.store import LOG_FILE, SCREEN_FILE, DataStore
from radarpipe.h10.service import CHECK_S, POST_ROLL_S, H10Service
from radarpipe.h10.sync import check_lines, describe as describe_h10
from radarpipe.timebase import FrameClock
from radarpipe.io.diagnostics import run_all
from radarpipe.live.stream import LiveOptions, RadarSource
from radarpipe.recorder.engine import Engine, quiet_radar, stream_test

MIN_FREE_GB = 5.0
TICK_MS = 250
H10_WAIT_S = 60.0                                                   # 'Connect + check H10': how long the check waits for the first packet
RANGE_SHOWN_M = 2.5
ZERO_FILE = "angle_zero.json"                                       # in the output folder; loaded at start-up
GOOD, WARN = "#1baf7a", "#eb6834"
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#8e44ad"]


class Bridge(QtCore.QObject):
    """Worker threads speak to the window through these signals."""
    log = QtCore.pyqtSignal(str)
    started = QtCore.pyqtSignal(object)         # None = running, str = why not
    stopped = QtCore.pyqtSignal()
    checked = QtCore.pyqtSignal()
    h10_done = QtCore.pyqtSignal(object)        # (recording folder, sync.json as a dict) when h10/hr.csv and sync.json are built


class DataRecorderWindow(QtWidgets.QMainWindow):
    def __init__(self, args):
        super().__init__()
        self.args, self.engine, self.store, self.analyzer = args, None, None, None
        self.h10 = None                                             # radarpipe.h10.service.H10Service while the belt is connected
        self._h10_check = None                                      # ("wait" | "measure", until when): the check the button started
        self._h10_waits, self._close_after_h10 = 0, False
        self.config: RadarConfig | None = None
        self.busy = False
        self.aligning = self.then_record = False
        self.range_cm, self.tol_deg = (args.range_min_cm, args.range_max_cm), args.tol_deg      # green: chest inside, each angle within +-tol
        self.lines: list[str] = []
        self.bridge = Bridge()
        self.bridge.log.connect(self.log)
        self.bridge.started.connect(self.on_started)
        self.bridge.stopped.connect(self.on_stopped)
        self.bridge.checked.connect(lambda: self.set_busy(False))
        self.bridge.h10_done.connect(self.on_h10_done)
        self.setWindowTitle("Radar Data Recorder (raw ADC only)")
        self.resize(1700, 950)
        pg.setConfigOptions(antialias=False, background="#fcfcfb", foreground="#52514e")
        self.build_plots()
        self.build_controls()
        splitter = QtWidgets.QSplitter()
        splitter.addWidget(self.graphs)
        splitter.addWidget(self.side)
        splitter.setSizes([1300, 400])
        self.setCentralWidget(splitter)
        QtWidgets.QShortcut(QtGui.QKeySequence("Space"), self, activated=self.toggle)
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(TICK_MS)
        self.last_row = 0.0
        self.load_zero()
        self.seconds.setValue(args.seconds)
        self.note.setText(args.note)
        self.settings = QtCore.QSettings("radarpipe", "datarec")             # remembers the name between runs
        self.person.setText(getattr(args, "person", "") or str(self.settings.value("person", "") or ""))
        # --h10 on / off / last (as it was when the window closed). A program that builds the window with its own namespace gets "off".
        wanted = getattr(args, "h10", "off")
        if wanted == "on" or (wanted == "last" and str(self.settings.value("h10", "")) == "on"):
            QtCore.QTimer.singleShot(200, self.connect_h10)
        self.state_text("Choose a cfg, press Start (Space).")
        if args.autostart:
            QtCore.QTimer.singleShot(800, self.start)

    # ------------------------------------------------------------------ layout
    def build_plots(self) -> None:
        self.graphs = pg.GraphicsLayoutWidget()
        g = self.graphs
        self.p_adc = g.addPlot(row=0, col=0, title="Raw ADC, chirp 0 (I solid, Q thin), 4 RX")
        self.p_adc.setLabels(bottom="sample", left="ADC code")
        self.adc_i = [self.p_adc.plot(pen=pg.mkPen(COLORS[k], width=1.5)) for k in range(4)]
        self.adc_q = [self.p_adc.plot(pen=pg.mkPen(COLORS[k], width=0.7)) for k in range(4)]
        self.p_range = g.addPlot(row=0, col=1, title="Range profile per chirp: signal+noise and noise (loop difference)")
        self.p_range.setLabels(bottom="range (cm)", left="dB")
        self.c_signal = self.p_range.plot(pen=pg.mkPen(COLORS[0], width=2))
        self.c_noise = self.p_range.plot(pen=pg.mkPen(COLORS[1], width=2))
        self.l_chest = pg.InfiniteLine(angle=90, pen=pg.mkPen("#c0392b", style=QtCore.Qt.DashLine))
        self.p_range.addItem(self.l_chest)
        self.p_if = g.addPlot(row=0, col=2, title="Noise floor against IF (0 dB = median at 1-2 MHz)")
        self.p_if.setLabels(bottom="IF frequency (kHz)", left="dB")
        self.c_floor = self.p_if.plot(pen=pg.mkPen(COLORS[1], width=2), symbol="o", symbolSize=5, symbolBrush=COLORS[1])
        self.c_model = self.p_if.plot(pen=pg.mkPen(COLORS[2], width=2, style=QtCore.Qt.DashLine))
        self.p_if.addLine(y=0, pen=pg.mkPen("#898781"))
        self.l_if = pg.InfiniteLine(angle=90, pen=pg.mkPen("#c0392b", style=QtCore.Qt.DashLine))
        self.p_if.addItem(self.l_if)
        self.p_rt = g.addPlot(row=1, col=0, title="Range-time, moving part, last 10 s (dB)")
        self.p_rt.setLabels(bottom="time (s)", left="range (m)")
        self.image = pg.ImageItem()
        self.image.setLookupTable(pg.colormap.get("viridis").getLookupTable(nPts=256))
        self.p_rt.addItem(self.image)
        self.p_iq = g.addPlot(row=1, col=1, title="Chest bin I/Q, last 20 s, centre removed")
        self.p_iq.setAspectLocked(True)
        self.iq_points = pg.ScatterPlotItem(size=3, pen=None, brush=pg.mkBrush(COLORS[0]))
        self.p_iq.addItem(self.iq_points)
        self.iq_circle = self.p_iq.plot(pen=pg.mkPen("#c0392b", width=1.5))
        self.p_heart = g.addPlot(row=1, col=2, title="Chest displacement, heart band 0.8-3 Hz")
        self.p_heart.setLabels(bottom="time (s)", left="um")
        self.c_heart = self.p_heart.plot(pen=pg.mkPen(COLORS[1], width=1.5))
        self.p_disp = g.addPlot(row=2, col=0, colspan=3, title="Chest displacement, last 20 s")
        self.p_disp.setLabels(bottom="time (s)", left="mm")
        self.c_disp = self.p_disp.plot(pen=pg.mkPen(COLORS[0], width=1.5))
        for p in (self.p_adc, self.p_range, self.p_if, self.p_heart, self.p_disp):
            p.showGrid(x=True, y=True, alpha=0.3)

    def build_controls(self) -> None:
        self.side = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(self.side)
        lay.addWidget(QtWidgets.QLabel("Radar cfg"))
        self.combo = QtWidgets.QComboBox()
        self.combo.setMaxVisibleItems(40)               # every cfg without scrolling
        self.fill_cfgs()
        lay.addWidget(self.combo)
        browse = QtWidgets.QPushButton("Browse for another cfg ...")
        browse.clicked.connect(self.browse)
        lay.addWidget(browse)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Record for (s, 0 = until Stop)"))
        self.seconds = QtWidgets.QSpinBox()
        self.seconds.setRange(0, 36000)
        self.seconds.setValue(60)
        row.addWidget(self.seconds)
        lay.addLayout(row)
        self.person = QtWidgets.QLineEdit()
        self.person.setPlaceholderText("name of the person recorded: put in front of the folder name, e.g. nhan")
        lay.addWidget(self.person)
        self.note = QtWidgets.QLineEdit()
        self.note.setPlaceholderText("note for the folder name, e.g. reflector45cm")
        lay.addWidget(self.note)
        # the belt has a box of its own: what it shows comes from the belt, never from the radar
        belt = QtWidgets.QGroupBox("Polar H10 belt: its heart rate (NOT measured by the radar)")
        in_belt = QtWidgets.QVBoxLayout(belt)
        row = QtWidgets.QHBoxLayout()
        self.h10_button = QtWidgets.QPushButton("Connect + check H10")
        self.h10_button.setToolTip("Connect the belt over Bluetooth, then check for 10 s what arrives and how it is timed. "
                                   "Pressed again: the check once more.")
        self.h10_button.clicked.connect(self.connect_h10)
        self.h10_off = QtWidgets.QPushButton("Disconnect")
        self.h10_off.clicked.connect(self.disconnect_h10)
        self.h10_off.setEnabled(False)
        for b in (self.h10_button, self.h10_off):
            b.setFocusPolicy(QtCore.Qt.NoFocus)                     # Space must stay Start / Stop
            b.setMinimumHeight(30)
            row.addWidget(b)
        in_belt.addLayout(row)
        self.h10_label = QtWidgets.QLabel("H10 belt: not connected")
        self.h10_label.setWordWrap(True)
        in_belt.addWidget(self.h10_label)
        lay.addWidget(belt)
        buttons = QtWidgets.QHBoxLayout()
        self.check_button = QtWidgets.QPushButton("Check device")
        self.check_button.clicked.connect(self.check)
        self.start_button = QtWidgets.QPushButton("Start (Space)")
        self.start_button.clicked.connect(self.toggle)
        for b in (self.check_button, self.start_button):
            b.setMinimumHeight(40)
            buttons.addWidget(b)
        lay.addLayout(buttons)
        self.align_button = QtWidgets.QPushButton("Align (no recording)")
        self.align_button.setMinimumHeight(34)
        self.align_button.clicked.connect(self.toggle_align)
        self.zero_button = QtWidgets.QPushButton("Set angle zero here")
        self.zero_button.setMinimumHeight(34)
        self.zero_button.clicked.connect(self.set_zero)
        self.folder_button = QtWidgets.QPushButton("Open folder of the last recording")
        self.folder_button.setMinimumHeight(34)
        self.folder_button.clicked.connect(self.open_folder)
        self.folder_button.setEnabled(False)
        self.last_folder: Path | None = None
        both = QtWidgets.QHBoxLayout()
        both.addWidget(self.align_button)
        both.addWidget(self.zero_button)
        both.addWidget(self.folder_button)
        lay.addLayout(both)
        self.distance_label = QtWidgets.QLabel("Distance: -")
        self.distance_label.setFont(QtGui.QFont("Segoe UI", 15, QtGui.QFont.Bold))
        self.distance_label.setWordWrap(True)
        self.angle_label = QtWidgets.QLabel("Direction: -")
        self.angle_label.setFont(QtGui.QFont("Segoe UI", 12))
        self.angle_label.setWordWrap(True)
        lay.addWidget(self.distance_label)
        lay.addWidget(self.angle_label)
        self.target_plot = pg.PlotWidget()
        self.target_plot.setFixedHeight(230)
        self.target_plot.setAspectLocked(True)
        self.target_plot.setRange(xRange=(-15, 15), yRange=(-15, 15), padding=0)
        self.target_plot.setLabels(bottom="azimuth (deg)", left="elevation (deg)")
        self.target_plot.showGrid(x=True, y=True, alpha=0.3)
        a = np.linspace(0, 2 * np.pi, 100)
        t = self.tol_deg
        self.target_plot.plot([-t, t, t, -t, -t], [-t, -t, t, t, -t], pen=pg.mkPen(GOOD, width=2))
        self.target_plot.addLine(x=0, pen=pg.mkPen("#898781"))
        self.target_plot.addLine(y=0, pen=pg.mkPen("#898781"))
        self.target_dot = pg.ScatterPlotItem(size=14, pen=pg.mkPen("w", width=1.5), brush=pg.mkBrush(WARN))
        self.target_plot.addItem(self.target_dot)
        lay.addWidget(self.target_plot)
        self.status = QtWidgets.QLabel()
        self.status.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont))
        self.status.setAlignment(QtCore.Qt.AlignTop)
        self.status.setWordWrap(True)
        self.status.setMinimumHeight(300)
        lay.addWidget(self.status)
        self.messages = QtWidgets.QPlainTextEdit()
        self.messages.setReadOnly(True)
        self.messages.setMaximumBlockCount(300)
        lay.addWidget(self.messages, 1)

    def fill_cfgs(self, pick: Path | None = None) -> None:
        self.combo.clear()
        root = Path("configs")
        number = lambda path: [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(path))]   # 4, 8, 12 loops, not 12, 4, 8
        for path in sorted(root.rglob("*.cfg"), key=number) if root.exists() else []:
            self.combo.addItem(str(path.relative_to(root)), path)
        want = pick or Path(self.args.cfg)
        for i in range(self.combo.count()):
            if Path(self.combo.itemData(i)).resolve() == want.resolve():
                self.combo.setCurrentIndex(i)
                return
        if want.exists():
            self.combo.insertItem(0, str(want), want)
            self.combo.setCurrentIndex(0)

    def browse(self) -> None:
        name, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Radar cfg", "configs", "cfg files (*.cfg)")
        if name:
            self.fill_cfgs(Path(name))

    # ------------------------------------------------------------------ helpers
    def log(self, text: str) -> None:
        self.messages.appendPlainText(text)
        self.lines.append(f"{time.strftime('%H:%M:%S')} {text}")

    def state_text(self, text: str) -> None:
        self.status.setText(text)

    def set_busy(self, busy: bool) -> None:
        self.busy = busy
        for w in (self.check_button, self.start_button, self.combo):
            w.setEnabled(not busy)

    def cfg_path(self) -> Path:
        return Path(self.combo.currentData())

    # ------------------------------------------------------------------ Polar H10 belt: its heart rate, never the radar's
    def connect_h10(self) -> None:
        """The button. Not connected: start the link (it searches, connects and reconnects by itself from then on).
        Then, and whenever it is pressed again: check for CHECK_S seconds what arrives and how it is timed. Nothing
        waits for the belt: a recording starts with or without it, and every packet that comes is written."""
        if self.h10 is None:
            self.h10 = H10Service(log=self.bridge.log.emit)
            self.h10.start()
            self.settings.setValue("h10", "on")
            self.log("H10 belt: searching (wear it, wet the electrodes; Bluetooth must be on) ...")
            self.attach_h10()                                       # a recording that runs now gets whatever comes from here on
        self.h10_button.setText("Check H10 sync again")
        self.h10_off.setEnabled(self.store is None or self.engine is None)
        self._h10_check = ("wait", time.monotonic() + H10_WAIT_S)

    def disconnect_h10(self) -> None:
        if self.h10 is None:
            return
        service, self.h10, self._h10_check = self.h10, None, None
        self.settings.setValue("h10", "off")
        threading.Thread(target=service.stop, daemon=True).start()  # disconnecting takes a moment
        self.h10_button.setText("Connect + check H10")
        self.h10_off.setEnabled(False)
        self.h10_label.setText("H10 belt: not connected")
        self.h10_label.setStyleSheet("")
        self.log("H10 belt: disconnected")

    def attach_h10(self) -> None:
        """A recording runs and the belt's link runs: the belt's packets go into the recording's folder from now on
        (with those of the 30 s before, if there are any)."""
        if self.h10 is None or self.store is None or self.engine is None or self.store.h10:
            return
        try:
            self.store.h10 = self.h10.attach(self.store.path)
            self.log(f"H10 belt: its packets go to {self.store.path.name}/h10 (link now: {self.store.h10['link_when_attached']})")
        except OSError as exc:
            self.log(f"H10 belt: could not write into the recording ({exc})")

    def live_frame_clock(self):
        """The radar's frame clock from the newest 30 s of frames, while the radar runs (a recording or 'Align'); else None."""
        engine = self.engine
        if engine is None:
            return None
        recent = list(engine.recent_arrivals)
        try:
            return FrameClock([r[0] for r in recent], [r[1] for r in recent], 1.0 / engine.fps) if len(recent) >= 200 else None
        except Exception:
            return None

    def show_h10(self) -> None:
        """Every tick: the belt's line, and the check the button started."""
        if self.h10 is None:
            return
        ok, _ = self.h10.ready()
        self.h10_label.setText(self.h10.text())
        self.h10_label.setStyleSheet(f"color: {GOOD if ok else WARN}")
        if self._h10_check is None:
            return
        phase, until = self._h10_check
        if phase == "wait" and ok:
            self._h10_check = ("measure", time.monotonic() + CHECK_S)
            self.log(f"H10 belt: Heart Rate packets arrive; checking {CHECK_S:g} s ...")
        elif time.monotonic() >= until:                             # the check is over, or no packet came in H10_WAIT_S
            self._h10_check = None
            for line in check_lines(self.h10.check(CHECK_S, self.live_frame_clock() if phase == "measure" else None)):
                self.log(line)

    def on_h10_done(self, done) -> None:
        """h10/hr.csv and h10/sync.json of a recording are built (a few seconds after it ended): one more line in its messages."""
        folder, result = done
        try:
            with (Path(folder) / LOG_FILE).open("a", encoding="utf-8") as f:
                f.write(f"{time.strftime('%H:%M:%S')} {describe_h10(result)}\n")
        except OSError:
            pass
        if self._close_after_h10:
            QtCore.QTimer.singleShot(500, self.close)

    def closeEvent(self, event) -> None:
        if self.h10 is not None:
            self.h10.stop(wait_s=3.0)                               # finishes the folder that is still attached; does not hold the window
        event.accept()

    # ------------------------------------------------------------------ device check
    def check(self) -> None:
        try:
            config = RadarConfig.from_file(self.cfg_path())
        except Exception as exc:
            self.log(f"cfg: {exc}")
            return
        self.set_busy(True)
        self.log(f"checking the device, then 3 s of frames with {self.cfg_path().name} ...")

        def work() -> None:
            try:
                for r in run_all():
                    self.bridge.log.emit(f"  {r.status} {r.name}: {r.detail}")
                ok, text = stream_test(config, LiveOptions(cli_port=self.args.port, packet_delay_us=self.args.packet_delay),
                                       3.0, log=lambda s: None)
                self.bridge.log.emit(f"  {'PASS' if ok else 'FAIL'} stream: {text}")
            except Exception as exc:
                self.bridge.log.emit(f"  check failed: {type(exc).__name__}: {exc}")
            self.bridge.checked.emit()

        threading.Thread(target=work, daemon=True).start()

    # ------------------------------------------------------------------ start / stop
    def toggle(self) -> None:
        """Start / Stop (Space). While aligning, Start ends the alignment and records straight after."""
        if self.busy:
            return
        if self.engine is None:
            self.start()
        elif self.aligning:
            self.then_record = True
            self.stop()
        else:
            self.stop()

    def toggle_align(self) -> None:
        if self.busy:
            return
        if self.engine is None:
            self.start(record=False)
        elif self.aligning:
            self.stop()

    def start(self, record: bool = True) -> None:
        path = self.cfg_path()
        try:
            self.config = RadarConfig.from_file(path)
        except Exception as exc:
            self.log(f"cfg {path}: {exc}")
            return
        root = Path(self.args.out)
        root.mkdir(parents=True, exist_ok=True)
        seconds = self.seconds.value()
        need = max(MIN_FREE_GB * 2 ** 30, 2 * seconds * self.config.frame_rate_hz * self.config.bytes_per_frame)
        if record and shutil.disk_usage(root).free < need:
            self.log(f"not enough free disk space: {need / 2 ** 30:.1f} GB needed")
            return
        if record and self.h10 is not None:              # never a reason not to record: only said, so that it is known
            ok, why = self.h10.ready()
            if not ok and self.args.autostart and self._h10_waits < 30:     # started by a script: give the belt half a minute
                self._h10_waits += 1
                QtCore.QTimer.singleShot(1000, self.start)
                return
            if not ok:
                self.log(f"H10 belt: {why}. The recording starts all the same; every packet that comes is written.")
        self.aligning = not record
        self.settings.setValue("person", self.person.text().strip())
        self.store = DataStore(root, path, self.config, self.note.text(), round(seconds * self.config.frame_rate_hz), self.person.text()) if record else None
        source = RadarSource(self.config, LiveOptions(cli_port=self.args.port, packet_delay_us=self.args.packet_delay),
                             log=self.bridge.log.emit)
        self.analyzer = Analyzer(self.config)
        engine = Engine(source, self.analyzer, self.store)
        self.set_busy(True)
        self.state_text(f"Starting the radar with {path.name} (about 6 s) ...")
        self.log(f"start: {path} -> {self.store.path if self.store else 'alignment only, nothing is written'}\n  {self.config.summary()}")

        def work() -> None:
            try:
                engine.start()
                if self.store:
                    self.store.firmware = getattr(source, "firmware", "")
                self.engine = engine
                self.bridge.started.emit(None)
            except Exception as exc:
                try:
                    source.stop()
                except Exception:
                    pass
                quiet_radar()
                self.bridge.started.emit(f"{type(exc).__name__}: {exc}")

        threading.Thread(target=work, daemon=True).start()

    def on_started(self, error) -> None:
        self.set_busy(False)
        if error:
            self.log(f"the radar did not start: {error}")
            if self.store:
                self.store.discard()
            self.engine = self.store = None
            self.aligning = self.then_record = False
            self.state_text("Not started. See the messages below; 'Check device' tests the connection.")
            return
        self.begun = QtCore.QElapsedTimer()
        self.begun.start()
        self.last_row = 0.0
        self.start_button.setText("Start recording (Space)" if self.aligning else "Stop (Space)")
        self.align_button.setText("Stop aligning" if self.aligning else "Align (no recording)")
        self.align_button.setEnabled(self.aligning)
        self.combo.setEnabled(False)
        self.h10_off.setEnabled(self.h10 is not None and self.store is None)    # the belt is not disconnected during a recording
        self.attach_h10()
        self.log("aligning: nothing is written" if self.aligning else "recording")

    def stop(self) -> None:
        engine = self.engine
        self.set_busy(True)
        self.state_text("Stopping ...")

        def work() -> None:
            try:
                engine.stop()
            except Exception as exc:
                self.bridge.log.emit(f"stop: {type(exc).__name__}: {exc}")
            self.bridge.stopped.emit()

        threading.Thread(target=work, daemon=True).start()

    def open_folder(self) -> None:
        """Show the folder of the last saved recording in Windows Explorer."""
        if self.last_folder is not None and self.last_folder.exists():
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(self.last_folder.resolve())))
        else:
            self.log(f"no saved recording folder to open ({self.last_folder})")

    def on_stopped(self) -> None:
        store, analyzer = self.store, self.analyzer
        self.engine = None
        self.set_busy(False)
        self.start_button.setText("Start (Space)")
        self.align_button.setText("Align (no recording)")
        self.align_button.setEnabled(True)
        self.combo.setEnabled(True)
        self.h10_off.setEnabled(self.h10 is not None)
        if store is None:                                        # an alignment: nothing to save
            self.aligning = False
            self.log("alignment stopped")
            self.state_text("Alignment stopped." + (" Starting the recording ..." if self.then_record else ""))
            if self.then_record:
                self.then_record = False
                QtCore.QTimer.singleShot(300, self.start)
            return
        store.alignment = self.alignment_summary()
        store.write_metrics(analyzer.rows)
        (store.path / LOG_FILE).write_text("\n".join(self.lines) + "\n", encoding="utf-8")
        self.grab().save(str(store.path / SCREEN_FILE))
        total = store.last_index + 1
        self.last_folder = store.path
        self.folder_button.setEnabled(True)
        self.folder_button.setToolTip(str(store.path))
        self.log(f"saved {store.path}\n  {total} frames ({total / store.fps:.1f} s), {store.lost_bytes} bytes missing "
                 f"= {100 * store.lost_bytes / max(total * store.bpf, 1):.3f} %")
        self.state_text(f"Saved {store.path.name}\n{total} frames, {store.lost_bytes} bytes missing "
                        f"({100 * store.lost_bytes / max(total * store.bpf, 1):.3f} %)")
        attached = bool(store.h10) and self.h10 is not None
        if attached:                                             # the belt reports a beat about 2.3 s late: keep a few seconds more
            self.log(f"H10 belt: keeping the packets of the next {POST_ROLL_S:g} s, then writing h10/hr.csv and h10/sync.json ...")
            self.h10.detach(store.path, done=lambda result, folder=store.path: self.bridge.h10_done.emit((folder, result)))
        if self.args.close_when_done:
            if attached:
                self._close_after_h10 = True
            else:
                QtCore.QTimer.singleShot(1500, self.close)

    # ------------------------------------------------------------------ every 250 ms
    def tick(self) -> None:
        self.show_h10()
        engine = self.engine
        if engine is None or self.busy:
            return
        store, an = self.store, self.analyzer
        if engine.failed or engine.source.finished:
            self.log(f"the {'alignment' if self.aligning else 'recording'} stopped by itself: {engine.failed or engine.source.failed}")
            self.stop()
            return
        seconds = self.seconds.value()
        if store and seconds and engine.latest_frame + 1 >= seconds * store.fps:
            self.stop()
            return
        elapsed = self.begun.elapsed() / 1e3
        if store and elapsed - self.last_row >= 2.0:
            self.last_row = elapsed
            an.note_row(store.last_index / store.fps, store.lost_bytes, store.frames)
        s = engine.snapshot
        if s is not None:
            self.draw(s)
        self.show_numbers(s, elapsed)
        self.show_alignment(s["place"] if s is not None else None)

    def show_numbers(self, s, elapsed: float) -> None:
        store, cfg = self.store, self.config
        last = store.last_index if store else self.engine.latest_frame
        late = (elapsed * cfg.frame_rate_hz - last) / cfg.frame_rate_hz
        lines = [f"{self.cfg_path().name}", f"{cfg.summary()}", "",
                 f"time        {elapsed:7.1f} s   (radar frames {last + 1})",
                 f"behind      {late:7.2f} s   (PC clock minus radar frames)"]
        if store:
            total = max(store.last_index + 1, 1)
            lines += [f"missing     {store.lost_bytes:7d} B  = {100 * store.lost_bytes / (total * store.bpf):.3f} %",
                      f"  damaged frames {store.lossy_frames}, frames that never came {store.skipped_frames}"]
        else:
            lines.append("alignment only: nothing is written")
        if s is not None:
            lines.append(f"ADC peak    {s['adc_peak']:7d}   of 32768")
            c = s["chest"]
            if c:
                lines += ["", f"chest bin   {c['bin']:7d}   {c['range_cm']:.1f} cm,  IF {c['if_khz']:.0f} kHz",
                          f"HPF model   {c['hpf_db']:7.1f} dB at that IF (HPF {self.analyzer.hpf[2] / 1e3:g}/{self.analyzer.hpf[3] / 1e3:g} kHz)",
                          f"SNR / chirp {c['snr_chirp_db']:7.1f} dB  (last 5 s, noise from loop differences)",
                          f"disp. noise {c['noise_um']:7.2f} um in 0.8-10 Hz",
                          f"heart band  {c['heart_rms_um']:7.1f} um rms, 0.8-3 Hz, 20 s (moves with breathing and sway too)"]
            else:
                lines.append("chest bin   (waiting for 5 s of frames)")
        self.state_text("\n".join(lines))

    # ------------------------------------------------------------------ alignment
    def show_alignment(self, place: dict | None) -> None:
        """Distance against the target, and the direction of the strongest reflector in the gate."""
        if place is None or not place["found"]:
            lo, hi = self.analyzer.gate_m
            self.distance_label.setText(f"Distance: no reflector found in {lo * 100:.0f}-{hi * 100:.0f} cm")
            self.distance_label.setStyleSheet(f"color: {WARN}")
            self.angle_label.setText("Direction: -")
            self.target_dot.setData([], [])
            return
        lo, hi = self.range_cm
        r = place["range_cm"]
        near = lo <= r <= hi
        text = (f"{r:.1f} cm  - inside {lo:g}-{hi:g} cm" if near else
                f"{r:.1f} cm  - move {r - hi:.1f} cm closer to the radar" if r > hi else
                f"{r:.1f} cm  - move {lo - r:.1f} cm away from the radar")
        what = ("breathing chest (moving reflector)" if place["kind"] == "moving" else
                "STATIC reflector - no breathing chest found, so this may be a wall, stand or plate")
        self.distance_label.setText(f"Distance: {text}\n{what}")
        self.distance_label.setStyleSheet(f"color: {GOOD if near else WARN}")
        az, el = place["az_deg"], place["el_deg"]
        straight = abs(az) <= self.tol_deg and abs(el) <= self.tol_deg
        zero = ("angle zero set" if place["angle_zero"] else
                "NO angle zero: this board reads about 10-17 deg off straight ahead until 'Set angle zero here' is pressed with the target square-on")
        self.angle_label.setText(f"Direction: azimuth {az:+.1f} deg, elevation {el:+.1f} deg "
                                 f"({'square to the radar' if straight else 'not square: bring both to 0'}), "
                                 f"coherence {place['coherence']:.2f}\n{zero}")
        self.angle_label.setStyleSheet(f"color: {GOOD if straight and place['angle_zero'] else WARN}")
        self.target_dot.setData([az], [el], brush=pg.mkBrush(GOOD if straight else WARN))

    def alignment_summary(self) -> dict:
        return {"range_ok_cm": list(self.range_cm), "tolerance_deg": self.tol_deg,
                "angle_zero_set": bool(calibration.active().phase_deg), "last": self.analyzer.place,
                "note": "strongest reflector between 30 and 70 cm; azimuth / elevation 0 / 0 = straight ahead only with an angle zero"}

    def set_zero(self) -> None:
        """The present direction becomes straight ahead: the target must be square to the radar when this is pressed."""
        cal = self.analyzer.angle_zero() if self.analyzer is not None and self.engine is not None else None
        if cal is None:
            self.log("angle zero: start 'Align' (or a recording) with a reflector in front of the radar first")
            return
        calibration.use(cal)
        cal.save(Path(self.args.out) / ZERO_FILE)
        self.log(f"angle zero set and saved to {Path(self.args.out) / ZERO_FILE}: {cal.note}")

    def load_zero(self) -> None:
        path = Path(self.args.out) / ZERO_FILE
        if path.exists():
            try:
                calibration.use(calibration.Calibration.load(path))
                self.log(f"angle zero loaded from {path}")
            except Exception as exc:
                self.log(f"angle zero {path}: {exc}")

    def draw(self, s: dict) -> None:
        adc = s["adc"]
        x = np.arange(adc.shape[1])
        for k in range(min(4, adc.shape[0])):
            self.adc_i[k].setData(x, adc[k].real)
            self.adc_q[k].setData(x, adc[k].imag)
        r = s["range_m"]
        near = r <= RANGE_SHOWN_M
        self.c_signal.setData(r[near] * 100, s["signal_db"][near])
        self.c_noise.setData(r[near] * 100, s["noise_db"][near])
        f = s["if_hz"] / 1e3
        shown = (f > 0) & (f <= 1000)
        self.c_floor.setData(f[shown], s["floor_rel_db"][shown])
        self.c_model.setData(f[shown], s["model_rel_db"][shown])
        rt = s["range_time_db"].T
        top = float(rt.max())
        self.image.setImage(rt, autoLevels=False, levels=(top - 40, top))
        self.image.setRect(QtCore.QRectF(-RANGE_TIME_S, 0, RANGE_TIME_S, float(r[rt.shape[1] - 1])))
        c = s["chest"]
        if c:
            self.l_chest.setValue(c["range_cm"])
            self.l_if.setValue(c["if_khz"])
            self.iq_points.setData(c["z"].real, c["z"].imag)
            a = np.linspace(0, 2 * np.pi, 100)
            self.iq_circle.setData(c["radius"] * np.cos(a), c["radius"] * np.sin(a))
            self.c_heart.setData(c["t"], c["heart_um"])
            self.c_disp.setData(c["t"], c["disp_mm"])


def run(args) -> int:
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = DataRecorderWindow(args)
    window.show()
    return app.exec_()
