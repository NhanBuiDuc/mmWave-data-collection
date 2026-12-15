"""Radar Config Check: a dashboard of what the radar runs, with the tools in windows of their own.

    radarpipe cfgverify [--cfg <file>] [--port COM4] [--data-port COM5]          (or double-click CfgVerify.bat)

Main window (numbers only): empty at start; two buttons read the radar: "Load firmware from radar" (CLI port:
version, sensor state) and "Load config from radar" (data port: what the radar's own frame headers say: frame rate on
the chip's clock, packet size). Nothing shown comes from a file or from what the PC sent.
Sub-windows: "Send new config" (edit a cfg, send it, see every reply on COM4), "Command console" (one command at a
time), "Checks" (wrong values must be refused; frame rate measured on the radar's clock or with TI's DCA1000 tool).
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
import subprocess
import threading

from PyQt5 import QtCore, QtGui, QtWidgets
import numpy as np
import pyqtgraph as pg

from radarpipe.cfgverify import lvds, probe, session, ti_dca, ti_reference, tiuart
from radarpipe.config import RadarConfig

CONFIGS = session.ROOT / "configs"
TRY_CONFIGS = session.ROOT / "apps" / "config_check" / "configs"      # cfgs for testing the tool only
STATE_DIR = session.ROOT / "verify"
LAST_ACCEPTED = STATE_DIR / "last_accepted.cfg"
FIRMWARE_FILE = {"xWR68xx": "xwr68xx_mmw_demo.bin"}      # the TI out-of-box demo binary of each platform
LIVE_REFRESH_MS = 1000                                    # the live picture is redrawn once a second (slow enough to read)
BIN_MS = 0.25                                            # width of one bar of the picture
WINDOW_MS = 100.0                                        # width of the picture of the radar's frames
GREEN, RED, AMBER, GREY = "#1b7f3b", "#b3261e", "#9a6700", "#555"
ROW_COLORS = {probe.OK: "#e6f4ea", probe.ERROR: "#fce8e6", probe.UNKNOWN: "#fce8e6", probe.SILENT: "#fff4e5"}
RADAR_LOCK = threading.Lock()                            # one window at a time talks to the radar


# ====================================================================== shared pieces
def param_rows(commands: list[str]) -> list[tuple[str, str]]:
    """The radar parameters a cfg sets, in plain words. Raises if the cfg lacks a needed command."""
    c = RadarConfig.from_commands(commands)
    window_us = c.num_samples / c.sample_rate_ksps * 1e3
    return [
        ("Frame rate", f"{1e3 / c.frame_period_ms:g} frames/s  (period {c.frame_period_ms:g} ms)"),
        ("Chirps per frame", f"{c.chirps_per_frame}  = TX {'/'.join(map(str, c.tx_per_chirp))} x {c.num_loops} loops"),
        ("RX antennas", ", ".join(map(str, c.rx_channels))),
        ("Start frequency", f"{c.start_freq_ghz:g} GHz"),
        ("Chirp slope", f"{c.slope_mhz_per_us:g} MHz/us"),
        ("Bandwidth sampled", f"{c.slope_mhz_per_us * window_us / 1e3:.3f} GHz"),
        ("ADC", f"{c.num_samples} samples at {c.sample_rate_ksps / 1e3:g} Msps ({window_us:.1f} us)"),
        ("Chirp timing", f"idle {c.idle_time_us:g} us, ADC start {c.adc_start_us:g} us, ramp {c.ramp_end_us:g} us"),
        ("Range resolution", f"{c.range_resolution_m * 100:.2f} cm,  max {c.range_resolution_m * c.num_range_bins:.2f} m"),
        ("Raw data rate", f"{c.bytes_per_frame * 1e3 / c.frame_period_ms / 1e6:.2f} MB/s  ({c.bytes_per_frame} B/frame)"),
    ]


# What the main window shows comes from the radar (the two Load buttons), never from a file: it starts empty.
STATE = {"fw": {}, "fw_time": "", "radar": None, "radar_time": "", "sent_cfg": None}


def remember_accepted(commands: list[str], source: str, port: str) -> None:
    """A config was sent and accepted: keep it for the Checks window. What the radar runs is NOT shown from this;
    the old readings are dropped, press the Load buttons to read the radar again."""
    STATE_DIR.mkdir(exist_ok=True)
    head = f"% accepted {datetime.now():%Y-%m-%d %H:%M:%S} on {port} (Done on every line); from {source}\n"
    LAST_ACCEPTED.write_text(head + "\n".join(commands) + "\n", encoding="utf-8")
    STATE.update(sent_cfg=LAST_ACCEPTED, radar=None, radar_time="")
    STATE["fw"] = {k: v for k, v in STATE["fw"].items() if k != "Sensor State"}


def mark_reset() -> None:
    """The radar was rebooted: it has forgotten its config and runs nothing."""
    STATE.update(sent_cfg=None, radar=None, radar_time="", fw={}, fw_time="")


def _kv_table() -> QtWidgets.QTableWidget:
    t = QtWidgets.QTableWidget(0, 2)
    t.horizontalHeader().setVisible(False)
    t.verticalHeader().setVisible(False)
    t.horizontalHeader().setSectionResizeMode(1, QtWidgets.QHeaderView.Stretch)
    t.setColumnWidth(0, 170)
    t.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
    t.setFont(QtGui.QFont("Consolas", 10))
    return t


def _fill(table: QtWidgets.QTableWidget, rows: list[tuple[str, str]]) -> None:
    table.setRowCount(len(rows))
    for i, (k, v) in enumerate(rows):
        table.setItem(i, 0, QtWidgets.QTableWidgetItem(k))
        table.setItem(i, 1, QtWidgets.QTableWidgetItem(v))


def _spawn(bridge, job, callback) -> None:
    """Run `job` on a thread (RADAR_LOCK is held by the caller and released here); its result, or the exception it
    raised (port busy, radar unplugged ...), goes to `callback` on the GUI thread through `bridge`."""
    def work():
        try:
            result = job()
        except Exception as exc:                      # noqa: BLE001
            result = exc
        finally:
            RADAR_LOCK.release()
        bridge.done.emit(callback, result)

    threading.Thread(target=work, daemon=True).start()


class _Bridge(QtCore.QObject):
    row = QtCore.pyqtSignal(object)
    done = QtCore.pyqtSignal(object, object)        # (callback, result or exception)


class RepliesTable(QtWidgets.QTableWidget):
    """Every line the PC sent on COM4 and the board's reply."""

    def __init__(self):
        super().__init__(0, 5)
        self.setHorizontalHeaderLabels(["#", "Time", "PC sent", "Board replied", "Result"])
        self.horizontalHeader().setSectionResizeMode(3, QtWidgets.QHeaderView.Stretch)
        for col, width in ((0, 36), (1, 70), (2, 340), (4, 110)):
            self.setColumnWidth(col, width)
        self.verticalHeader().setVisible(False)
        self.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.setFont(QtGui.QFont("Consolas", 9))

    def add(self, row) -> None:
        n = self.rowCount()
        self.insertRow(n)
        reply = row.reply or ("(nothing)" if row.status == probe.SILENT else "")
        if row.note:
            reply += f"    ← {row.note}"
        for col, value in enumerate([str(n + 1), datetime.now().strftime("%H:%M:%S"), row.command, reply, row.status]):
            item = QtWidgets.QTableWidgetItem(value)
            item.setBackground(QtGui.QColor(ROW_COLORS.get(row.status, "#ffffff")))
            item.setToolTip(f"bytes sent: {row.sent.hex(' ')}\nreply after {row.ms:.0f} ms")
            self.setItem(n, col, item)
        self.scrollToBottom()


class ToolWindow(QtWidgets.QDialog):
    """A sub-window that runs radar jobs off the GUI thread and has a status line."""

    changed = QtCore.pyqtSignal()                    # the dashboard should reload what it shows

    def __init__(self, parent, title: str):
        super().__init__(parent, QtCore.Qt.Window)
        self.setWindowTitle(title)
        self.port = parent.port
        self.bridge = _Bridge()
        self.bridge.done.connect(lambda callback, result: self._done(callback, result))
        self.status = QtWidgets.QLabel()
        self.status.setWordWrap(True)
        self._buttons: list[QtWidgets.QPushButton] = []

    def back_bar(self) -> QtWidgets.QWidget:
        """Top row of every sub-window: a button back to the main window (Esc does the same)."""
        back = QtWidgets.QPushButton("←  Back to main window")
        back.setStyleSheet("font-size: 13px; padding: 6px 14px;")
        back.setToolTip("Close this window and show the main window (Esc)")
        back.clicked.connect(self.back)
        title = QtWidgets.QLabel(self.windowTitle())
        title.setStyleSheet("font-size: 16px; font-weight: bold; padding-left: 10px;")
        row = QtWidgets.QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(back)
        row.addWidget(title)
        row.addStretch()
        w = QtWidgets.QWidget()
        w.setLayout(row)
        return w

    def back(self) -> None:
        """Hide this window (it keeps its contents, and a running job finishes) and bring the main window up."""
        self.hide()
        main = self.parent()
        main.showNormal()
        main.raise_()
        main.activateWindow()
        main.reload()

    def reject(self) -> None:                         # Esc and the window's X both go back
        self.back()

    def set_status(self, text: str, color: str = GREY) -> None:
        self.status.setText(text)
        self.status.setStyleSheet(f"font-size: 14px; font-weight: bold; padding: 6px; color: {color};"
                                  "border: 1px solid #ddd; border-radius: 4px;")

    def run(self, status: str, job, callback) -> None:
        self.parent().stop_live()                     # the live picture of the main window lets go of the radar first
        if not RADAR_LOCK.acquire(blocking=False):
            self.set_status("Another window is talking to the radar; wait until it finishes.", AMBER)
            return
        for b in self._buttons:
            b.setEnabled(False)
        self.set_status(status)

        _spawn(self.bridge, job, callback)

    def _done(self, callback, result) -> None:
        for b in self._buttons:
            b.setEnabled(True)
        if isinstance(result, Exception):
            text = str(result)
            hint = ("  →  another program has the port open: close the Recorder / TI tools." if "denied" in text else
                    "  →  is the radar plugged in? Is the port number right?" if "cannot find" in text else "")
            self.set_status(f"Problem: {text}{hint}", RED)
            return
        callback(result)


# ====================================================================== sub-window: send a new config
class SendWindow(ToolWindow):
    def __init__(self, parent):
        super().__init__(parent, "Send new config")
        self.resize(1250, 850)
        self.cfg_box = QtWidgets.QComboBox()
        self.cfg_box.setEditable(True)
        self.cfg_box.setMinimumWidth(460)
        for p in sorted([*CONFIGS.rglob("*.cfg"), *TRY_CONFIGS.rglob("*.cfg")]):
            self.cfg_box.addItem(str(p.relative_to(session.ROOT)))
        self.cfg_box.setCurrentText(str(parent.args.cfg) if parent.args.cfg
                                    else "configs/IWR6843AOP_BP_RawADC_v2_candidate.cfg")
        self.cfg_box.activated.connect(lambda _: self._load())
        b_browse = QtWidgets.QPushButton("Browse…")
        b_browse.clicked.connect(self._browse)
        top = QtWidgets.QHBoxLayout()
        for w in (QtWidgets.QLabel("Config file:"), self.cfg_box, b_browse):
            top.addWidget(w)
        top.addStretch()

        self.editor = QtWidgets.QPlainTextEdit()
        self.editor.setFont(QtGui.QFont("Consolas", 10))
        self.editor.setLineWrapMode(QtWidgets.QPlainTextEdit.NoWrap)
        self.editor.textChanged.connect(self._changed)
        self.params = _kv_table()
        self.info = QtWidgets.QLabel()
        self.b_send = QtWidgets.QPushButton("▶  Send to radar")
        self.b_send.setStyleSheet("font-size: 15px; font-weight: bold; padding: 8px 18px;")
        self.b_send.clicked.connect(self._send)
        b_save = QtWidgets.QPushButton("Save as…")
        b_save.clicked.connect(self._save_as)
        right = QtWidgets.QVBoxLayout()
        right.addWidget(QtWidgets.QLabel("<b>This config asks the radar for:</b>"))
        right.addWidget(self.params, 1)
        right.addWidget(self.info)
        buttons = QtWidgets.QHBoxLayout()
        buttons.addWidget(self.b_send)
        buttons.addWidget(b_save)
        buttons.addStretch()
        right.addLayout(buttons)
        right_w = QtWidgets.QWidget()
        right_w.setLayout(right)
        upper = QtWidgets.QSplitter()
        upper.addWidget(self.editor)
        upper.addWidget(right_w)
        upper.setSizes([650, 600])

        self.replies = RepliesTable()
        self.bridge.row.connect(self.replies.add)
        lower = QtWidgets.QGroupBox("Board replies on COM4")
        lay_l = QtWidgets.QVBoxLayout()
        lay_l.addWidget(self.replies)
        lower.setLayout(lay_l)
        split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        split.addWidget(upper)
        split.addWidget(lower)
        split.setSizes([520, 330])

        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(self.back_bar())
        lay.addLayout(top)
        lay.addWidget(self.status)
        lay.addWidget(split, 1)
        self._buttons = [self.b_send]
        self._load()

    def _path(self) -> Path:
        p = Path(self.cfg_box.currentText().strip())
        return p if p.is_absolute() else session.ROOT / p

    def _browse(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Choose a radar cfg", str(CONFIGS), "Radar cfg (*.cfg)")
        if path:
            self.cfg_box.setCurrentText(path)
            self._load()

    def _load(self) -> None:
        try:
            self.editor.setPlainText(self._path().read_text(encoding="utf-8"))
        except OSError as exc:
            self.set_status(f"Cannot read {self._path()}: {exc}", RED)
            return
        self.editor.document().setModified(False)
        self._changed()
        self.set_status(f"Loaded {self._path().name}. Edit it if you want (% starts a comment), then ▶ Send to radar.")

    def _changed(self) -> None:
        commands = probe.commands_from_text(self.editor.toPlainText())
        try:
            _fill(self.params, param_rows(commands))
            self.info.setText(f"{len(commands)} lines will be sent"
                              + ("  (edited, not saved)" if self.editor.document().isModified() else ""))
            self.info.setStyleSheet("")
        except Exception as exc:                      # noqa: BLE001  half-typed cfg
            self.params.setRowCount(0)
            self.info.setText(f"Cannot read the numbers yet: {type(exc).__name__} {exc}")
            self.info.setStyleSheet(f"color: {AMBER};")

    def _save_as(self) -> None:
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save config as", str(CONFIGS), "Radar cfg (*.cfg)")
        if path:
            Path(path).write_text(self.editor.toPlainText(), encoding="utf-8")
            self.editor.document().setModified(False)
            self.cfg_box.setCurrentText(path)
            self.set_status(f"Saved {path}")

    def _send(self) -> None:
        commands = probe.commands_from_text(self.editor.toPlainText())
        source = self._path().name + (" (edited)" if self.editor.document().isModified() else "")
        port = self.port()

        def done(result):
            rows, error = result
            if error:
                bad = next((r for r in reversed(rows) if r.status != probe.OK), None)
                if bad is not None and bad.status == probe.SILENT:
                    self.set_status(f"✗  The radar did not answer '{bad.command}' (not a refusal): {error.splitlines()[0]}  "
                                    "Is it plugged in, and is the CLI port right?", AMBER)
                    return
                what = f"'{bad.command}' → {bad.reply}" if bad else error.splitlines()[0]
                self.set_status(f"✗  The board REFUSED this config: {what}  (red row below). "
                                "The radar keeps nothing of it.", RED)
                return
            remember_accepted(commands, source, port)
            self.changed.emit()
            self.set_status(f"✓  The board accepted all {len(rows)} lines and started. Go back to the main window and "
                            "press Load config from radar to see what the radar itself reports.", GREEN)
        self.run("Sending to the radar…", lambda: probe.send_commands(commands, port, self.bridge.row.emit), done)


# ====================================================================== sub-window: one command at a time
class ConsoleWindow(ToolWindow):
    def __init__(self, parent):
        super().__init__(parent, "Command console (COM4)")
        self.resize(1000, 600)
        self.replies = RepliesTable()
        self.line = QtWidgets.QLineEdit()
        self.line.setPlaceholderText("type one command, e.g.  version   queryDemoStatus   sensorStop   sensorStart")
        self.line.returnPressed.connect(self._send)
        b = QtWidgets.QPushButton("Send")
        b.clicked.connect(self._send)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.line, 1)
        row.addWidget(b)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(self.back_bar())
        lay.addWidget(self.status)
        lay.addWidget(self.replies, 1)
        lay.addLayout(row)
        self._buttons = [b]
        self.set_status("Done = accepted · REFUSED = rejected · no reply = the board said nothing "
                        "(it is busy while running a fast config)")

    def _send(self) -> None:
        command, port = self.line.text().strip(), self.port()
        if not command:
            return

        def done(row):
            self.replies.add(row)
            self.set_status(f"{command}  →  {row.status}",
                            GREEN if row.status == probe.OK else AMBER if row.status == probe.SILENT else RED)
            if command in ("sensorStop", "sensorStart", "version", "queryDemoStatus"):
                self.changed.emit()
        self.run(f"Sending '{command}'…", lambda: probe.send_one(command, port), done)


# ====================================================================== sub-window: checks
class ChecksWindow(ToolWindow):
    def __init__(self, parent):
        super().__init__(parent, "Checks")
        self.resize(1100, 700)
        self.replies = RepliesTable()
        self.bridge.row.connect(self.replies.add)
        self.details = QtWidgets.QPlainTextEdit()
        self.details.setReadOnly(True)
        self.details.setFont(QtGui.QFont("Consolas", 9))
        self._folder = None
        specs = [("Test wrong values", "4 broken configs; the board must refuse them all (~40 s)", self._wrong),
                 ("Frame rate: radar's own clock", "frame headers on COM5; works up to ~100 frames/s (15 s)",
                  self._uart),
                 ("Frame rate: TI DCA1000 tool", "TI's capture tool counts the raw data; any rate (10 s)", self._dca),
                 ("Compare with TI Visualizer code", "are our bytes the same as TI's? (no radar needed)", self._ti),
                 ("Open result folder", "", self._open)]
        grid = QtWidgets.QGridLayout()
        for i, (label, tip, slot) in enumerate(specs):
            b = QtWidgets.QPushButton(label)
            b.clicked.connect(slot)
            grid.addWidget(b, i, 0)
            grid.addWidget(QtWidgets.QLabel(tip), i, 1)
            if slot is not self._open:
                self._buttons.append(b)
        self.config_note = QtWidgets.QLabel()
        tabs = QtWidgets.QTabWidget()
        tabs.addTab(self.replies, "Board replies on COM4")
        tabs.addTab(self.details, "Report")
        self.tabs = tabs
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(self.back_bar())
        lay.addWidget(self.config_note)
        lay.addLayout(grid)
        lay.addWidget(self.status)
        lay.addWidget(tabs, 1)
        self.set_status("The checks use the config you sent from \"Send new config\" in this session.")

    def _cfg(self) -> Path | None:
        if not STATE["sent_cfg"]:
            self.set_status("Send a config first (main window → Send new config).", AMBER)
            return None
        return STATE["sent_cfg"]

    def showEvent(self, event) -> None:
        self.config_note.setText(f"Config used: {STATE['sent_cfg']}" if STATE["sent_cfg"] else "No config sent yet.")
        super().showEvent(event)

    def _wrong(self) -> None:
        cfg, port = self._cfg(), self.port()
        if not cfg:
            return
        self.tabs.setCurrentIndex(0)

        def done(results):
            mark_reset()
            bad = [name for name, row, passed in results if not passed]
            self.set_status(f"✗  The board did NOT refuse: {', '.join(bad)}" if bad else
                            f"✓  The board refused all {len(results)} wrong configs: it reads and checks the numbers. "
                            "(The radar was reset afterwards: send a config again.)", RED if bad else GREEN)
            self.changed.emit()
        self.run("Sending wrong values (the radar is reset between tries)…",
                 lambda: probe.negative_tests(cfg, port, probe.dca_reset(port), on_row=self.bridge.row.emit,
                                              log=lambda *a: None), done)

    def _uart(self) -> None:
        cfg, port = self._cfg(), self.port()
        if not cfg:
            return
        data_port = self.parent().data_port()
        self.tabs.setCurrentIndex(1)

        def done(res):
            self._folder = res.folder
            self.details.appendPlainText((res.folder / "report.txt").read_text(encoding="utf-8"))
            ok = res.verdict.startswith("PASS")
            self.set_status(("✓  " if ok else "!  ") + res.verdict, GREEN if ok else AMBER)
        self.run("Measuring on COM5 for 15 s…",
                 lambda: session.run(cfg, port, data_port, 15.0, log=lambda *a: None), done)

    def _dca(self) -> None:
        cfg, port = self._cfg(), self.port()
        if not cfg:
            return
        folder = STATE_DIR / f"{datetime.now():%Y%m%d_%H%M%S}_dca"
        self.tabs.setCurrentIndex(1)

        def done(res):
            self._folder = folder
            text = "\n".join(res.lines())
            (folder / "report_dca.txt").write_text(text + "\n\n" + res.log_text, encoding="utf-8")
            self.details.appendPlainText(text + "\n")
            self.set_status(f"{'✓' if res.ok else '✗'}  TI's tool measured {res.rate_hz:.2f} frames/s, "
                            f"the config asks for {res.expected_hz:.2f}", GREEN if res.ok else RED)
        self.run("Recording 10 s with TI's DCA1000 tool…",
                 lambda: ti_dca.measure(cfg, folder, port, 10.0, log=lambda *a: None), done)

    def _ti(self) -> None:
        cfg = self._cfg()
        if not cfg:
            return
        self.tabs.setCurrentIndex(1)

        def done(cmp):
            self.details.appendPlainText("\n".join(cmp.lines()) + "\n")
            self.set_status("✓  Our program writes exactly the same bytes as TI's Visualizer for this config."
                            if cmp.identical_bytes else f"!  {len(cmp.differences)} line(s) differ (see Report)",
                            GREEN if cmp.identical_bytes else AMBER)
        self.run("Comparing with TI's code…", lambda: ti_reference.compare(cfg), done)

    def _open(self) -> None:
        folder = self._folder or STATE_DIR
        if folder.exists():
            subprocess.Popen(["explorer", str(folder)])


# ====================================================================== main window: the numbers
class Window(QtWidgets.QMainWindow):
    """Empty at start. Two buttons read the radar: firmware (COM4) and config (COM5: what its frame headers say)."""

    def __init__(self, args):
        super().__init__()
        self.args = args
        self.setWindowTitle("Radar Config Check")
        self.resize(1000, 760)
        self.bridge = _Bridge()
        self.bridge.done.connect(lambda callback, result: callback(result))
        self._windows: dict[str, ToolWindow] = {}
        STATE.update(fw={}, fw_time="", radar=None, radar_time="", sent_cfg=None)

        # ---- ports
        self.port_edit = QtWidgets.QLineEdit(args.port)
        self.data_edit = QtWidgets.QLineEdit(args.data_port)
        for e in (self.port_edit, self.data_edit):
            e.setMaximumWidth(70)

        # ---- the two buttons that read the radar
        self.b_fw = QtWidgets.QPushButton("Load firmware from radar")
        self.b_cfg = QtWidgets.QPushButton("Load config from radar")
        for b, tip in ((self.b_fw, "Asks the radar on the CLI port: version and sensor state"),
                       (self.b_cfg, "Reads what the radar itself sends, 8 s: the frame headers on the data port (frame rate on the "
                                    "chip's clock) and the raw-data bursts to the DCA1000 (frame rate and bytes per "
                                    "frame, at any rate)")):
            b.setStyleSheet("font-size: 15px; font-weight: bold; padding: 10px 22px;")
            b.setToolTip(tip)
        self.b_fw.clicked.connect(self.load_firmware)
        self.b_cfg.clicked.connect(self.load_config)
        buttons = QtWidgets.QHBoxLayout()
        buttons.addWidget(self.b_fw)
        buttons.addWidget(self.b_cfg)
        buttons.addSpacing(30)
        for text, key, cls in (("Send new config…", "send", SendWindow), ("Command console…", "console", ConsoleWindow),
                               ("Checks…", "checks", ChecksWindow)):
            b = QtWidgets.QPushButton(text)
            b.setStyleSheet("padding: 8px 14px;")
            b.clicked.connect(lambda _=False, k=key, c=cls: self._open(k, c))
            buttons.addWidget(b)
        buttons.addStretch()
        buttons.addWidget(QtWidgets.QLabel("CLI port"))
        buttons.addWidget(self.port_edit)
        buttons.addWidget(QtWidgets.QLabel("Data port"))
        buttons.addWidget(self.data_edit)

        # ---- big numbers
        def card(title):
            box = QtWidgets.QGroupBox(title)
            value = QtWidgets.QLabel("—")
            value.setStyleSheet("font-size: 26px; font-weight: bold;")
            value.setWordWrap(True)
            sub = QtWidgets.QLabel("")
            sub.setWordWrap(True)
            sub.setStyleSheet(f"color: {GREY};")
            lay = QtWidgets.QVBoxLayout(box)
            lay.addWidget(value)
            lay.addWidget(sub)
            lay.addStretch()
            return box, value, sub

        b1, self.fw_value, self.fw_sub = card("Firmware")
        b2, self.rate_value, self.rate_sub = card("Frame rate")
        b3, self.state_value, self.state_sub = card("Sensor")
        cards = QtWidgets.QHBoxLayout()
        cards.addWidget(b1, 3)
        cards.addWidget(b2, 2)
        cards.addWidget(b3, 2)

        # ---- what the radar puts on the wire: one bar per frame, 100 ms of it: count the bars
        self.plot = pg.PlotWidget(background="w")
        self.plot.setFixedHeight(190)
        self.plot.setMouseEnabled(False, False)
        self.plot.hideButtons()
        self.plot.showGrid(x=True, y=False, alpha=0.4)
        self.plot.getAxis("bottom").setLabel("time (ms)")
        self.plot.getAxis("left").setStyle(showValues=False)
        self.plot.setYRange(0, 1.35, padding=0)
        self.plot.setXRange(0, WINDOW_MS, padding=0)
        self.plot.getAxis("bottom").setTickSpacing(10, 5)
        self.plot_title = QtWidgets.QLabel("Frames on the wire: press Load config from radar")
        self.plot_title.setStyleSheet("font-size: 15px; font-weight: bold;")
        plot_box = QtWidgets.QGroupBox("Look at 100 ms of the radar's output: one bar = one frame of raw ADC data")
        pl = QtWidgets.QVBoxLayout(plot_box)
        self.b_live = QtWidgets.QPushButton("▶ Live view")
        self.b_live.setToolTip("Keeps listening to the radar's raw-data stream and redraws the picture once a second. "
                               "Starts the DCA1000 stream, so do not use it while the Recorder is recording.")
        self.b_live.clicked.connect(self.toggle_live)
        head = QtWidgets.QHBoxLayout()
        head.addWidget(self.plot_title, 1)
        head.addWidget(self.b_live)
        pl.addLayout(head)
        pl.addWidget(self.plot)

        self.params = _kv_table()
        self.params_note = QtWidgets.QLabel()
        self.params_note.setWordWrap(True)
        self.params_note.setStyleSheet(f"color: {GREY};")
        self.fw_table = _kv_table()
        lower = QtWidgets.QHBoxLayout()
        left = QtWidgets.QGroupBox("What the radar reports about its config")
        ll = QtWidgets.QVBoxLayout(left)
        ll.addWidget(self.params, 1)
        ll.addWidget(self.params_note)
        right = QtWidgets.QGroupBox("Firmware details (the board's answer to 'version')")
        rl = QtWidgets.QVBoxLayout(right)
        rl.addWidget(self.fw_table)
        lower.addWidget(left, 3)
        lower.addWidget(right, 2)

        self.status = QtWidgets.QLabel("Empty. Press a Load button to read the radar.")
        self.status.setWordWrap(True)
        self.status.setStyleSheet(f"color: {GREY}; padding: 4px;")
        lay = QtWidgets.QVBoxLayout()
        lay.addLayout(buttons)
        lay.addLayout(cards)
        lay.addWidget(plot_box)
        lay.addLayout(lower, 1)
        lay.addWidget(self.status)
        central = QtWidgets.QWidget()
        central.setLayout(lay)
        self.setCentralWidget(central)
        self._live_stop = threading.Event()
        self._live_thread: threading.Thread | None = None
        self._live_view: dict | None = None
        self._live_timer = QtCore.QTimer(self)
        self._live_timer.setInterval(LIVE_REFRESH_MS)
        self._live_timer.timeout.connect(self._live_tick)
        self.reload()

    def port(self) -> str:
        return self.port_edit.text().strip()

    def data_port(self) -> str:
        return self.data_edit.text().strip()

    def _open(self, key: str, cls) -> None:
        w = self._windows.get(key)
        if w is None:
            w = cls(self)
            w.changed.connect(self.reload)
            self._windows[key] = w
        w.show()
        w.raise_()
        w.activateWindow()

    # ---- show what was read from the radar (in memory only)
    def reload(self) -> None:
        info = STATE["fw"]
        platform, sdk = info.get("Platform", ""), info.get("mmWave SDK Version", "")
        if info:
            self.fw_value.setText(f"{platform} MMW Demo {sdk}")
            self.fw_sub.setText(f"file: {FIRMWARE_FILE.get(platform, '?')}  (TI out-of-box demo, SDK {sdk})\n"
                                f"{info.get('Device Info', '')}\nRF firmware {info.get('RF F/W Version', '')}\n"
                                f"read from the board {STATE['fw_time']}")
            _fill(self.fw_table, [(k, v) for k, v in info.items() if k != "Sensor State"])
        else:
            self.fw_value.setText("—")
            self.fw_sub.setText("not read yet")
            self.fw_table.setRowCount(0)
        state = info.get("Sensor State", "")
        self.state_value.setText(state.split("=", 1)[-1].strip() if state else "—")
        self.state_sub.setText(f"read at {STATE['fw_time']}" if state else "")

        rep = STATE["radar"]
        if rep is None:
            self._draw_frames(None)
            self.rate_value.setText("—")
            self.rate_sub.setText("not read yet")
            self.params.setRowCount(0)
            self.params_note.setText("")
            return
        uart, raw, r = rep["packets"], rep["lvds"], rep["report"]
        self._draw_frames(raw)
        rows: list[tuple[str, str]] = []
        if raw:
            rows += [("Raw data: frame rate", f"{raw.frame_rate_hz:.3f} Hz  (period {raw.period_ms:.4f} ms)"),
                     ("Raw data: bytes per frame", f"{raw.bytes_per_frame}"),
                     ("Raw data: burst length", f"{raw.burst_ms:.2f} ms  (the chirps of one frame)"),
                     ("Raw data: rate", f"{raw.data_rate_mb_s:.2f} MB/s"),
                     ("Raw data: packets lost", f"{raw.lost_packets}  (regularity {raw.coherence:.2f})")]
        if uart and r:
            last = uart[-1]
            rows += [("UART: frame rate (chip clock)", f"{r.chip_rate_hz:.3f} Hz"),
                     ("UART: frames counted / lost", f"{r.frames_counted} / {r.frames_missing_on_uart}"),
                     ("UART: packet size", f"{last.total_len} bytes"),
                     ("UART: platform / SDK", f"{last.platform_text} / {last.version_text}")]
            if last.stats:
                rows += [("UART: processing per frame", f"{last.stats['interFrameProcessingTime_us'] / 1000:.2f} ms")]
        _fill(self.params, rows)
        if uart and r:
            self.rate_value.setText(f"{r.chip_rate_hz:.2f} Hz")
            self.rate_sub.setText(f"on the radar's own clock (UART frame headers), {STATE['radar_time']}")
        elif raw:
            self.rate_value.setText(f"{raw.frame_rate_hz:.2f} Hz")
            self.rate_sub.setText(f"from the radar's raw-data bursts, {raw.bytes_per_frame} B per frame, "
                                  f"{STATE['radar_time']}")
        else:
            self.rate_value.setText("no data")
            self.rate_sub.setText(f"nothing from the radar, {STATE['radar_time']}")
        notes = []
        if not uart:
            notes.append("No UART frame header (sensor not running, or the demo is too busy: below ~8 ms per frame).")
        if not raw:
            notes.append("No raw data" + (f": {rep['lvds_error']}" if rep["lvds_error"] else
                                         " from the DCA1000: the sensor is not started (send a config), or the DCA1000 is not connected."))
        notes.append("Both are the radar's own output, read without sending it anything. TI's demo has no command to read "
                     "the chirp settings back (slope, bandwidth), so those cannot be shown.")
        self.params_note.setText(" ".join(notes))

    def _draw_frames(self, raw) -> None:
        """The radar's raw-data packets over 100 ms, counted per 0.25 ms: every frame is one tall block; blocks 5 ms
        apart are 200 Hz, 10 ms apart 100 Hz. Nothing is detected or fitted here, these are the packets as they came."""
        self.plot.clear()
        if raw is None or len(raw.starts_s) < 3:
            self.plot_title.setText("Frames on the wire: " + ("no raw data" if raw is None and STATE["radar"] else
                                                               "press Load config from radar"))
            return
        bins = np.arange(0.0, WINDOW_MS + BIN_MS, BIN_MS)
        packets = raw.packet_times_s.astype(float) * 1e3
        best = None                                                  # the PC delivers a packet late now and then (Windows):
        for origin in raw.starts_s[1:max(2, len(raw.starts_s) - 22):4] * 1e3:   # show the 100 ms where it did so least
            counts, _ = np.histogram(packets - origin + 0.05, bins=bins)
            score = int(counts.max())
            if best is None or score < best[0]:
                best = (score, counts, (packets - origin + 0.05)[(packets - origin + 0.05 >= 0) & (packets - origin + 0.05 < WINDOW_MS)])
        self._draw_counts(best[1], lvds.block_starts(best[2]))

    def _draw_counts(self, counts, starts_ms) -> None:
        """What is drawn is only what was received: bars = packets per 0.25 ms; the red bar spans the first two blocks
        seen; the title counts the blocks in the picture and measures their spacing (nothing fitted or assumed)."""
        bins = np.arange(0.0, WINDOW_MS + BIN_MS, BIN_MS)
        self.plot.clear()
        self.plot.addItem(pg.BarGraphItem(x=bins[:-1] + BIN_MS / 2, height=counts / max(1, counts.max()), width=BIN_MS,
                                          brush=pg.mkBrush("#1f6feb"), pen=pg.mkPen(None)))
        n = len(starts_ms)
        if n < 2:
            self.plot_title.setText(f"{n} block in {WINDOW_MS:g} ms (too few to measure a spacing)")
            return
        spacing = float(starts_ms[-1] - starts_ms[0]) / (n - 1)      # first to last block, so one late packet cannot skew it
        self.plot.addItem(pg.PlotCurveItem([starts_ms[0], starts_ms[1]], [1.12, 1.12], pen=pg.mkPen("#b3261e", width=3)))
        label = pg.TextItem(f"{starts_ms[1] - starts_ms[0]:.2f} ms", color="#b3261e", anchor=(0, 0))
        label.setPos(starts_ms[0] + 0.5, 1.32)
        self.plot.addItem(label)
        self.plot_title.setText(f"{n} blocks in {WINDOW_MS:g} ms, {spacing:.2f} ms apart  →  {1000.0 / spacing:.0f} frames per second")

    # ---- live view: the same picture, redrawn once a second until stopped
    def toggle_live(self) -> None:
        if self._live_thread is not None:
            self.stop_live()
            return
        if not RADAR_LOCK.acquire(blocking=False):
            self.status.setText("A sub-window is talking to the radar; try again when it is done.")
            return
        self._live_stop.clear()
        self._live_view = None
        stop = self._live_stop

        def work():
            error = ""
            try:
                lvds.LiveReader(lambda view: setattr(self, "_live_view", view)).run(stop)
            except Exception as exc:                  # noqa: BLE001  DCA1000 not reachable, port busy ...
                error = str(exc)
            finally:
                RADAR_LOCK.release()
            self._live_view = {"ended": error}

        self._live_thread = threading.Thread(target=work, daemon=True)
        self._live_thread.start()
        self.b_live.setText("■ Stop")
        self.status.setText("Live: listening to the radar's raw data (nothing is sent to the radar).")
        self._live_timer.start()

    def stop_live(self) -> None:
        if self._live_thread is None:
            return
        self._live_stop.set()
        self._live_thread.join(5.0)
        self._live_end("")

    def _live_end(self, error: str) -> None:
        self._live_timer.stop()
        self._live_thread = None
        self._live_view = None
        self.b_live.setText("▶ Live view")
        if error:
            self.status.setText(f"{datetime.now():%H:%M:%S}: live view stopped: {error}")
        else:
            self.status.setText(f"{datetime.now():%H:%M:%S}: live view stopped.")
        self.reload()

    def _live_tick(self) -> None:
        view = self._live_view
        if view is None:
            return
        if "ended" in view:
            self._live_end(view["ended"])
            return
        rate, counts = view["rate_hz"], view["counts"]
        if rate is None or counts is None:
            self.plot.clear()
            self.plot_title.setText("Live: no raw data from the radar right now (is the sensor started?)")
            self.rate_value.setText("no data")
            self.rate_sub.setText(f"live, {datetime.now():%H:%M:%S}")
            return
        self._draw_counts(counts, view["starts_ms"])
        self.rate_value.setText(f"{rate:.2f} Hz")
        self.rate_sub.setText(f"live, from the radar's raw-data bursts, {datetime.now():%H:%M:%S}")
        self.status.setText(f"Live {datetime.now():%H:%M:%S}: {view['packets']} packets in the last 2.5 s, "
                            f"{view['mb_s']:.2f} MB/s from the DCA1000. "
                            + ("This is whatever the radar is running now: this app has not sent it a config."
                               if STATE["sent_cfg"] is None else ""))

    # ---- the two Load buttons
    def _job(self, label: str, job, callback) -> None:
        self.stop_live()
        if not RADAR_LOCK.acquire(blocking=False):
            self.status.setText("A sub-window is talking to the radar; try again when it is done.")
            return
        self.b_fw.setEnabled(False)
        self.b_cfg.setEnabled(False)
        self.status.setText(label)

        _spawn(self.bridge, job, callback)

    def _finish(self, result, what: str) -> bool:
        self.b_fw.setEnabled(True)
        self.b_cfg.setEnabled(True)
        if isinstance(result, Exception):
            text = str(result)
            hint = ("  →  another program has the port open: close the Recorder / TI tools." if "denied" in text else
                    "  →  is the radar plugged in? Is the port number right?" if "cannot find" in text.lower() else "")
            self.status.setText(f"{datetime.now():%H:%M:%S}: {what} failed: {text}{hint}")
            return False
        return True

    def load_firmware(self) -> None:
        port = self.port()
        self._job(f"Asking the radar on {port} …", lambda: probe.read_board(port), self._firmware_loaded)

    def _firmware_loaded(self, result) -> None:
        if not self._finish(result, "Load firmware"):
            return
        info, _rows = result
        now = f"{datetime.now():%H:%M:%S}"
        if info:
            STATE["fw"], STATE["fw_time"] = info, f"{datetime.now():%Y-%m-%d %H:%M:%S}"
            self.status.setText(f"{now}: the radar answered.")
        else:
            self.status.setText(f"{now}: the radar did not answer on {self.port()}.")
            self._offer_reboot()
        self.reload()

    def _offer_reboot(self) -> None:
        """A radar running a fast config is too busy to answer the CLI. Its firmware can only be read after a reboot,
        which stops the running sensor, so that is the user's decision."""
        if probe.dca_reset(self.port()) is None:
            return
        ask = QtWidgets.QMessageBox.question(
            self, "The radar does not answer",
            "The radar is probably running a fast config (frame period below ~8 ms) and is too busy to answer.\n\n"
            "Reboot it through the DCA1000 and read the firmware? This stops the running sensor "
            "(send the config again afterwards).")
        if ask != QtWidgets.QMessageBox.Yes:
            return
        port = self.port()

        def job():
            probe.dca_reset(port)()
            return probe.read_board(port)
        self._job(f"Rebooting the radar through the DCA1000, then asking it on {port} …", job, self._rebooted)

    def _rebooted(self, result) -> None:
        if not self._finish(result, "Reboot"):
            return
        info, _rows = result
        if info:
            STATE["fw"], STATE["fw_time"] = info, f"{datetime.now():%Y-%m-%d %H:%M:%S}"
            STATE["radar"] = None                        # the readings belonged to the config that was running
            self.status.setText(f"{datetime.now():%H:%M:%S}: the radar was rebooted (sensor stopped) and answered.")
        else:
            self.status.setText(f"{datetime.now():%H:%M:%S}: still no answer after the reboot: check the USB cable and port.")
        self.reload()

    def load_config(self) -> None:
        port = self.data_port()

        def job():
            out = {"packets": [], "lvds": None, "lvds_error": "", "uart_error": ""}
            try:
                out["packets"] = session.listen(port, 4.0)
            except Exception as exc:                  # noqa: BLE001  port busy: still read the raw data
                out["uart_error"] = str(exc)
            try:
                out["lvds"] = lvds.listen(4.0)
            except Exception as exc:                  # noqa: BLE001  DCA1000 not reachable
                out["lvds_error"] = str(exc)
            return out
        self._job(f"Reading the radar: {port} frame headers (4 s), then the DCA1000 raw data (4 s) …", job,
                  self._config_loaded)

    def _config_loaded(self, result) -> None:
        if not self._finish(result, "Load config"):
            return
        result["report"] = tiuart.rate_report(result["packets"]) if result["packets"] else None
        STATE["radar"] = result
        STATE["radar_time"] = f"{datetime.now():%Y-%m-%d %H:%M:%S}"
        got = [name for name, ok in (("UART frame headers", result["packets"]), ("raw data", result["lvds"])) if ok]
        errors = " ".join(f"{e}" for e in (result["uart_error"], result["lvds_error"]) if e)
        self.status.setText(f"{datetime.now():%H:%M:%S}: " + (("got " + " and ".join(got)) if got else
                                                              "nothing received") + (f" ({errors})" if errors else ""))
        self.reload()

    def closeEvent(self, event) -> None:
        self.stop_live()
        for w in self._windows.values():
            w.close()
        super().closeEvent(event)


def main(args) -> int:
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    w = Window(args)
    w.show()
    return app.exec_()
