"""Radar Config Check: a dashboard of what the radar runs, with the tools in windows of their own.

    radarpipe cfgverify [--cfg <file>] [--port COM4] [--data-port COM5]          (or double-click CfgVerify.bat)

Main window (numbers only): firmware, frame rate, sensor state and the parameters of the config the board last
accepted, plus the last measured frame rate.
Sub-windows: "Send new config" (edit a cfg, send it, see every reply on COM4), "Command console" (one command at a
time), "Checks" (wrong values must be refused; frame rate measured on the radar's clock or with TI's DCA1000 tool).
What is shown survives a restart: verify/last_accepted.cfg, last_firmware.json, last_measure.json.
"""
from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import subprocess
import threading

from PyQt5 import QtCore, QtGui, QtWidgets

from radarpipe.cfgverify import probe, session, ti_dca, ti_reference
from radarpipe.config import RadarConfig

CONFIGS = session.ROOT / "configs"
TRY_CONFIGS = session.ROOT / "apps" / "config_check" / "configs"      # cfgs for testing the tool only
STATE_DIR = session.ROOT / "verify"
LAST_ACCEPTED = STATE_DIR / "last_accepted.cfg"
LAST_FIRMWARE = STATE_DIR / "last_firmware.json"
LAST_MEASURE = STATE_DIR / "last_measure.json"
FIRMWARE_FILE = {"xWR68xx": "xwr68xx_mmw_demo.bin"}      # the TI out-of-box demo binary of each platform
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


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _write_json(path: Path, data: dict) -> None:
    STATE_DIR.mkdir(exist_ok=True)
    path.write_text(json.dumps(data, indent=1), encoding="utf-8")


def remember_accepted(commands: list[str], source: str, port: str) -> None:
    STATE_DIR.mkdir(exist_ok=True)
    now = f"{datetime.now():%Y-%m-%d %H:%M:%S}"
    head = f"% accepted {now} on {port} (Done on every line); from {source}\n"
    LAST_ACCEPTED.write_text(head + "\n".join(commands) + "\n", encoding="utf-8")
    fw = _read_json(LAST_FIRMWARE)                    # sensorStart answered Done: the sensor runs from now on
    fw.setdefault("info", {})["Sensor State"] = "2 = started (running)"
    fw["state_time"] = f"{now} (sensorStart answered Done)"
    fw.pop("silent", None)
    _write_json(LAST_FIRMWARE, fw)


def mark_reset(why: str) -> None:
    """The radar was rebooted: it runs nothing and has forgotten its config."""
    if LAST_ACCEPTED.exists():
        LAST_ACCEPTED.unlink()
    fw = _read_json(LAST_FIRMWARE)
    fw.setdefault("info", {})["Sensor State"] = "0 = init (not started)"
    fw["state_time"] = f"{datetime.now():%Y-%m-%d %H:%M:%S} ({why})"
    fw.pop("silent", None)
    _write_json(LAST_FIRMWARE, fw)


def remember_measure(rate_hz: float, expected_hz: float, how: str) -> None:
    _write_json(LAST_MEASURE, {"rate_hz": rate_hz, "expected_hz": expected_hz, "how": how,
                               "time": f"{datetime.now():%Y-%m-%d %H:%M:%S}"})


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
        if not RADAR_LOCK.acquire(blocking=False):
            self.set_status("Another window is talking to the radar; wait until it finishes.", AMBER)
            return
        for b in self._buttons:
            b.setEnabled(False)
        self.set_status(status)

        def work():
            try:
                result = job()
            except Exception as exc:                  # noqa: BLE001  port busy, radar unplugged ...
                result = exc
            finally:
                RADAR_LOCK.release()
            self.bridge.done.emit(callback, result)

        threading.Thread(target=work, daemon=True).start()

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
                what = f"'{bad.command}' → {bad.reply}" if bad else error.splitlines()[0]
                self.set_status(f"✗  The board REFUSED this config: {what}  (red row below). "
                                "The radar keeps nothing of it.", RED)
                return
            remember_accepted(commands, source, port)
            self.changed.emit()
            self.set_status(f"✓  The board accepted all {len(rows)} lines and started. The main window now shows "
                            "this config.", GREEN)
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
        self.set_status("The checks use the config the board last accepted (see the main window).")

    def _cfg(self) -> Path | None:
        if not LAST_ACCEPTED.exists():
            self.set_status("Send a config first (main window → Send new config).", AMBER)
            return None
        return LAST_ACCEPTED

    def showEvent(self, event) -> None:
        self.config_note.setText(f"Config used: {LAST_ACCEPTED}" if LAST_ACCEPTED.exists() else "No config sent yet.")
        super().showEvent(event)

    def _wrong(self) -> None:
        cfg, port = self._cfg(), self.port()
        if not cfg:
            return
        self.tabs.setCurrentIndex(0)

        def done(results):
            mark_reset("the wrong-values test reset it")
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
        data_port = self.parent().args.data_port
        self.tabs.setCurrentIndex(1)

        def done(res):
            self._folder = res.folder
            self.details.appendPlainText((res.folder / "report.txt").read_text(encoding="utf-8"))
            if res.report:
                remember_measure(res.report.chip_rate_hz, 1e3 / RadarConfig.from_file(cfg).frame_period_ms,
                                 "radar's own clock (COM5 frame headers)")
                self.changed.emit()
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
            remember_measure(res.rate_hz, res.expected_hz, "TI DCA1000 CLI (raw data counted by TI's tool)")
            self.changed.emit()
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
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.setWindowTitle("Radar Config Check")
        self.resize(1000, 760)
        self.bridge = _Bridge()
        self.bridge.done.connect(lambda callback, result: callback(result))
        self._windows: dict[str, ToolWindow] = {}

        # ---- toolbar: the sub-windows
        bar = self.addToolBar("tools")
        bar.setMovable(False)
        bar.setToolButtonStyle(QtCore.Qt.ToolButtonTextOnly)
        bar.addAction("⟳  Refresh from radar", self.refresh_from_radar)
        bar.addSeparator()
        bar.addAction("Send new config…", lambda: self._open("send", SendWindow))
        bar.addAction("Command console…", lambda: self._open("console", ConsoleWindow))
        bar.addAction("Checks…", lambda: self._open("checks", ChecksWindow))
        bar.addSeparator()
        bar.addWidget(QtWidgets.QLabel("  Radar CLI port: "))
        self.port_edit = QtWidgets.QLineEdit(args.port)
        self.port_edit.setMaximumWidth(70)
        bar.addWidget(self.port_edit)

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

        self.params = _kv_table()
        self.params_note = QtWidgets.QLabel()
        self.params_note.setWordWrap(True)
        self.params_note.setStyleSheet(f"color: {GREY};")
        self.fw_table = _kv_table()
        lower = QtWidgets.QHBoxLayout()
        left = QtWidgets.QGroupBox("Parameters running on the radar")
        ll = QtWidgets.QVBoxLayout(left)
        ll.addWidget(self.params, 1)
        ll.addWidget(self.params_note)
        right = QtWidgets.QGroupBox("Firmware details (the board's answer to 'version')")
        rl = QtWidgets.QVBoxLayout(right)
        rl.addWidget(self.fw_table)
        lower.addWidget(left, 3)
        lower.addWidget(right, 2)

        self.status = QtWidgets.QLabel()
        self.status.setStyleSheet(f"color: {GREY}; padding: 4px;")
        lay = QtWidgets.QVBoxLayout()
        lay.addLayout(cards)
        lay.addLayout(lower, 1)
        lay.addWidget(self.status)
        central = QtWidgets.QWidget()
        central.setLayout(lay)
        self.setCentralWidget(central)

        self.reload()
        QtCore.QTimer.singleShot(300, self.refresh_from_radar)
        self._stamp = None
        self._watch = QtCore.QTimer(self)                 # show changes made by any window or process at once
        self._watch.timeout.connect(self._watch_files)
        self._watch.start(2000)

    def _watch_files(self) -> None:
        stamp = tuple(p.stat().st_mtime if p.exists() else 0 for p in (LAST_ACCEPTED, LAST_FIRMWARE, LAST_MEASURE))
        if stamp != self._stamp:
            self._stamp = stamp
            self.reload()

    def port(self) -> str:
        return self.port_edit.text().strip()

    def _open(self, key: str, cls) -> None:
        w = self._windows.get(key)
        if w is None:
            w = cls(self)
            w.changed.connect(self.reload)
            self._windows[key] = w
        w.show()
        w.raise_()
        w.activateWindow()

    # ---- what is shown comes from the files in verify/, so it survives a restart
    def reload(self) -> None:
        fw = _read_json(LAST_FIRMWARE)
        info = fw.get("info", {})
        platform, sdk = info.get("Platform", ""), info.get("mmWave SDK Version", "")
        if info:
            self.fw_value.setText(f"{platform} MMW Demo {sdk}")
            fname = FIRMWARE_FILE.get(platform, "?")
            self.fw_sub.setText(f"file: {fname}  (TI out-of-box demo, SDK {sdk})\n"
                                f"{info.get('Device Info', '')}\nRF firmware {info.get('RF F/W Version', '')}\n"
                                f"read from the board {fw.get('time', '')}")
            _fill(self.fw_table, [(k, v) for k, v in info.items() if k not in ("Sensor State",)])
        else:
            self.fw_value.setText("not read yet")
            self.fw_sub.setText("press ⟳ Refresh from radar")

        state = info.get("Sensor State", "")
        self.state_value.setText(state.split("=", 1)[-1].strip() if state else "unknown")
        self.state_sub.setText(f"since {fw.get('state_time') or fw.get('time', '')}" if state else "")
        if fw.get("silent"):
            self.state_sub.setText(self.state_sub.text() + f"\nnot answering commands since {fw['silent']} "
                                   "(busy running a fast config)")

        if LAST_ACCEPTED.exists():
            text = LAST_ACCEPTED.read_text(encoding="utf-8")
            head = text.splitlines()[0].lstrip("% ") if text.startswith("%") else ""
            commands = probe.commands_from_text(text)
            try:
                rows = param_rows(commands)
                cfg = RadarConfig.from_commands(commands)
                _fill(self.params, rows)
                self.rate_value.setText(f"{1e3 / cfg.frame_period_ms:g} Hz")
            except Exception:                         # noqa: BLE001
                self.params.setRowCount(0)
                self.rate_value.setText("?")
            self.params_note.setText(f"Config the board last accepted: {head}. TI's demo cannot read its settings "
                                     "back; this is what it confirmed with 'Done'. Lost when the radar is reset.")
            m = _read_json(LAST_MEASURE)
            self.rate_sub.setText(f"set by the config;\nmeasured {m['rate_hz']:.2f} Hz by {m['how']}, {m['time']}"
                                  if m else "set by the config; not measured yet (Checks…)")
        else:
            self.rate_value.setText("—")
            self.rate_sub.setText("no config running (none sent yet, or the radar was reset): Send new config…")
            self.params.setRowCount(0)
            self.params_note.setText("")

    def refresh_from_radar(self) -> None:
        if not RADAR_LOCK.acquire(blocking=False):
            self.status.setText("A sub-window is talking to the radar; refresh later.")
            return
        self.status.setText("Reading firmware and sensor state from the radar…")
        port = self.port()

        def work():
            try:
                result = probe.read_board(port)
            except Exception as exc:                  # noqa: BLE001
                result = exc
            finally:
                RADAR_LOCK.release()
            self.bridge.done.emit(self._refreshed, result)

        threading.Thread(target=work, daemon=True).start()

    def _refreshed(self, result) -> None:
        now = f"{datetime.now():%H:%M:%S}"
        if isinstance(result, Exception):
            self.status.setText(f"{now}: cannot open {self.port()}: {result}")
            return
        info, rows = result
        if info:
            stamp = f"{datetime.now():%Y-%m-%d %H:%M:%S}"
            _write_json(LAST_FIRMWARE, {"info": info, "time": stamp, "state_time": f"{stamp} (queryDemoStatus)"})
            self.status.setText(f"{now}: the radar answered.")
        else:
            fw = _read_json(LAST_FIRMWARE)
            fw["silent"] = now
            _write_json(LAST_FIRMWARE, fw)
            self.status.setText(f"{now}: the radar did not answer. It is probably running a fast config and too busy "
                                "to talk; the values shown are the last ones it gave.")
        self.reload()

    def closeEvent(self, event) -> None:
        for w in self._windows.values():
            w.close()
        super().closeEvent(event)


def main(args) -> int:
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    w = Window(args)
    w.show()
    return app.exec_()
