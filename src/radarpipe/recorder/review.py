"""The review program: a recorded session of the Radar BP Recorder on one time axis.

    radarpipe review [<session folder>] [--out recordings/sessions] [--lang vi]     (or RadarBPReview.bat)

Left: the sessions of the folder (newest first; marked when Omron numbers are missing), who and how,
the Omron measurements with their times and the delays to the radar, editable SYS / DIA / PR (the
numbers written on paper can be typed here, or corrected; bp_readings.csv is replaced whole, the
frames of the two Space presses never change), the radar segments with their QC.
Right, one time axis (seconds from radar frame 0): chest displacement; radar heart rate, the Polar
H10's heart rate (report delay taken off) and the Omron pulse; the Omron SBP / DBP at the middle of
each measurement, with the measurement as a bar; radar breathing rate. Omron measurements are
shaded orange, the 5 s between the Omron's numbers and the radar grey, radar segments blue.

The radar part (recorder.timeline.compute) runs in a worker thread and is kept in
<session>/derived/review/. No blood pressure is estimated or shown other than the Omron's.
"""
from __future__ import annotations

from pathlib import Path
import os
import subprocess
import sys
import threading

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets
import pyqtgraph as pg

from radarpipe.h10.sync import REPORT_DELAY_S
from radarpipe.recorder import plan as P, timeline as T
from radarpipe.recorder.explorer import label as _label
from radarpipe.recorder.store import READINGS_FILE, fill_readings, load_session, save_readings
from radarpipe.recorder.strings import texts
from radarpipe.viz.style import GRID, INK_2, RAMPS, SERIES, SURFACE

ACCENT, ORANGE, GREEN, RED = SERIES[0], SERIES[1], SERIES[2], RAMPS["diverging"][3]
SHADE = {"omron": (235, 104, 52, 45), "guard": (137, 135, 129, 45), "radar": (42, 120, 214, 30)}
EDIT_COLUMNS = (4, 5, 6)            # SYS, DIA, PR in the Omron table
QUIET_WARNINGS = ("data_loss", "frames", "no_data")      # warnings not drawn as lines (the loss is in the text)
MAX_MARKS = 60                      # event lines per plot at most


def _clock(seconds) -> str:
    if seconds is None:
        return ""
    seconds = max(0.0, float(seconds))
    return f"{int(seconds // 60)}:{seconds % 60:04.1f}"


def _number(value) -> str:
    return "" if value in ("", None) else str(value)


def sessions_in(root: Path) -> list[Path]:
    """Session folders under `root` (those with adc_data.bin and bp_readings.csv), newest first."""
    root = Path(root)
    found = [p for p in root.iterdir() if (p / "adc_data.bin").exists() and (p / READINGS_FILE).exists()] if root.exists() else []
    return sorted(found, key=lambda p: (p / "adc_data.bin").stat().st_mtime, reverse=True)    # not the folder: the review writes in it


def missing_numbers(folder: Path) -> int:
    """Omron measurements of a session that have no numbers yet."""
    try:
        session = load_session(folder)
    except Exception:
        return 0
    return sum(1 for row in T.omron_rows(session) if not row["typed"])


class _Bridge(QtCore.QObject):
    progress = QtCore.pyqtSignal(int, float)        # generation, share done
    done = QtCore.pyqtSignal(int, object)           # generation, timeline dict or the text of what went wrong


class ReviewWindow(QtWidgets.QMainWindow):
    def __init__(self, args, confirm=None, back=None):
        """`back`: what '← back to recording' does when the Recorder opened this window (bring it to the front
        and go home); None for the program on its own, where the button starts the 5-minute Recorder."""
        super().__init__()
        self._back = back
        self.args, self.t = args, texts(args.lang)
        self._confirm = confirm or (lambda q: QtWidgets.QMessageBox.question(self, self.t["rv_title"], q)
                                    == QtWidgets.QMessageBox.Yes)
        self.session = None
        self.timeline: dict | None = None
        self._generation = 0
        self.bridge = _Bridge()
        self.bridge.progress.connect(self._on_progress)
        self.bridge.done.connect(self._on_done)
        self.setWindowTitle(self.t["rv_title"])
        self.resize(1600, 950)
        self._build()
        self.root = Path(args.out)
        self.fill_list()
        if getattr(args, "session", None):
            self.open(Path(args.session))
        elif self.list.count():
            self.list.setCurrentRow(0)

    # ------------------------------------------------------------------ layout
    def _build(self) -> None:
        t = self.t
        side = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(side)
        self.b_back = QtWidgets.QPushButton(t["rv_back"])
        self.b_back.setStyleSheet(f"QPushButton {{ padding: 7px 14px; font-weight: 600; border: 1px solid {ACCENT}; "
                                  f"border-radius: 6px; background: #dce9f9; }}")
        self.b_back.clicked.connect(self.back)
        lay.addWidget(self.b_back)
        lay.addWidget(_label(t["rv_sessions"], 15, bold=True))
        self.list = QtWidgets.QListWidget()
        self.list.setMaximumHeight(180)
        self.list.currentItemChanged.connect(lambda item, _: item is not None and self.open(Path(item.data(QtCore.Qt.UserRole))))
        lay.addWidget(self.list)
        browse = QtWidgets.QPushButton(t["rv_open"])
        browse.clicked.connect(self.browse)
        lay.addWidget(browse)
        self.l_info = _label("", 12)
        self.l_info.setTextFormat(QtCore.Qt.RichText)
        lay.addWidget(self.l_info)
        lay.addWidget(_label(t["rv_omron_title"], 13, bold=True))
        self.table = QtWidgets.QTableWidget(0, len(t["rv_cols"]))
        self.table.setHorizontalHeaderLabels(t["rv_cols"])
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        self.table.setMinimumHeight(120)
        lay.addWidget(self.table)
        row = QtWidgets.QHBoxLayout()
        self.b_save = QtWidgets.QPushButton(t["btn_entry_save"])
        self.b_save.clicked.connect(self.save)
        row.addWidget(self.b_save)
        row.addStretch(1)
        lay.addLayout(row)
        self.l_msg = _label("", 12, bold=True)
        lay.addWidget(self.l_msg)
        lay.addWidget(_label(t["rv_radar_title"], 13, bold=True))
        self.l_radar = _label("", 12)
        lay.addWidget(self.l_radar)
        self.l_sync = _label("", 11, color=INK_2)
        lay.addWidget(self.l_sync)
        lay.addStretch(1)
        right = QtWidgets.QWidget()
        box = QtWidgets.QVBoxLayout(right)
        self.l_state = _label("", 12, color=INK_2)
        box.addWidget(self.l_state)
        self.graphs = pg.GraphicsLayoutWidget()
        self.graphs.setBackground(SURFACE)                 # no global options: the Recorder may have opened it
        box.addWidget(self.graphs, 1)
        g = self.graphs
        self.p_disp = g.addPlot(row=0, col=0, title="Chest displacement (mm)")
        self.p_hr = g.addPlot(row=1, col=0, title="Heart rate (/min): radar, Polar H10 (delay taken off), Omron pulse")
        self.p_bp = g.addPlot(row=2, col=0, title="Omron SBP / DBP (mmHg) at the middle of each measurement")
        self.p_rr = g.addPlot(row=3, col=0, title="Radar breathing rate (/min)")
        for p in (self.p_disp, self.p_hr, self.p_bp, self.p_rr):
            p.showGrid(x=True, y=True, alpha=0.3)
            p.setLabel("bottom", "time from radar frame 0 (s)")
            if p is not self.p_disp:
                p.setXLink(self.p_disp)
        self.p_hr.addLegend(offset=(10, 5))
        self.p_bp.addLegend(offset=(10, 5))
        splitter = QtWidgets.QSplitter()
        splitter.addWidget(side)
        splitter.addWidget(right)
        splitter.setSizes([560, 1040])
        self.setCentralWidget(splitter)

    def fill_list(self) -> None:
        self.list.blockSignals(True)
        self.list.clear()
        for folder in sessions_in(self.root):
            missing = missing_numbers(folder)
            item = QtWidgets.QListWidgetItem(folder.name + (f"   · {self.t['rv_unentered']} ({missing})" if missing else ""))
            item.setData(QtCore.Qt.UserRole, str(folder))
            if missing:
                item.setForeground(QtGui.QBrush(QtGui.QColor(ORANGE)))
            self.list.addItem(item)
        if not self.list.count():
            self.l_state.setText(self.t["rv_none"].format(path=self.root))
        self.list.blockSignals(False)

    def browse(self) -> None:
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, self.t["rv_open"], str(self.root))
        if folder:
            folder = Path(folder)
            if (folder / "adc_data.bin").exists():
                self.root = folder.parent
                self.fill_list()
                self.open(folder)
            else:
                self.root = folder
                self.fill_list()
                if self.list.count():
                    self.list.setCurrentRow(0)

    # ------------------------------------------------------------------ a session
    def open(self, folder: Path) -> None:
        try:
            session = load_session(folder)
        except Exception as exc:
            return self.l_state.setText(f"{folder}: {type(exc).__name__}: {exc}")
        self.session, self.timeline = session, None
        # the list shows which session is open: without a current row Qt picks the first one when the list gets the
        # focus, and that would open it instead of the one asked for
        self.list.blockSignals(True)
        for row in range(self.list.count()):
            if Path(self.list.item(row).data(QtCore.Qt.UserRole)).resolve() == Path(folder).resolve():
                self.list.setCurrentRow(row)
        self.list.blockSignals(False)
        self._show_text()
        self._draw()
        self._generation += 1
        generation = self._generation
        self.l_state.setText(self.t["rv_computing"].format(pct=0))

        def work() -> None:
            try:
                result = T.compute(session, progress=lambda share: self.bridge.progress.emit(generation, share))
            except Exception as exc:
                result = f"{type(exc).__name__}: {exc}"
            self.bridge.done.emit(generation, result)

        threading.Thread(target=work, daemon=True).start()

    def _on_progress(self, generation: int, share: float) -> None:
        if generation == self._generation:
            self.l_state.setText(self.t["rv_computing"].format(pct=100 * share))

    def _on_done(self, generation: int, result) -> None:
        if generation != self._generation:
            return                                          # another session was opened meanwhile
        if isinstance(result, str):
            self.l_state.setText(self.t["rv_failed"].format(why=result))
            return
        self.timeline = result
        self.l_state.setText(self.t["rv_ready"].format(bin=int(result["chest_bin"]), m=float(result["chest_m"])))
        self._draw()

    def _show_text(self) -> None:
        t, s = self.t, T.summary(self.session)
        yes = lambda flag: t["rv_yes"] if flag else t["rv_no"]
        rows = [(t["rv_subject"], s["subject"]), (t["rv_operator"], s["operator"]), (t["rv_started"], s["started"]),
                (t["rv_plan"], f"{s['plan']} ({s['protocol']})"), (t["rv_length"], _clock(s["seconds"])),
                (t["rv_lost"], s["frames_lost"]), (t["rv_config"], f"{s['config']} · {s['config_sha256'][:12]}"),
                (t["rv_distance"], _number(s["distance_cm"])), (t["rv_omron_model"], s["omron_model"]),
                (t["rv_arm"], s["cuff_arm"]), (t["rv_h10"], yes(s["h10"])), (t["rv_clock"], yes(s["frame_clock"])),
                ("Omron", f"{s['readings_typed']} / {s['readings']} · {s['omron_entry']}")]
        self.l_info.setText(f"<b>{s['folder']}</b><br>" + "<br>".join(f"{k}: <b>{v}</b>" for k, v in rows)
                            + (f"<br>{s['notes']}" if s["notes"] else ""))
        self.omron = T.omron_rows(self.session)
        self.table.setRowCount(len(self.omron))
        for i, row in enumerate(self.omron):
            cells = (row["name"], _clock(row["start_s"]), _clock(row["numbers_s"]), _clock(row["reading_s"]),
                     _number(row["sbp"]), _number(row["dbp"]), _number(row["pr"]),
                     "" if row["to_radar_s"] is None else f"{row['to_radar_s']:.2f}",
                     "" if row["from_radar_s"] is None else f"{row['from_radar_s']:.2f}")
            for column, text in enumerate(cells):
                item = QtWidgets.QTableWidgetItem(text)
                if column not in EDIT_COLUMNS:
                    item.setFlags(item.flags() & ~QtCore.Qt.ItemIsEditable)
                elif not row["typed"]:
                    item.setBackground(QtGui.QBrush(QtGui.QColor("#fde7dc")))
                self.table.setItem(i, column, item)
        self.l_radar.setText("<br>".join(t["rv_radar"].format(name=r["name"], start=_clock(r["start_s"]), end=_clock(r["end_s"]),
                                                              s=r["seconds"], qc=r["qc"]) for r in T.radar_rows(self.session)))
        self.l_sync.setText(t["rv_sync"].format(delay=REPORT_DELAY_S, guard=s["guard_s"]))
        self.l_msg.setText("")

    # ------------------------------------------------------------------ pictures
    def _shade(self, plot) -> None:
        session, fps = self.session, self.session.config.frame_rate_hz
        spans = [("omron", r["start_s"], r["numbers_s"]) for r in self.omron]
        spans += [("guard", r["numbers_s"], r["numbers_s"] + r["to_radar_s"]) for r in self.omron if r["to_radar_s"]]
        spans += [("radar", r["start_s"], r["end_s"]) for r in T.radar_rows(session)]
        for kind, a, b in spans:
            region = pg.LinearRegionItem((a, b), movable=False, brush=pg.mkBrush(*SHADE[kind]), pen=pg.mkPen(None))
            region.setZValue(-10)
            plot.addItem(region)
        # a session that lost frames has a warning per change of the loss (20261005_Nhan_lan1: 616); the count is in the
        # text on the left, and hundreds of lines per plot make the window hang
        marks = [e for e in session.events if e["type"] in ("note", "position_override", "intruder_start")
                 or (e["type"] == "warning" and not str(e["value"]).startswith(QUIET_WARNINGS))]
        for e in marks[:MAX_MARKS]:
            line = pg.InfiniteLine(e["frame"] / fps, angle=90, pen=pg.mkPen(GRID, style=QtCore.Qt.DashLine))
            line.setToolTip(f"{e['type']}: {e['value']}")
            plot.addItem(line)

    def _draw(self) -> None:
        for p in (self.p_disp, self.p_hr, self.p_bp, self.p_rr):
            p.clear()
            self._shade(p)
        tl, omron = self.timeline, [r for r in self.omron if r["typed"]]
        if tl is not None:
            self.p_disp.plot(tl["t_disp_s"], tl["disp_mm"], pen=pg.mkPen(ACCENT, width=1))
            self.p_hr.plot(tl["t_rate_s"], tl["radar_hr_bpm"], pen=pg.mkPen(ACCENT, width=2), symbol="o", symbolSize=4,
                           symbolBrush=ACCENT, name="radar", connect="finite")
            self.p_rr.plot(tl["t_rate_s"], tl["radar_rr_bpm"], pen=pg.mkPen(ACCENT, width=2), symbol="o", symbolSize=4,
                           symbolBrush=ACCENT, connect="finite")
        t_h10, hr_h10 = T.h10_series(self.session.path)
        if len(t_h10):
            self.p_hr.plot(t_h10, hr_h10, pen=pg.mkPen(GREEN, width=1.5), name="Polar H10")
        if omron:
            at = np.array([r["reading_s"] for r in omron])
            self.p_hr.plot(at, [r["pr"] for r in omron], pen=None, symbol="s", symbolSize=11, symbolBrush=ORANGE, name="Omron PR")
            for key, colour, mark in (("sbp", RED, "t1"), ("dbp", ACCENT, "t")):
                self.p_bp.plot(at, [r[key] for r in omron], pen=None, symbol=mark, symbolSize=13, symbolBrush=colour,
                               name=key.upper())
            for r in omron:
                for key in ("sbp", "dbp"):
                    self.p_bp.plot([r["start_s"], r["numbers_s"]], [r[key], r[key]], pen=pg.mkPen(ORANGE, width=2))
                text = pg.TextItem(f"{r['sbp']}/{r['dbp']}", color=INK_2, anchor=(0.5, 1.2))   # the name is in the table
                text.setPos(r["reading_s"], r["sbp"])
                self.p_bp.addItem(text)

    def back(self) -> None:
        """Back to recording: the Recorder that opened this window, else a new 5-minute Recorder (its own process,
        from the project folder, as RadarBP5min.bat starts it)."""
        if self._back is not None:
            self._back()
        else:
            project = Path(__file__).resolve().parents[3]
            subprocess.Popen([sys.executable, "-X", "utf8", "-m", "radarpipe", "recorder", "--builtin", "5min",
                              "--lang", self.args.lang], cwd=project,
                             env={**os.environ, "PYTHONPATH": str(project / "src")})
        self.close()

    # ------------------------------------------------------------------ Omron numbers
    def save(self) -> None:
        """The SYS / DIA / PR columns into bp_readings.csv (as the Recorder's entry page checks them)."""
        if self.session is None:
            return
        t, values, unusual = self.t, {}, []
        for i, row in enumerate(self.omron):
            typed = [(self.table.item(i, c).text() if self.table.item(i, c) else "").strip() for c in EDIT_COLUMNS]
            if not any(typed):
                continue
            if not all(x.isdigit() for x in typed):
                return self.l_msg.setText(t["entry_bad"].format(name=row["name"], why=t["err_fields"]))
            sbp, dbp, pr = (int(x) for x in typed)
            error, odd = P.check_reading(sbp, dbp, pr)
            if error:
                return self.l_msg.setText(t["entry_bad"].format(name=row["name"], why=t[error]))
            if odd:
                unusual.append(f"{row['name']} {sbp}/{dbp} PR {pr}")
            if (sbp, dbp, pr) != (row["sbp"], row["dbp"], row["pr"]):
                values[int(row["reading_id"])] = (sbp, dbp, pr)
        if unusual and not self._confirm(t["ask_unusual"].format(which="; ".join(unusual))):
            return
        folder = self.session.path
        try:
            save_readings(folder, fill_readings(self.session.readings, values))
        except OSError as exc:
            return self.l_msg.setText(f"{READINGS_FILE}: {exc}")
        self.session = load_session(folder)
        self._show_text()
        self._draw()
        self.l_msg.setText(t["entry_saved"].format(n=len(values), path=folder / READINGS_FILE))
        current = self.list.currentRow()
        self.fill_list()
        self.list.blockSignals(True)
        self.list.setCurrentRow(current)
        self.list.blockSignals(False)


def run(args) -> int:
    """Entry point of `radarpipe review`."""
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    pg.setConfigOptions(antialias=True, foreground=INK_2)
    window = ReviewWindow(args)
    window.show()
    return app.exec_()
