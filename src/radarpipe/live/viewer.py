"""PyQt5 + pyqtgraph OpenGL window: 3-D room with the radar, moving-reflector points and a box
around the person, the live readouts as numbers (range, direction, movement, breathing, heart
rate, blood pressure) and one plot, the person's movement over the last minute. The signal
plots (displacement, BP waveform, BP trend, power along range) were removed: the demo shows
values, and every curve redrawn ten times a second competes with the processing.

Coordinates: radar at the origin, x to the right, y along the beam, z up (metres).
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
import pyqtgraph.opengl as gl
from PyQt5 import QtCore, QtGui, QtWidgets

from radarpipe import labeling
from radarpipe.bp.readings import READING_S
from radarpipe.live.engine import LiveEngine, Snapshot
from radarpipe.live.tracking import MODERATE, MOTION_LEVELS, SLIGHT, STILL, STRONG
from radarpipe.viz.style import INK, INK_2, MUTED, SERIES, SURFACE

# stick-figure joints: head drawn as a sphere, the rest as bones (illustration only: the radar
# measures where the chest moves, not the pose)
BONES = [("neck", "hip"), ("neck", "l_shoulder"), ("neck", "r_shoulder"), ("l_shoulder", "l_elbow"),
         ("l_elbow", "l_hand"), ("r_shoulder", "r_elbow"), ("r_elbow", "r_hand"), ("hip", "l_hip"),
         ("hip", "r_hip"), ("l_hip", "l_knee"), ("l_knee", "l_foot"), ("r_hip", "r_knee"), ("r_knee", "r_foot")]
MAX_OTHERS = 3
EXPERIMENTAL_NOTE = ("Experimental: on people the model has not seen it has not been shown to be better than "
                     "always saying the average. Not a measurement.")
# movement level -> shade of one hue, light to dark (an ordered magnitude, not a category)
MOTION_SHADES = {STILL: "#b7d3f2", SLIGHT: "#7fb0e8", MODERATE: "#2a78d6", STRONG: "#144a8a"}
EDGES = [(0, 1), (1, 3), (3, 2), (2, 0), (4, 5), (5, 7), (7, 6), (6, 4), (0, 4), (1, 5), (2, 6), (3, 7)]


def _rgba(hex_color: str, alpha: float = 1.0) -> tuple[float, float, float, float]:
    c = QtGui.QColor(hex_color)
    return (c.redF(), c.greenF(), c.blueF(), alpha)


def box_lines(lo, hi) -> np.ndarray:
    """24 vertices (12 edges) of an axis-aligned box for GLLinePlotItem(mode='lines')."""
    corners = np.array([[x, y, z] for z in (lo[2], hi[2]) for y in (lo[1], hi[1]) for x in (lo[0], hi[0])])
    return np.array([corners[i] for edge in EDGES for i in edge])


def avatar(chest: np.ndarray, floor_z: float) -> tuple[dict, bool]:
    """Joint positions of a person whose chest is at `chest`, facing the radar at the origin.
    Sitting if the hips would be less than 0.7 m above the floor."""
    toward = -np.array([chest[0], chest[1], 0.0])
    toward /= np.linalg.norm(toward) + 1e-9                     # horizontal direction to the radar
    side = np.array([toward[1], -toward[0], 0.0])               # person's right-hand side
    up = np.array([0.0, 0.0, 1.0])
    neck = chest + 0.22 * up
    hip = chest - 0.38 * up
    sitting = hip[2] - floor_z < 0.7
    j = {"head": neck + 0.14 * up, "neck": neck, "hip": hip,
         "l_shoulder": neck - 0.03 * up - 0.19 * side, "r_shoulder": neck - 0.03 * up + 0.19 * side,
         "l_hip": hip - 0.10 * side, "r_hip": hip + 0.10 * side}
    for s, sign in (("l", -1), ("r", 1)):
        j[f"{s}_elbow"] = j[f"{s}_shoulder"] - 0.28 * up + 0.04 * sign * side
        j[f"{s}_hand"] = j[f"{s}_elbow"] + (0.22 * toward - 0.05 * up if sitting else -0.26 * up)
        if sitting:
            j[f"{s}_knee"] = j[f"{s}_hip"] + 0.42 * toward
            j[f"{s}_foot"] = np.array([*j[f"{s}_knee"][:2], floor_z]) + 0.05 * toward
        else:
            j[f"{s}_foot"] = np.array([*j[f"{s}_hip"][:2], floor_z])
            j[f"{s}_knee"] = (j[f"{s}_hip"] + j[f"{s}_foot"]) / 2 + 0.03 * toward
    return j, bool(sitting)


class LiveWindow(QtWidgets.QMainWindow):
    def __init__(self, engine: LiveEngine, source_label: str,
                 room: tuple[float, float, float, float, float, float] = (-2.0, 2.0, 0.0, 4.0, -1.0, 1.5)):
        super().__init__()
        self.engine, self.room, self.source_label = engine, room, source_label
        self.setWindowTitle(f"radarpipe live 3D — {source_label}")
        self.resize(1500, 850)
        pg.setConfigOptions(antialias=True, background=SURFACE, foreground=INK_2)

        self.view = gl.GLViewWidget()
        self.view.setBackgroundColor(SURFACE)
        self.view.setCameraPosition(pos=QtGui.QVector3D(0, (room[2] + room[3]) / 2, (room[4] + room[5]) / 4),
                                    distance=1.6 * (room[3] - room[2]) + 1.0, elevation=25, azimuth=-90)
        self._build_scene()

        side = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(side)
        self.info = QtWidgets.QLabel()
        self.info.setTextFormat(QtCore.Qt.RichText)
        self.info.setAlignment(QtCore.Qt.AlignTop | QtCore.Qt.AlignLeft)
        self.info.setStyleSheet(f"background:{SURFACE}; color:{INK}; font-size:14px; padding:8px;")
        self.info.setMinimumWidth(420)
        self.info.setWordWrap(True)
        layout.addWidget(self.info)
        self.motion_plot = pg.PlotWidget(title="Movement of the person, last minute (body-surface speed)")
        self.motion_plot.setLabel("bottom", "time (s)")
        self.motion_plot.setLabel("left", "mm/s")
        self.motion_plot.setLogMode(y=True)
        self.motion_plot.setYRange(0, 3)                               # 1 ... 1000 mm/s
        self.motion_plot.showGrid(x=True, y=True, alpha=0.3)
        for k, (name, limit) in enumerate(MOTION_LEVELS[:-1]):         # level boundaries, labels staggered
            line = pg.InfiniteLine(pos=np.log10(limit), angle=0, pen=pg.mkPen(MUTED, style=QtCore.Qt.DashLine),
                                   label=f"{name} below {limit:g}",
                                   labelOpts={"position": 0.92 - 0.22 * k, "color": INK_2, "anchors": [(0.5, 1), (0.5, 1)]})
            self.motion_plot.addItem(line)
        self.motion_curve = self.motion_plot.plot(pen=pg.mkPen(SERIES[0], width=2), connect="finite")

        left = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        left.addWidget(self.view)
        left.addWidget(self.motion_plot)
        left.setSizes([640, 210])
        splitter = QtWidgets.QSplitter()
        splitter.addWidget(left)
        splitter.addWidget(side)
        splitter.setSizes([1000, 500])
        self.setCentralWidget(splitter)
        self.status = self.statusBar()

        self._drawn = None
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(50)

    # ------------------------------------------------------------------ scene
    def _build_scene(self) -> None:
        x0, x1, y0, y1, z0, z1 = self.room
        grid = gl.GLGridItem(color=(90, 90, 85, 120), glOptions="translucent")
        grid.setSize(x1 - x0, y1 - y0)
        grid.setSpacing(0.5, 0.5)
        grid.translate((x0 + x1) / 2, (y0 + y1) / 2, z0)
        self.view.addItem(grid)
        self.view.addItem(gl.GLLinePlotItem(glOptions="translucent", pos=box_lines((x0, y0, z0), (x1, y1, z1)), mode="lines",
                                            color=_rgba(MUTED, 0.8), width=1.5, antialias=True))
        # radar: small board, boresight, +-60 deg field of view on the horizontal plane
        self.view.addItem(gl.GLLinePlotItem(glOptions="translucent", pos=box_lines((-0.06, -0.01, -0.06), (0.06, 0.01, 0.06)), mode="lines",
                                            color=_rgba(INK), width=3))
        reach = y1 - y0
        fov = np.array([[0, 0, 0], [reach * np.sin(np.radians(-60)), reach * np.cos(np.radians(60)), 0],
                        [0, 0, 0], [reach * np.sin(np.radians(60)), reach * np.cos(np.radians(60)), 0],
                        [0, 0, 0], [0, reach, 0]])
        self.view.addItem(gl.GLLinePlotItem(glOptions="translucent", pos=fov, mode="lines", color=_rgba(INK_2, 0.5), width=1))
        for text, pos in (("radar", (0.0, -0.15, 0.1)), ("x right", (x1, y0, z0)), ("beam (y)", (0, y1, z0))):
            self.view.addItem(gl.GLTextItem(pos=pos, text=text, color=QtGui.QColor(INK_2), font=QtGui.QFont("Segoe UI", 10)))
        self.points = gl.GLScatterPlotItem(glOptions="translucent", pos=np.zeros((1, 3)), size=10, color=_rgba(SERIES[0], 0.0), pxMode=True)
        self.view.addItem(self.points)
        self.person_box = gl.GLLinePlotItem(glOptions="translucent", pos=np.zeros((2, 3)), mode="lines", color=_rgba(SERIES[1]), width=3,
                                            antialias=True)
        self.view.addItem(self.person_box)
        self.person_ray = gl.GLLinePlotItem(glOptions="translucent", pos=np.zeros((2, 3)), mode="lines", color=_rgba(SERIES[1], 0.6), width=1)
        self.view.addItem(self.person_ray)
        self.skeleton = gl.GLLinePlotItem(glOptions="translucent", pos=np.zeros((2, 3)), mode="lines",
                                          color=_rgba(INK_2, 0.9), width=4, antialias=True)
        self.view.addItem(self.skeleton)
        head = gl.MeshData.sphere(rows=10, cols=16, radius=0.11)
        self.head = gl.GLMeshItem(meshdata=head, smooth=True, color=_rgba(INK_2, 0.9), shader="shaded",
                                  glOptions="opaque")
        self.head.setVisible(False)
        self.view.addItem(self.head)
        self.person_text = gl.GLTextItem(pos=(0, 0, 0), text="", color=QtGui.QColor(INK),
                                         font=QtGui.QFont("Segoe UI", 11, QtGui.QFont.Bold))
        self.view.addItem(self.person_text)
        # other people (the primary one carries the figure, vitals and BP)
        self.others = []
        for _ in range(MAX_OTHERS):
            box = gl.GLLinePlotItem(glOptions="translucent", pos=np.zeros((2, 3)), mode="lines",
                                    color=_rgba(SERIES[0]), width=2, antialias=True)
            text = gl.GLTextItem(pos=(0, 0, 0), text="", color=QtGui.QColor(INK_2), font=QtGui.QFont("Segoe UI", 10))
            self.view.addItem(box)
            self.view.addItem(text)
            self.others.append((box, text))

    # ------------------------------------------------------------------ refresh
    def refresh(self) -> None:
        s: Snapshot = self.engine.snapshot()
        if s is self._drawn:                 # the engine publishes ~10 snapshots a second: draw each once
            return
        self._drawn = s
        if len(s.points):
            strength = np.clip((s.point_power_db - s.threshold_db) / 20, 0.0, 1.0)
            self.points.setData(pos=s.points.astype(np.float32), color=_rgba(SERIES[0], 0.9),
                                size=(8 + 12 * strength).astype(np.float32))
        else:
            self.points.setData(pos=np.zeros((1, 3), np.float32), color=(0, 0, 0, 0), size=1)
        person = s.person
        if person is not None:
            lo, hi = person.centre - person.size / 2, person.centre + person.size / 2
            self.person_box.setData(pos=box_lines(lo, hi))
            self.person_ray.setData(pos=np.array([[0, 0, 0], person.centre]))
            joints, sitting = avatar(person.centre, self.room[4])
            self.skeleton.setData(pos=np.array([joints[k] for bone in BONES for k in bone]))
            self.head.resetTransform()
            self.head.translate(*joints["head"])
            self.head.setVisible(True)
            bp = f"  BP* {s.bp['sbp']:.0f}/{s.bp['dbp']:.0f}" if s.bp else ""
            self.person_text.setData(pos=tuple(joints["head"] + np.array([0, 0, 0.2])),
                                     text=f"#{person.id} {person.state}  {person.range_m:.2f} m {person.side}{bp}")
        else:
            self.person_box.setData(pos=np.zeros((2, 3)))
            self.person_ray.setData(pos=np.zeros((2, 3)))
            self.skeleton.setData(pos=np.zeros((2, 3)))
            self.head.setVisible(False)
            self.person_text.setData(text="")
        others = s.people[1:1 + MAX_OTHERS]
        for i, (box, text) in enumerate(self.others):
            if i < len(others):
                o = others[i]
                box.setData(pos=box_lines(o.centre - o.size / 2, o.centre + o.size / 2))
                text.setData(pos=tuple(o.centre + np.array([0, 0, o.size[2] / 2 + 0.08])),
                             text=f"#{o.id} {o.state} {o.range_m:.2f} m")
            else:
                box.setData(pos=np.zeros((2, 3)))
                text.setData(text="")
        if s.motion_history:
            h = np.array(s.motion_history)
            self.motion_curve.setData(h[:, 0], np.clip(h[:, 1], 1.0, 1000.0))     # NaN (nobody) = gap
        self.info.setText(self._source_html() + self._info_html(s))
        self.status.showMessage(f"{s.frames} frames, {s.fps:.0f} fps, data loss {s.data_loss:.0%}, "
                                f"{len(s.points)} moving points, t = {s.time_s:.1f} s")

    def _source_html(self) -> str:
        notice = (f"<p style='color:{INK_2}; font-size:12px; margin:0'>{labeling.identification()} &middot; "
                  f"<b>{labeling.SHORT_NOTICE}</b></p>")
        if self.source_label.startswith("replay"):
            return notice + (f"<p style='background:{SERIES[1]}; color:white; font-size:15px; padding:4px'>"
                             f"<b>REPLAY</b> of a saved recording ({self.source_label[7:]}), not the live radar</p>")
        return notice + f"<p style='color:{INK_2}; font-size:13px'>Source: <b>live radar</b></p>"

    @staticmethod
    def _info_html(s: Snapshot) -> str:
        def row(k, v):
            return f"<tr><td style='color:{INK_2}; padding-right:14px'>{k}</td><td><b>{v}</b></td></tr>"
        p = s.person
        rows = []
        banner = ""
        if s.no_data_s is not None:
            banner += (f"<p style='background:{SERIES[1]}; color:white; padding:4px; font-size:16px'>NO DATA "
                       f"for {s.no_data_s:.0f} s: radar / DCA1000 unplugged, powered off or stopped. Nothing "
                       "below is live. Check with: python -m radarpipe check</p>")
        if s.near_radar:
            banner += (f"<p style='background:{SERIES[1]}; color:white; padding:3px'>Something is touching or "
                       f"covering the radar (+{s.near_db:.0f} dB in the first 10 cm)</p>")
        if s.scene_reset_s is not None and s.time_s - s.scene_reset_s < 3:
            banner += (f"<p style='color:{SERIES[1]}'>The radar moved: whole scene changed, background "
                       "re-learnt, tracks restarted</p>")
        # presence = is somebody there and do they travel; how much they move is the Movement row
        presence = {"empty": "EMPTY", "moving": "PRESENT, walking", "static": "PRESENT, in place"}.get(
            s.presence, s.presence.upper())
        rows.append(row("Presence", f"<span style='font-size:18px'>{presence}</span>"
                        + (f" &nbsp;{len(s.people)} people" if len(s.people) > 1 else "")))
        if p is None:
            rows.append(row("Person", "nobody moving or breathing in range"))
        else:
            if s.site is not None:
                label = {"chest": "CHEST", "wrist": "WRIST", "unknown": "unclear"}[s.site.kind]
                rows.append(row("Radar is looking at", f"<span style='font-size:18px'>{label}</span> "
                                f"({s.site.confidence:.0%})"))
            speed = float(np.hypot(*p.velocity))
            chip = f"<span style='color:{MOTION_SHADES[p.motion_level]}'>&#9632;</span>"
            hint = " &nbsp;<span style='font-weight:normal'>(vital signs and BP need a still body)</span>" \
                if p.motion_level in (MODERATE, STRONG) else ""
            rows += [row("Movement", f"{chip} <span style='font-size:18px'>{p.motion_level.upper()}</span> "
                                     f"{p.motion_mm_s:.0f} mm/s{hint}"),
                     row("Person", f"#{p.id}, {p.side} of the radar, {speed:.1f} m/s"),
                     row("Distance", f"{p.nearest_m:.2f} m nearest surface, {p.range_m:.2f} m body centre"),
                     row("Azimuth / elevation", f"{p.azimuth_deg:+.0f}° / {p.elevation_deg:+.0f}°"),
                     row("Box (w × d × h)", " × ".join(f"{v:.2f}" for v in p.size) + " m")]
            if s.breath_bpm is None:
                rows.append(row("Vital signs", "collecting (needs ≥ 8 s, sit still)"))
            else:
                rows += [row("Breathing", f"{s.breath_bpm:.0f} /min (conf. {s.breath_conf:.1f})"),
                         row("Heart rate", f"{s.heart_bpm:.0f} /min (conf. {s.heart_conf:.1f})")]
            # reported like an upper-arm monitor: one reading per READING_S of sitting still, and the
            # average of the last readings within 10 minutes (radarpipe.bp.readings)
            measuring = (f"measuring {s.bp_progress_s:.0f} / {READING_S:.0f} s, sit still" if s.bp
                         else "waiting for a still body")
            if s.bp_reading:
                rows.append(row("Blood pressure<br>(EXPERIMENTAL)", f"<span style='font-size:22px; color:{SERIES[1]}'>"
                                f"{s.bp_reading.sbp:.0f} / {s.bp_reading.dbp:.0f}</span> mmHg"
                                f"<br><span style='font-weight:normal'>last reading; next: {measuring}</span>"))
            else:
                rows.append(row("Blood pressure<br>(EXPERIMENTAL)", f"— ({measuring})"))
            rows.append(row("", f"<span style='font-weight:normal; color:{MUTED}'>{EXPERIMENTAL_NOTE}</span>"))
            if s.bp_average:
                rows.append(row("Average", f"{s.bp_average.sbp:.0f} / {s.bp_average.dbp:.0f} mmHg "
                                f"<span style='font-weight:normal'>({s.bp_average.estimates} reading"
                                f"{'s' if s.bp_average.estimates > 1 else ''} within 10 min)</span>"))
            rows.append(row("", f"<span style='font-weight:normal; color:{MUTED}'>{s.bp_status}</span>"))
        note = (f"<p style='color:{MUTED}; font-size:12px'>The figure is an illustration placed at the measured "
                "chest position (the radar does not measure pose). Left/right and elevation are not yet calibrated; "
                "front and back of the board look the same to the radar.</p>")
        return f"{banner}<table style='font-size:15px'>{''.join(rows)}</table>{note}"


def run(engine: LiveEngine, source, snapshot_path=None, duration_s: float | None = None,
        room=(-2.0, 2.0, 0.0, 4.0, -1.0, 1.5)) -> int:
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = LiveWindow(engine, source.label, room)
    window.show()
    if duration_s:
        def finish():
            if snapshot_path:
                window.refresh()
                image = window.grab().toImage()
                painter = QtGui.QPainter(image)               # the GL view's own framebuffer (incl. labels)
                painter.drawImage(window.view.mapTo(window, QtCore.QPoint(0, 0)), window.view.readQImage())
                painter.end()
                image.save(str(snapshot_path))
            window.close()
        QtCore.QTimer.singleShot(int(duration_s * 1000), finish)
    return app.exec_()
