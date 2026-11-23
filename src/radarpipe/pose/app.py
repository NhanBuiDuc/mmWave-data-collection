"""Radar Pose window: what the IWR6843AOP radar sees, in which direction, and where it points.

* 3-D view (room axes = the radar's axes at 'Set reference'): the board drawn BOARD_SCALE times its size with its
  3 TX (red) and 4 RX (blue) antennas, the light-blue fans where it sends (+-FOV_DEG around its front), the wave
  from the TX sending now to what it sees and back to every RX, people (green), objects (amber), and the board at
  'Set reference' (grey frame).
* Two 2-D views drawn from the radar, whatever its pose: from above (its front up) and from the side (its front to
  the right), with the same fan, range rings, people and objects with their distance and direction, and the wave
  going out and the echoes coming back.
* In words: each person and object with distance and how far left / right / up / down; the pose (pose/estimate.py).

    radarpipe pose                       the radar (default cfg: v2, as the recorders); press 'Start radar'
    radarpipe pose --replay <folder>     a recording of the Data Recorder or the Recorder, in a loop

Nothing is recorded. Frames come from the radar or from a file the radar wrote (no artificial signal). Inside the TX
and the RX group the antennas sit on the lambda/2 grid of dsp/angle.py, turned the way the angle convention in use
implies (`antenna_layout`); the gap between the two groups is only drawn. The waves in the pictures are slowed down:
a real one crosses 1 m in 3.3 ns, and the TX take turns, one chirp of some tens of microseconds each.
"""
from __future__ import annotations

from pathlib import Path
import queue
import threading
import time

import numpy as np
import pyqtgraph as pg
import pyqtgraph.opengl as gl
from PyQt5 import QtCore, QtGui, QtWidgets

from radarpipe import calibration
from radarpipe.config import RadarConfig
from radarpipe.dsp import angle
from radarpipe.io.recording import Recording
from radarpipe.live.stream import LiveOptions, RadarSource, ReplaySource
from radarpipe.pose import chest as chests, estimate
from radarpipe.pose.estimate import RANGE_M, Tracker, beside, find_people, find_reflectors, responses
from radarpipe.recorder.engine import quiet_radar
from radarpipe.viz.style import INK, INK_2, MUTED, SURFACE

TX_COLOR, RX_COLOR, HEART_COLOR = "#d62728", "#1f5fd6", "#c2185b"
PERSON_COLOR, OBJECT_COLOR, OBJECT_TEXT = "#1baf7a", "#eda100", "#9a6a00"
MAP_COLOR, MAP_IDLE_COLOR, SEEN_COLOR, FAN_COLOR, WARN = "#eda100", "#c9c5ba", "#2b2b2b", "#5aa9e6", "#c98a00"
STATE_COLOR = {"tracking": "#1baf7a", "weak": "#c98a00", "lost": "#d62728", "no reference": INK_2}
BOARD_SCALE = 20.0           # the board is drawn this many times its size
WAVE_S = 1.6                 # one round TX -> what it sees -> RX in the pictures (slowed down)
MAX_RAYS, MAX_LABELS = 6, 6  # targets that get rays / echoes, objects that get a label in the 2-D views
BEAM_M, FOV_DEG, FAN_M = 1.0, 60.0, 2.0
RINGS_M = (0.5, 1.0, 2.0, 3.0)
PHASE_SIGN = -1.0            # an antenna nearer the reflector sees a smaller phase: up-chirp, beat frequencies positive
#                              after decoding (io/recording), so the carrier phase is +2 pi f tau
DRAW_AT = {"TX": (-4.0, 0.0), "RX": (0.0, 0.0)}    # where the two groups are drawn (lambda/2 columns, rows): only drawn


def antenna_layout(config: RadarConfig, mirror=(False, False)) -> dict[str, np.ndarray]:
    """Positions in the radar's axes (m, true size, centre 0) of 'TX<n>' and 'RX<n>' that fit the angle convention in
    use: dsp/angle has a phase step of pi sin(az) cos(el) per column and pi sin(el) per row and to_xyz turns (az, el)
    into x and z, so the columns run towards x * PHASE_SIGN * lateral and the rows towards z * -PHASE_SIGN
    (to_xyz: z = -r sin el). `mirror` turns either over, as it does to the angles."""
    half = config.wavelength_m / 2
    lateral = -1.0 if angle.AZIMUTH_POSITIVE_IS_LEFT else 1.0
    sx = PHASE_SIGN * lateral * (-1.0 if mirror[0] else 1.0)
    sz = -PHASE_SIGN * (-1.0 if mirror[1] else 1.0)
    cells = {f"TX{t}": np.add(angle.TX_POS[t], DRAW_AT["TX"]) for t in config.tx_order}
    cells.update({f"RX{r}": np.add(angle.RX_POS[r], DRAW_AT["RX"]) for r in config.rx_channels})
    centre = np.mean(list(cells.values()), axis=0)
    return {k: np.array([sx * (c - centre[0]) * half, 0.0, sz * (r - centre[1]) * half]) for k, (c, r) in cells.items()}


def bearing(xyz) -> tuple[float, float]:
    """(degrees to the right of the radar's front, degrees up) of a point in the radar's axes."""
    x, y, z = (float(v) for v in xyz)
    return float(np.degrees(np.arctan2(x, y))), float(np.degrees(np.arctan2(z, np.hypot(x, y))))


def direction_words(xyz) -> str:
    h, v = bearing(xyz)
    return f"{abs(h):.0f}° {'right' if h >= 0 else 'left'}, {abs(v):.0f}° {'up' if v >= 0 else 'down'}"


def _rgba(hex_color: str, alpha: float = 1.0) -> tuple[float, float, float, float]:
    c = QtGui.QColor(hex_color)
    return (c.redF(), c.greenF(), c.blueF(), alpha)


def _qcolor(hex_color: str, alpha: int = 255) -> QtGui.QColor:
    c = QtGui.QColor(hex_color)
    c.setAlpha(alpha)
    return c


# ------------------------------------------------------------------ frames -> what is seen, pose
class PoseEngine:
    """source -> antenna responses of the bins in `range_m` (every frame, one thread) -> every UPDATE_S the objects
    of the newest WINDOW_S, the people of the newest MOTION_S and the pose (estimate.Tracker, objects only); once a
    chest is locked, every HEART_EVERY_S the centre of its heartbeat (pose/chest.py) -> `snapshot` for the window."""

    def __init__(self, source, config: RadarConfig, range_m=RANGE_M):
        self.source, self.cfg = source, config
        lo, hi = config.bin_gate(*range_m)
        self.bins = slice(max(lo - 1, 0), min(hi + 2, config.num_range_bins))     # one more each side: a peak needs neighbours
        self.window = max(8, int(round(estimate.WINDOW_S * config.frame_rate_hz)))
        self.motion = max(self.window, int(round(estimate.MOTION_S * config.frame_rate_hz)))
        self.heart_frames = int(round(chests.HEART_S * config.frame_rate_hz))
        self.ring = np.zeros((max(self.motion + self.window, self.heart_frames), config.chirps_per_loop * config.num_rx,
                              self.bins.stop - self.bins.start), np.complex64)
        self.count = self.incomplete = self.skipped = 0
        self.tracker = Tracker()
        self.mirror = (False, False)
        self.chest: chests.Chest | None = None
        self.heart: chests.Heart | None = None
        self.heart_due, self.lock_note = 0.0, ""
        self.snapshot: dict | None = None
        self.problem: str | None = None
        self.requests: queue.Queue = queue.Queue()            # "reference", "lock", "release" or ("mirror", left_right, up_down)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        """Blocks while the radar boots (a few seconds); raises what the source raises."""
        self.source.start()
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        try:
            self.source.stop()
        finally:
            if self._thread.is_alive():
                self._thread.join(timeout=2)

    def _run(self) -> None:
        due = 0.0
        while not self._stop.is_set():
            frames = []
            while self.source.queue.qsize() > 4 * self.window:          # behind: only the newest frames matter here
                try:
                    self.source.queue.get_nowait()
                    self.skipped += 1
                except queue.Empty:
                    break
            try:
                frames.append(self.source.queue.get(timeout=0.05))
                while len(frames) < self.window:
                    frames.append(self.source.queue.get_nowait())
            except queue.Empty:
                pass
            try:
                if frames:
                    self._push(frames)
                now = time.perf_counter()
                if now >= due and self.count >= self.window:
                    due = now + estimate.UPDATE_S
                    self._update(now)
                self.problem = None
            except Exception as exc:                                    # one bad batch must not end the picture
                self.problem = f"{type(exc).__name__}: {exc}"

    def _push(self, frames: list) -> None:
        index = np.arange(self.count, self.count + len(frames)) % len(self.ring)
        self.ring[index] = responses(frames, self.cfg)[:, :, self.bins]
        self.count += len(frames)
        self.incomplete += sum(1 for f in frames if f.missing)

    def _update(self, now: float) -> None:
        reference = lock = False
        while not self.requests.empty():
            what = self.requests.get_nowait()
            if what == "reference":
                reference = True
            elif what == "lock":
                lock = True
            elif what == "release":
                self.chest = self.heart = None
                self.lock_note = "chest released"
            else:
                self.mirror = tuple(what[1:])
                self.tracker.clear()
                self.tracker.why = "left / right or up / down was turned over: press 'Set reference' again"
                if self.chest is not None:
                    self.chest = self.heart = None
                    self.lock_note = "chest released: left / right or up / down was turned over"
        n = len(self.ring)
        found = find_reflectors(self.ring[np.arange(self.count - self.window, self.count) % n], self.cfg, self.bins.start,
                                self.mirror)
        span = min(self.count, self.motion)
        people, radar_moving = ([], False) if span < self.motion // 2 else find_people(
            self.ring[np.arange(self.count - span, self.count) % n], self.cfg, self.bins.start, self.mirror, found)
        objects = [f for f in found if not any(beside(p, f) for p in people)]
        if reference:
            self.tracker.reset(objects, now)
        else:
            self.tracker.update(objects, now)
        self._chest(people, lock, now)
        t = self.tracker
        self.snapshot = {"time": now, "objects": objects, "people": people, "radar_moving": radar_moving,
                         "chest": None if self.chest is None else {"xyz": self.chest.xyz.copy(), "locked_s": self.chest.locked_s,
                                                                   "seen_s": self.chest.seen_s},
                         "heart": self.heart, "lock_note": self.lock_note,
                         "mirror": self.mirror, "frames": self.count, "incomplete": self.incomplete, "skipped": self.skipped,
                         "landmarks": [(lm.xyz.copy(), lm.reference) for lm in t.landmarks], "matched": list(t.matched),
                         "rotation": t.rotation.copy(), "position": t.position.copy(), "state": t.state, "why": t.why,
                         "rms_deg": t.rms(), "roll_known": t.roll_known, "position_known": t.position_known,
                         "reference_s": t.reference_s}

    def _chest(self, people: list, lock: bool, now: float) -> None:
        """'Lock chest': the strongest person's chest is locked; afterwards it is followed and every HEART_EVERY_S the
        centre of its heartbeat is looked for in the newest HEART_S."""
        if lock:
            if people:
                self.chest = chests.Chest(people[0].xyz.copy(), now, now)
                self.heart, self.heart_due = None, now
                self.lock_note = f"chest locked at {np.linalg.norm(self.chest.xyz):.2f} m"
            else:
                self.lock_note = "nobody to lock: no person (green) is seen yet"
        if self.chest is None:
            return
        chests.follow(self.chest, people, now)
        if now >= self.heart_due:
            self.heart_due = now + chests.HEART_EVERY_S
            span = min(self.count, self.heart_frames)
            heart = chests.heart_map(self.ring[np.arange(self.count - span, self.count) % len(self.ring)], self.cfg,
                                     self.bins.start, self.cfg.frame_rate_hz, self.chest, self.mirror)
            self.heart = heart or self.heart


# ------------------------------------------------------------------ 2-D views drawn from the radar
class Plane:
    """A 2-D view in the radar's axes: 'top' (from above: across = right, the front up) or 'side' (from the side: the
    front to the right, up = up). The radar's field of view, range rings, people, objects, the wave and the echoes."""

    def __init__(self, kind: str, far_m: float):
        self.kind, self.far = kind, far_m
        top = kind == "top"
        self.widget = w = pg.PlotWidget()
        w.setBackground(SURFACE)
        w.setAspectLocked(True)
        w.hideButtons()
        w.setMenuEnabled(False)
        w.setTitle("From above (the radar's front is up)" if top else "From the side (the radar's front is to the right)",
                   size="10pt", color=INK)
        w.setLabel("bottom", "left  -  right (m)" if top else "in front of the radar (m)")
        w.setLabel("left", "in front of the radar (m)" if top else "down  -  up (m)")
        fan = self.points(np.radians(np.linspace(-FOV_DEG, FOV_DEG, 49)), far_m)
        area = QtWidgets.QGraphicsPolygonItem(QtGui.QPolygonF([QtCore.QPointF(0, 0)] + [QtCore.QPointF(*p) for p in fan]))
        area.setBrush(QtGui.QBrush(_qcolor(FAN_COLOR, 45)))
        area.setPen(pg.mkPen(_qcolor(FAN_COLOR, 160), width=1))
        w.addItem(area)
        for r in RINGS_M:
            if r > far_m + 1e-6:
                continue
            arc = self.points(np.radians(np.linspace(-90, 90, 73)), r)
            w.addItem(pg.PlotCurveItem(arc[:, 0], arc[:, 1], pen=pg.mkPen(MUTED, width=1, style=QtCore.Qt.DotLine)))
            w.addItem(self._text(f"{r:g} m", MUTED, self.at(0.0, r), (0, 1)))
        front = self.points(np.array([0.0]), far_m + 0.25)[0]
        w.addItem(pg.PlotCurveItem([0, front[0]], [0, front[1]], pen=pg.mkPen(INK_2, width=1.5, style=QtCore.Qt.DashLine)))
        w.addItem(self._text("FRONT", INK, front, (0.5, 1) if top else (0, 0.5), bold=True))
        for name, sign in zip(("LEFT", "RIGHT") if top else ("DOWN", "UP"), (-1, 1)):
            w.addItem(self._text(name, INK, self.points(np.radians([sign * 80.0]), 0.75 * far_m)[0], (0.5, 0.5), bold=True))
        w.addItem(self._text(f"±{FOV_DEG:g}°: where it sends", FAN_COLOR, self.points(np.radians([FOV_DEG]), 0.55 * far_m)[0],
                             (0, 1) if top else (0, 0)))
        board = QtWidgets.QGraphicsRectItem(*((-0.07, -0.02, 0.14, 0.04) if top else (-0.02, -0.07, 0.04, 0.14)))
        board.setBrush(QtGui.QBrush(QtGui.QColor(INK)))
        board.setPen(pg.mkPen(None))
        w.addItem(board)
        self.wave = pg.PlotCurveItem(pen=pg.mkPen(TX_COLOR, width=2.5))
        self.echo = pg.PlotCurveItem(pen=pg.mkPen(RX_COLOR, width=2), connect="finite")
        self.objects = pg.ScatterPlotItem(symbol="s", size=11, brush=pg.mkBrush(OBJECT_COLOR), pen=pg.mkPen(None))
        self.people = pg.ScatterPlotItem(symbol="o", size=24, brush=pg.mkBrush(PERSON_COLOR), pen=pg.mkPen("w", width=1.5))
        self.chest = pg.ScatterPlotItem(symbol="o", size=46, brush=pg.mkBrush(None), pen=pg.mkPen(PERSON_COLOR, width=2.5))
        for item in (self.wave, self.echo, self.objects, self.people, self.chest):
            w.addItem(item)
        self.person_text = [self._text("", PERSON_COLOR, (0, 0), (0.5, 1.25), bold=True) for _ in range(estimate.MAX_PEOPLE)]
        self.object_text = [self._text("", OBJECT_TEXT, (0, 0), (-0.1, 0.5)) for _ in range(MAX_LABELS)]
        self.heart = self._text("", HEART_COLOR, (0, 0), (0.5, 0.5))
        self.heart_text = self._text("", HEART_COLOR, (0, 0), (0.5, -0.5))
        for item in (*self.person_text, *self.object_text, self.heart, self.heart_text):
            w.addItem(item)
        w.setRange(xRange=(-far_m, far_m) if top else (-0.3, far_m + 0.4),
                   yRange=(-0.3, far_m + 0.4) if top else (-0.85 * far_m, 0.85 * far_m), padding=0.02)

    @staticmethod
    def _text(text, color, at, anchor, bold=False) -> pg.TextItem:
        item = pg.TextItem("", color=color, anchor=anchor)
        item.setHtml(f"<span style='color:{color}; font-size:9pt'>{'<b>' + text + '</b>' if bold else text}</span>")
        item.setPos(float(at[0]), float(at[1]))
        return item

    def points(self, angles: np.ndarray, r: float) -> np.ndarray:
        """Screen points at distance r and these angles from the front (towards the right, or up)."""
        forward, across = r * np.cos(angles), r * np.sin(angles)
        return np.column_stack([across, forward]) if self.kind == "top" else np.column_stack([forward, across])

    def at(self, across: float, forward: float) -> tuple[float, float]:
        return (across, forward) if self.kind == "top" else (forward, across)

    def screen(self, xyz) -> np.ndarray:
        x, y, z = (float(v) for v in xyz)
        return np.array([x, y] if self.kind == "top" else [y, z])

    def show(self, people: list, objects: list, chest=None, heart=None) -> None:
        def label(item, html, at):
            item.setHtml(html)
            item.setPos(float(at[0]), float(at[1]))

        c = self.screen(chest) if chest is not None else None
        self.chest.setData(x=[] if c is None else [c[0]], y=[] if c is None else [c[1]])
        if heart is not None:
            at = self.screen(heart.xyz)
            label(self.heart, f"<span style='color:{HEART_COLOR}; font-size:18pt'>&#9829;</span>", at)
            label(self.heart_text, f"<span style='color:{HEART_COLOR}; font-size:9pt'><b>heartbeat centre</b><br>"
                                   f"{np.linalg.norm(heart.xyz):.2f} m, {direction_words(heart.xyz)}</span>", at)
        else:
            self.heart.setHtml("")
            self.heart_text.setHtml("")
        p = np.array([self.screen(q.xyz) for q in people]).reshape(-1, 2)
        o = np.array([self.screen(q.xyz) for q in objects]).reshape(-1, 2)
        self.people.setData(x=p[:, 0], y=p[:, 1])
        self.objects.setData(x=o[:, 0], y=o[:, 1])
        for k, item in enumerate(self.person_text):
            if k < len(people):
                label(item, f"<span style='color:{PERSON_COLOR}; font-size:10pt'><b>person {people[k].range_m:.2f} m</b><br>"
                            f"{direction_words(people[k].xyz)}</span>", p[k])
            else:
                item.setHtml("")
        for k, item in enumerate(self.object_text):
            if k < len(objects):
                label(item, f"<span style='color:{OBJECT_TEXT}; font-size:8pt'>{objects[k].range_m:.2f} m, "
                            f"{direction_words(objects[k].xyz)}</span>", o[k])
            else:
                item.setHtml("")

    def animate(self, phase: float | None, targets: list) -> None:
        """First half of a round: the wave goes out over the whole fan (red); second half: an echo comes back from
        each target towards the radar (blue). phase None: nothing."""
        if phase is None:
            self.wave.setData([], [])
            self.echo.setData([], [])
            return
        if phase < 0.5:
            arc = self.points(np.radians(np.linspace(-FOV_DEG, FOV_DEG, 49)), max(phase / 0.5, 0.02) * self.far)
            self.wave.setData(arc[:, 0], arc[:, 1])
            self.echo.setData([], [])
            return
        self.wave.setData([], [])
        xs, ys = [], []
        for xyz in targets:
            p = self.screen(xyz)
            d = float(np.hypot(*p))
            if d < 0.05:
                continue
            back = np.arctan2(-p[1], -p[0]) + np.radians(np.linspace(-25, 25, 15))       # towards the radar
            r = max((phase - 0.5) / 0.5, 0.02) * d
            xs += list(p[0] + r * np.cos(back)) + [np.nan]
            ys += list(p[1] + r * np.sin(back)) + [np.nan]
        self.echo.setData(np.array(xs), np.array(ys))


# ------------------------------------------------------------------ window
class Bridge(QtCore.QObject):
    log = QtCore.pyqtSignal(str)
    started = QtCore.pyqtSignal(object, str)          # engine or None, error
    stopped = QtCore.pyqtSignal()


class PoseWindow(QtWidgets.QMainWindow):
    def __init__(self, args, config: RadarConfig, replay: Path | None, zero_text: str):
        super().__init__()
        self.args, self.config, self.replay = args, config, replay
        self.engine: PoseEngine | None = None
        self.busy, self._drawn, self._mirror_drawn = False, None, None
        self.targets = np.zeros((0, 3))                # room axes, for the 3-D rays
        self.targets_radar: list = []                  # radar axes, for the 2-D echoes
        self.board: dict[str, np.ndarray] = {}
        self.t0 = time.perf_counter()
        self.bridge = Bridge()
        self.bridge.log.connect(self.log)
        self.bridge.started.connect(self.on_started)
        self.bridge.stopped.connect(self.on_stopped)
        self.setWindowTitle(f"Radar Pose - {replay.name if replay else 'radar (live)'}")
        self.resize(1680, 980)
        pg.setConfigOptions(antialias=True)

        self.view = gl.GLViewWidget()
        self.view.setBackgroundColor(SURFACE)
        self.view.setCameraPosition(pos=QtGui.QVector3D(0, 0.8, 0), distance=3.2, elevation=22, azimuth=-90)   # from behind
        self._build_scene()
        far = float(args.range_m[1])
        self.planes = [Plane("top", far), Plane("side", far)]
        below = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(below)
        row.setContentsMargins(0, 0, 0, 0)
        for plane in self.planes:
            row.addWidget(plane.widget)
        left = QtWidgets.QSplitter(QtCore.Qt.Vertical)
        left.addWidget(self.view)
        left.addWidget(below)
        left.setSizes([520, 430])

        side = QtWidgets.QWidget()
        side.setMinimumWidth(480)
        layout = QtWidgets.QVBoxLayout(side)
        buttons = QtWidgets.QHBoxLayout()
        self.start_button = QtWidgets.QPushButton("Start radar")
        self.start_button.clicked.connect(self.toggle)
        self.reference_button = QtWidgets.QPushButton("Set reference (pose = 0 here)")
        self.reference_button.clicked.connect(self.set_reference)
        self.reference_button.setEnabled(False)
        self.lock_button = QtWidgets.QPushButton("Lock chest (confirm)")
        self.lock_button.setToolTip("Lock onto the chest of the person shown in green; then the centre of the heartbeat on "
                                    "it is looked for every second")
        self.lock_button.clicked.connect(self.toggle_lock)
        self.lock_button.setEnabled(False)
        self.lock_button.setStyleSheet(f"font-weight: bold; color: {HEART_COLOR};")
        self.locked = False
        buttons.addWidget(self.start_button)
        buttons.addWidget(self.reference_button)
        buttons.addWidget(self.lock_button)
        layout.addLayout(buttons)
        mirrors = QtWidgets.QHBoxLayout()
        self.mirror_lr = QtWidgets.QCheckBox("Mirror left / right")
        self.mirror_ud = QtWidgets.QCheckBox("Mirror up / down")
        for box in (self.mirror_lr, self.mirror_ud):
            box.setToolTip("Tick when someone walking to one side of the radar shows on the other side. "
                           "The reference is cleared.")
            box.toggled.connect(self.set_mirror)
            mirrors.addWidget(box)
        layout.addLayout(mirrors)
        self.face = pg.PlotWidget()                                   # the antennas, readable at any zoom of the 3-D view
        self.face.setBackground(SURFACE)
        self.face.setFixedHeight(150)
        self.face.setAspectLocked(True)
        self.face.setMouseEnabled(x=False, y=False)
        self.face.hideButtons()
        for axis in ("left", "bottom"):
            self.face.getPlotItem().hideAxis(axis)
        self.face.setTitle("Antennas seen from behind the board (true size); the waves go into the screen",
                           size="9pt", color=INK_2)
        self.face_dots = pg.ScatterPlotItem(symbol="s", pxMode=True, pen=None)
        self.face.addItem(self.face_dots)
        self.face_names = {k: pg.TextItem(k, color=TX_COLOR if k.startswith("TX") else RX_COLOR, anchor=(0.5, 1.3))
                           for k in antenna_layout(config)}
        for item in self.face_names.values():
            self.face.addItem(item)
        layout.addWidget(self.face)
        self.seen_label = QtWidgets.QLabel("Press 'Start radar'.")
        self.seen_label.setTextFormat(QtCore.Qt.RichText)
        self.seen_label.setWordWrap(True)
        self.seen_label.setStyleSheet("font-size: 13px; padding: 4px;")
        layout.addWidget(self.seen_label)
        self.chest_label = QtWidgets.QLabel("")
        self.chest_label.setTextFormat(QtCore.Qt.RichText)
        self.chest_label.setWordWrap(True)
        self.chest_label.setStyleSheet("font-size: 13px; padding: 4px;")
        layout.addWidget(self.chest_label)
        def heart_view(title: str, left: str, square: bool):
            plot = pg.PlotWidget()
            plot.setBackground(SURFACE)
            plot.setFixedHeight(230)
            plot.setAspectLocked(square)
            plot.hideButtons()
            plot.setMenuEnabled(False)
            plot.setTitle(title, size="9pt", color=INK_2)
            plot.setLabel("bottom", "radar's left - right (deg)")
            plot.setLabel("left", left)
            image = pg.ImageItem()
            image.setLookupTable(pg.colormap.get("viridis").getLookupTable(nPts=256))
            mark = pg.ScatterPlotItem(symbol="+", size=20, pen=pg.mkPen("w", width=2.5), brush=pg.mkBrush(None))
            plot.addItem(image)
            plot.addItem(mark)
            return plot, image, mark

        # where on the locked chest the heartbeat shows: facing the chest (x, z) and from above (x, distance = y)
        self.heart_plot, self.heart_image, self.heart_mark = heart_view(
            "Heartbeat, facing (x, z)", "down - up (deg)", True)
        self.depth_plot, self.depth_image, self.depth_mark = heart_view(
            "Heartbeat, from above (x, y)", "distance y (m)", False)
        self.heart_box = QtWidgets.QWidget()
        pair = QtWidgets.QHBoxLayout(self.heart_box)
        pair.setContentsMargins(0, 0, 0, 0)
        pair.addWidget(self.heart_plot)
        pair.addWidget(self.depth_plot)
        self.heart_box.setToolTip("Colour: heartbeat power in dB under its strongest point (+). Left / right are the "
                                  "radar's, seen from behind it.")
        self.heart_box.setVisible(False)
        layout.addWidget(self.heart_box)
        self.pose_label = QtWidgets.QLabel("")
        self.pose_label.setTextFormat(QtCore.Qt.RichText)
        self.pose_label.setWordWrap(True)
        self.pose_label.setStyleSheet("font-size: 13px; padding: 4px;")
        layout.addWidget(self.pose_label)
        self.state_label = QtWidgets.QLabel("")
        self.state_label.setWordWrap(True)
        layout.addWidget(self.state_label)
        cfg = config
        notes = QtWidgets.QLabel(
            f"<b>Colours</b>: <span style='color:{TX_COLOR}'>red</span> = the TX sending now (they take turns "
            f"{' &rarr; '.join(f'TX{t}' for t in cfg.tx_order)}, one chirp of {cfg.chirp_period_s * 1e6:.0f} us each, "
            f"{cfg.frame_rate_hz:g} frames/s) and its wave; <span style='color:{RX_COLOR}'>blue</span> = the {cfg.num_rx} RX and "
            f"the echoes they hear; <span style='color:{FAN_COLOR}'>light blue fan</span> = where the radar sends, "
            f"±{FOV_DEG:g}° around its front; <span style='color:{PERSON_COLOR}'>green</span> = a person (something that "
            f"moves over {estimate.MOTION_S:g} s, e.g. breathing); <span style='color:{OBJECT_COLOR}'>amber</span> = still "
            f"objects; green ring = the locked chest, <span style='color:{HEART_COLOR}'>&#9829;</span> = the centre of its "
            f"heartbeat (newest {chests.HEART_S:g} s; the 12 antennas blur sources closer than ~29°, so it is the middle of "
            "that blur, not a spot on the skin). Waves slowed down (a real one crosses 1 m in 3.3 ns).<br>"
            "<b>Left / right</b> of the angles is tentative, up / down not calibrated (dsp/angle.py): if a person standing "
            "to the radar's left shows on its right, tick 'Mirror left / right' (likewise up / down). "
            f"{zero_text}<br><b>Pose</b>: no orientation sensor on the board; turning is measured from the still objects, "
            "relative to 'Set reference'. 3-D view: drag to turn, wheel to zoom.")
        notes.setWordWrap(True)
        notes.setTextFormat(QtCore.Qt.RichText)
        notes.setStyleSheet(f"color: {INK_2};")
        layout.addWidget(notes)
        self.messages = QtWidgets.QPlainTextEdit()
        self.messages.setReadOnly(True)
        self.messages.setMaximumBlockCount(400)
        layout.addWidget(self.messages, 1)

        splitter = QtWidgets.QSplitter()
        splitter.addWidget(left)
        splitter.addWidget(side)
        splitter.setSizes([1160, 520])
        self.setCentralWidget(splitter)
        self.status = self.statusBar()
        self.draw_board(np.eye(3), np.zeros(3), (False, False))
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(33)
        self.log(f"{'replay ' + str(replay) if replay else 'cfg ' + str(args.cfg)}: {config.summary()}")
        self.log(zero_text)
        if len(config.tx_order) < 3 or config.num_rx < 4:
            self.log(f"this cfg has TX {config.tx_order} and RX {config.rx_channels}: the direction needs all 3 TX and 4 RX "
                     "(elevation comes from TX3 being one row of the virtual array below TX1)")
        if replay or args.autostart:
            QtCore.QTimer.singleShot(300, self.toggle)

    # -------------------------------------------------------------- 3-D scene
    def _build_scene(self) -> None:
        grid = gl.GLGridItem(color=(90, 90, 85, 90), glOptions="translucent")
        grid.setSize(6, 6)
        grid.setSpacing(0.5, 0.5)
        grid.translate(0, 1.5, -0.6)
        self.view.addItem(grid)

        def lines(color, width, alpha=1.0):
            item = gl.GLLinePlotItem(glOptions="translucent", pos=np.zeros((2, 3)), mode="lines",
                                     color=_rgba(color, alpha), width=width, antialias=True)
            self.view.addItem(item)
            return item

        def dots(size):
            item = gl.GLScatterPlotItem(glOptions="translucent", pos=np.zeros((1, 3)), size=size, color=(0, 0, 0, 0),
                                        pxMode=True)
            self.view.addItem(item)
            return item

        self.ghost = lines(MUTED, 1.5, 0.7)
        self.fan_across = lines(FAN_COLOR, 1.3, 0.8)                   # where it sends: across ...
        self.fan_updown = lines(FAN_COLOR, 1.0, 0.45)                  # ... and up / down
        self.outline = lines(INK, 2.5)
        self.beam = lines(INK_2, 2.0)
        self.tx_rays = lines(TX_COLOR, 2.0, 0.8)
        self.rx_rays = lines(RX_COLOR, 1.2, 0.6)
        self.map_dots = dots(14)
        self.seen_dots = dots(7)
        self.people_dots = dots(30)
        self.heart_dot = dots(20)
        self.antennas = dots(15)
        self.tx_pulses = dots(10)
        self.rx_pulses = dots(8)
        font = QtGui.QFont("Segoe UI", 7)
        self.names = {k: gl.GLTextItem(pos=(0, 0, 0), text=k, font=font,
                                       color=QtGui.QColor(TX_COLOR if k.startswith("TX") else RX_COLOR))
                      for k in antenna_layout(self.config)}
        self.beam_text = gl.GLTextItem(pos=(0, BEAM_M, 0), text="FRONT: the waves go this way",
                                       font=QtGui.QFont("Segoe UI", 9, QtGui.QFont.Bold), color=QtGui.QColor(INK))
        self.people_text = [gl.GLTextItem(pos=(0, 0, 0), text="", font=QtGui.QFont("Segoe UI", 10, QtGui.QFont.Bold),
                                          color=QtGui.QColor(PERSON_COLOR)) for _ in range(estimate.MAX_PEOPLE)]
        self.heart_text = gl.GLTextItem(pos=(0, 0, 0), text="", font=QtGui.QFont("Segoe UI", 10, QtGui.QFont.Bold),
                                        color=QtGui.QColor(HEART_COLOR))
        for item in (*self.names.values(), self.beam_text, *self.people_text, self.heart_text):
            self.view.addItem(item)
        for item in (self.tx_rays, self.rx_rays, self.tx_pulses, self.rx_pulses, self.map_dots, self.seen_dots,
                     self.people_dots, self.heart_dot, self.ghost):
            item.setVisible(False)

    def _board_lines(self, rotation, position) -> tuple[np.ndarray, np.ndarray]:
        """(outline, beam) of the board at a pose, as GL line pairs in room axes."""
        cells = np.array(list(self.cells.values())) * BOARD_SCALE
        margin = 1.5 * self.config.wavelength_m / 2 * BOARD_SCALE
        (x0, z0), (x1, z1) = cells[:, [0, 2]].min(0) - margin, cells[:, [0, 2]].max(0) + margin
        corners = np.array([[x0, 0, z0], [x1, 0, z0], [x1, 0, z1], [x0, 0, z1]])
        outline = np.array([corners[i % 4] for k in range(4) for i in (k, k + 1)])
        beam = np.array([[0, 0, 0], [0, BEAM_M, 0]])
        return outline @ rotation.T + position, beam @ rotation.T + position

    @staticmethod
    def _fan(rotation, position, vertical: bool) -> np.ndarray:
        """GL line pairs of the field of view (+-FOV_DEG, FAN_M long) at a pose: across, a ray every 15 deg and arcs at
        the RINGS_M; up / down, its two edges and the outer arc. (Lines, not a filled surface: a GLMeshItem without a
        shader of its own was drawn white by the GL state the other items leave.)"""
        def point(a: float, r: float) -> np.ndarray:
            across, forward = r * np.sin(a), r * np.cos(a)
            return np.array([0.0, forward, across] if vertical else [across, forward, 0.0])

        rays = np.radians([-FOV_DEG, FOV_DEG] if vertical else np.arange(-FOV_DEG, FOV_DEG + 1, 15))
        arcs = [FAN_M] if vertical else [r for r in RINGS_M if r <= FAN_M]
        segments = [p for a in rays for p in (np.zeros(3), point(a, FAN_M))]
        for r in arcs:
            arc = [point(a, r) for a in np.radians(np.linspace(-FOV_DEG, FOV_DEG, 25))]
            segments += [p for pair in zip(arc[:-1], arc[1:]) for p in pair]
        return np.array(segments) @ rotation.T + position

    def draw_board(self, rotation, position, mirror) -> None:
        if mirror != self._mirror_drawn:
            self.cells, self._mirror_drawn = antenna_layout(self.config, mirror), mirror
            for k, item in self.face_names.items():                  # seen from behind: right = x, up = z
                group = [p[2] for g, p in self.cells.items() if g[:2] == k[:2]]
                item.setAnchor((0.5, 1.3) if self.cells[k][2] >= np.mean(group) else (0.5, -0.3))   # lower row: below
                item.setPos(1000 * self.cells[k][0], 1000 * self.cells[k][2])
            span = 1000 * np.abs(np.array(list(self.cells.values()))).max() + 3
            self.face.setRange(xRange=(-span, span), yRange=(-span / 2, span / 2 + 2), padding=0)
        self.board = {k: position + rotation @ (BOARD_SCALE * p) for k, p in self.cells.items()}
        outline, beam = self._board_lines(rotation, position)
        self.outline.setData(pos=outline)
        self.beam.setData(pos=beam)
        self.beam_text.setData(pos=beam[1])
        self.fan_across.setData(pos=self._fan(rotation, position, False))
        self.fan_updown.setData(pos=self._fan(rotation, position, True))
        for k, item in self.names.items():
            item.setData(pos=self.board[k] + rotation @ np.array([0.0008, 0, 0.001]) * BOARD_SCALE)

    # -------------------------------------------------------------- start / stop / buttons
    def log(self, text: str) -> None:
        self.messages.appendPlainText(f"{time.strftime('%H:%M:%S')} {text}")

    def toggle(self) -> None:
        if self.busy:
            return
        if self.engine is not None:
            self.stop()
            return
        try:
            source = (ReplaySource(Recording.load(self.replay), speed=1.0, loop=True) if self.replay else
                      RadarSource(self.config, LiveOptions(cli_port=self.args.port, packet_delay_us=self.args.packet_delay),
                                  log=self.bridge.log.emit))
        except Exception as exc:
            self.log(f"cannot open the source: {type(exc).__name__}: {exc}")
            return
        engine = PoseEngine(source, self.config, tuple(self.args.range_m))
        engine.mirror = (self.mirror_lr.isChecked(), self.mirror_ud.isChecked())
        self.busy = True
        self.start_button.setEnabled(False)
        self.log("starting the radar (about 6 s) ..." if not self.replay else "playing the recording in a loop")

        def work() -> None:
            try:
                engine.start()
                self.bridge.started.emit(engine, "")
            except Exception as exc:
                try:
                    source.stop()
                except Exception:
                    pass
                if not self.replay:
                    quiet_radar()
                self.bridge.started.emit(None, f"{type(exc).__name__}: {exc}")

        threading.Thread(target=work, daemon=True).start()

    def on_started(self, engine, error: str) -> None:
        self.busy = False
        self.start_button.setEnabled(True)
        if engine is None:
            self.log(f"did not start: {error}. Close the Data Recorder / Radar BP Recorder first; "
                     "'python -m radarpipe check' tests the connection.")
            return
        self.engine = engine
        self.start_button.setText("Stop")
        self.reference_button.setEnabled(True)
        self.lock_button.setEnabled(True)
        self.log(f"running: people show after about {estimate.MOTION_S:g} s; to measure turning, keep the radar still "
                 "and press 'Set reference'")

    def stop(self) -> None:
        engine, self.engine = self.engine, None
        self.busy = True
        self.start_button.setEnabled(False)
        self.reference_button.setEnabled(False)
        self.lock_button.setEnabled(False)

        def work() -> None:
            try:
                engine.stop()
            except Exception as exc:
                self.bridge.log.emit(f"stop: {exc}")
            self.bridge.stopped.emit()

        threading.Thread(target=work, daemon=True).start()

    def on_stopped(self) -> None:
        self.busy = False
        self.start_button.setEnabled(True)
        self.start_button.setText("Start radar")
        self.log("stopped")

    def set_reference(self) -> None:
        if self.engine is not None:
            self.engine.requests.put("reference")
            self.log("reference: the pose of now is 0, the still objects of now are the map")

    def toggle_lock(self) -> None:
        """Lock the chest of the person seen now (confirm), or release it."""
        if self.engine is None:
            return
        self.engine.requests.put("release" if self.locked else "lock")
        self.log("chest released" if self.locked else
                 f"lock asked: the strongest person's chest; its heartbeat centre needs {chests.HEART_S:g} s of frames")

    def set_mirror(self) -> None:
        if self.engine is not None:
            self.engine.requests.put(("mirror", self.mirror_lr.isChecked(), self.mirror_ud.isChecked()))
        self.log(f"left / right {'mirrored' if self.mirror_lr.isChecked() else 'as dsp/angle.py'}, up / down "
                 f"{'mirrored' if self.mirror_ud.isChecked() else 'as dsp/angle.py'}: press 'Set reference' again")

    def closeEvent(self, event) -> None:
        self.timer.stop()
        if self.engine is not None:
            try:
                self.engine.stop()
            except Exception:
                pass
        event.accept()

    # -------------------------------------------------------------- drawing
    def refresh(self) -> None:
        engine = self.engine
        s = engine.snapshot if engine is not None else None
        if s is not None and s is not self._drawn:
            self._drawn = s
            self.draw(s)
        self.animate()
        if engine is not None:
            stats = getattr(engine.source, "stats", {})
            lost = f", {stats['dropped_frames']} dropped by the receiver" if stats.get("dropped_frames") else ""
            self.status.showMessage(f"{engine.source.label}: {engine.count} frames, {engine.incomplete} incomplete, "
                                    f"{engine.skipped} skipped here{lost}" + (f" | problem: {engine.problem}" if engine.problem else ""))

    def draw(self, s: dict) -> None:
        rot, pos = s["rotation"], s["position"]
        self.draw_board(rot, pos, s["mirror"])
        has_map = bool(s["landmarks"])
        self.ghost.setVisible(has_map)
        if has_map:
            self.ghost.setData(pos=self._board_lines(np.eye(3), np.zeros(3))[0])
        objects, people = s["objects"], s["people"]
        seen = np.array([rot @ f.xyz for f in objects]) if objects else np.zeros((0, 3))     # turned about the radar
        self.seen_dots.setVisible(len(seen) > 0)
        if len(seen):
            self.seen_dots.setData(pos=seen, color=_rgba(SEEN_COLOR, 0.9))
        persons = np.array([rot @ p.xyz for p in people]) if people else np.zeros((0, 3))
        self.people_dots.setVisible(len(persons) > 0)
        if len(persons):
            self.people_dots.setData(pos=persons, color=_rgba(PERSON_COLOR, 0.95))
        for k, item in enumerate(self.people_text):
            if k < len(people):
                item.setData(pos=persons[k] + np.array([0, 0, 0.12]),
                             text=f"person {people[k].range_m:.2f} m, {direction_words(people[k].xyz)}")
            else:
                item.setData(text="")
        matched = {i for i, _ in s["matched"]}
        self.map_dots.setVisible(has_map)
        if has_map:
            points = np.array([p for p, _ in s["landmarks"]])
            colors = np.array([_rgba(MAP_COLOR, 1.0) if k in matched else _rgba(MAP_IDLE_COLOR, 0.8) for k in range(len(points))])
            self.map_dots.setData(pos=points, color=colors)
            still = points[sorted(matched)] if matched else np.zeros((0, 3))
        else:
            still = seen
        self.targets = np.vstack([persons, still])[:MAX_RAYS]
        self.targets_radar = [p.xyz for p in people] + [f.xyz for f in objects]
        chest, heart = s["chest"], s["heart"]
        self.heart_dot.setVisible(heart is not None)
        if heart is not None:
            at = rot @ heart.xyz
            self.heart_dot.setData(pos=at[None], color=_rgba(HEART_COLOR))
            self.heart_text.setData(pos=at + np.array([0, 0, -0.12]), text=f"heartbeat centre {np.linalg.norm(heart.xyz):.2f} m")
        else:
            self.heart_text.setData(text="")
        for plane in self.planes:
            plane.show(people, objects[:MAX_LABELS], None if chest is None else chest["xyz"], heart)
        self.show_chest(s)
        self.show_numbers(s)

    def show_chest(self, s: dict) -> None:
        chest, heart = s["chest"], s["heart"]
        self.locked = chest is not None
        self.lock_button.setText("Release chest" if self.locked else "Lock chest (confirm)")
        if chest is None:
            self.chest_label.setText(f"<b style='color:{HEART_COLOR}'>Chest</b>: not locked"
                                     f"{' (' + s['lock_note'] + ')' if s['lock_note'] else ''}. When a person shows in green, "
                                     "press 'Lock chest (confirm)' to lock onto that chest; the centre of its heartbeat is "
                                     "then looked for.")
            self.heart_box.setVisible(False)
            return
        unseen = s["time"] - chest["seen_s"]
        lines = [f"<b style='color:{PERSON_COLOR}'>Locked chest</b>: {np.linalg.norm(chest['xyz']):.2f} m, "
                 f"{direction_words(chest['xyz'])} (locked {s['time'] - chest['locked_s']:.0f} s ago"
                 f"{'' if unseen < chests.LOST_S else f'; NOT seen for {unseen:.0f} s'})"]
        if heart is None:
            lines.append(f"<b style='color:{HEART_COLOR}'>&#9829; heartbeat centre</b>: looking (needs at least 4 s of frames)")
        else:
            lines.append(f"<b style='color:{HEART_COLOR}'>&#9829; heartbeat strongest</b> at <b>{np.linalg.norm(heart.xyz):.2f} m, "
                         f"{direction_words(heart.xyz)}</b>: {heart.snr_db:.0f} dB over the noise, {heart.rms_um:.0f} µm rms in "
                         f"{chests.HEART_BAND_HZ[0]:g}-{chests.HEART_BAND_HZ[1]:g} Hz, strongest at {heart.rate_bpm:.0f} /min "
                         f"(breathing {heart.breath_bpm:.0f} /min, its harmonics left out); {heart.cells} cells searched")
            h, v = chests.bearing(heart.xyz)
            dh, dv = chests.STEP_DEG, chests.STEP_DEG
            dr = float(heart.r_m[1] - heart.r_m[0]) if len(heart.r_m) > 1 else self.config.range_resolution_m
            for image, data, rows, step, mark, at in ((self.heart_image, heart.map_db, heart.v_deg, dv, self.heart_mark, v),
                                                      (self.depth_image, heart.depth_db, heart.r_m, dr, self.depth_mark,
                                                       float(np.linalg.norm(heart.xyz)))):
                image.setImage(data.T, levels=(float(data.min()), float(data.max()) + 1e-6))
                image.setRect(QtCore.QRectF(float(heart.h_deg[0]) - dh / 2, float(rows[0]) - step / 2,
                                            dh * len(heart.h_deg), step * len(rows)))
                mark.setData([h], [at])
            lines.append(f"Distance (the radar's y axis) from the range bins: {len(heart.r_m)} bins of "
                         f"{100 * dr:.1f} cm searched, {heart.r_m[0]:.2f}-{heart.r_m[-1]:.2f} m, the centre interpolated "
                         "between them; the angles from the antennas.")
        self.heart_box.setVisible(heart is not None)
        self.chest_label.setText("<br>".join(lines))

    def animate(self) -> None:
        """The TX take turns (the order of the cfg), the one sending now drawn big; its wave goes out (red) in the first
        half of a round and the echoes come back to every RX (blue) in the second."""
        rounds, phase = divmod((time.perf_counter() - self.t0) / WAVE_S, 1.0)
        tx = f"TX{self.config.tx_order[int(rounds) % len(self.config.tx_order)]}"
        names = list(self.cells)
        running = self.engine is not None
        show = len(self.targets) > 0 and running
        hearing = show and phase >= 0.5
        big = [k == tx or (hearing and k.startswith("RX")) for k in names]
        colors = [_rgba(TX_COLOR if k.startswith("TX") else RX_COLOR, 1.0 if k == tx or k.startswith("RX") else 0.4)
                  for k in names]
        self.antennas.setData(pos=np.array([self.board[k] for k in names]), color=np.array(colors),
                              size=np.array([20.0 if b else 13.0 for b in big]))
        self.face_dots.setData(x=[1000 * self.cells[k][0] for k in names], y=[1000 * self.cells[k][2] for k in names],
                               brush=[pg.mkBrush(QtGui.QColor.fromRgbF(*c)) for c in colors],
                               size=[24 if b else 15 for b in big])
        for plane in self.planes:
            plane.animate(phase if running else None, self.targets_radar[:MAX_RAYS])
        for item in (self.tx_rays, self.rx_rays, self.tx_pulses, self.rx_pulses):
            item.setVisible(show)
        if not show:
            return
        tx_at = self.board[tx]
        rx_at = np.array([self.board[f"RX{r}"] for r in self.config.rx_channels])
        p = self.targets
        self.tx_rays.setData(pos=np.array([q for t in p for q in (tx_at, t)]))
        self.rx_rays.setData(pos=np.array([q for t in p for r in rx_at for q in (t, r)]))
        if phase < 0.5:
            self.tx_pulses.setData(pos=tx_at + (p - tx_at) * (phase / 0.5), color=_rgba(TX_COLOR), size=10)
            self.rx_pulses.setVisible(False)
        else:
            f = (phase - 0.5) / 0.5
            self.rx_pulses.setData(pos=(p[:, None] + (rx_at[None] - p[:, None]) * f).reshape(-1, 3), color=_rgba(RX_COLOR), size=8)
            self.tx_pulses.setVisible(False)

    def show_numbers(self, s: dict) -> None:
        lines = []
        if s["radar_moving"]:
            lines.append(f"<b style='color:{WARN}'>The radar itself is moving</b> (turned or held in the hand): every "
                         "object looks moving, so people and objects cannot be told apart until it stands still.")
        people, objects = s["people"], s["objects"]
        lines.append(f"<b style='color:{PERSON_COLOR}'>People</b> (something moving over the last {estimate.MOTION_S:g} s, "
                     f"e.g. breathing): {'none' if not people else len(people)}")
        for k, p in enumerate(people, 1):
            lines.append(f"&nbsp;&nbsp;{k}. <b>{p.range_m:.2f} m, {direction_words(p.xyz)}</b> "
                         f"(moves {p.moving_db:.0f} dB over the noise)")
        on_map = {j: i for i, j in s["matched"]}
        lines.append(f"<b style='color:{OBJECT_TEXT}'>Objects</b> (still, strongest first): {'none' if not objects else len(objects)}")
        for k, f in enumerate(objects):
            lines.append(f"&nbsp;&nbsp;{k + 1}. {f.range_m:.2f} m, {direction_words(f.xyz)} ({f.peak_db:.0f} dB"
                         f"{', map M' + str(on_map[k] + 1) if k in on_map else ''})")
        self.seen_label.setText("<br>".join(lines))
        turn, tilt, roll = estimate.angles(s["rotation"])
        x, y, z = 100 * s["position"]
        if s["landmarks"]:
            self.pose_label.setText(
                f"<b>Pose</b> (since 'Set reference' {time.perf_counter() - s['reference_s']:.0f} s ago): "
                f"turned <b>{'left' if turn >= 0 else 'right'} {abs(turn):.1f}°</b>, tilted <b>{'up' if tilt >= 0 else 'down'} "
                f"{abs(tilt):.1f}°</b>, rolled <b>{'right' if roll >= 0 else 'left'} {abs(roll):.1f}°</b>"
                f"{'' if s['roll_known'] else ' (roll kept, not measured now)'}; moved {'right' if x >= 0 else 'left'} "
                f"{abs(x):.0f}, {'forward' if y >= 0 else 'back'} {abs(y):.0f}, {'up' if z >= 0 else 'down'} {abs(z):.0f} cm "
                f"(rough{'' if s['position_known'] else ', kept: needs 3 objects not in one line'})")
        else:
            self.pose_label.setText("<b>Pose</b>: press 'Set reference' to measure how the radar is turned from now on "
                                    "(not needed for people and objects)")
        state = s["state"]
        self.state_label.setText(f"<b style='color:{STATE_COLOR.get(state, INK)}'>{state}</b>: {s['why']}")


def load_zero(path) -> str:
    """An angle zero file (Data Recorder 'Set angle zero here') if one is asked for; the line that says what is used.

    None by default. A turn keeps the angles between reflectors, and the pose relies on that. On three recordings
    of a still radar (2026-10-09 13:12, 2026-10-14 14:17 and 14:18) the three fixed reflectors at 2.06 / 2.25 /
    2.43 m were 35 / 72 / 107 deg apart without an angle zero (plane-wave fit 0.96-1.00) and 21 / 50 / 29 deg
    apart with recordings/datarec/angle_zero.json of 2026-10-14 15:04 (fit 0.92-0.99): their order changes. That
    file shifts the phase by about 214 deg per antenna column, so directions wrap round (a person read at -10.5 deg
    without it reads -90)."""
    if path is None or str(path).lower() == "none":
        return ("Angle zero: none: directions as the antennas give them (a person sitting straight in front of this board "
                "has read 10-17° to the right, dsp/angle.py).")
    path = Path(path)
    if not path.exists():
        return f"Angle zero: {path} does not exist; directions read about 10-17 deg off straight ahead (dsp/angle.py)."
    cal = calibration.Calibration.load(path)
    calibration.use(cal)
    return f"Angle zero: {path} ({cal.note})."


def run(args) -> int:
    replay = Path(args.replay) if args.replay else None
    try:
        config = Recording.load(replay).config if replay else RadarConfig.from_file(args.cfg)
        zero_text = load_zero(args.angle_zero)
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}")
        return 2
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = PoseWindow(args, config, replay, zero_text)
    window.show()
    return app.exec_()
