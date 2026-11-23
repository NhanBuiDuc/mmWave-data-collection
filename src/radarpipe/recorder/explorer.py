"""Pipeline explorer: a second window that shows the signal chain one step at a time.

    1 Raw ADC -> 2 Range FFT -> 3 Target selection -> 4 Phase / I-Q -> 5 Chest displacement
    -> 6 Vital signs -> 7 BP estimation

It is a tool for learning what the radar data go through, and it costs nothing while it is
closed: the window tells the processor which step is open (`processor.view`), the processor
computes only that step's arrays, and only that step's plots exist (they are built the first
time the step is opened). A step that needs history shows "collecting" for a few seconds.

Each step is: where the data come from and go to, what the picture shows, the picture, a line
of numbers. The texts are English (plot text is English everywhere in radarpipe).
"""
from __future__ import annotations

import math

import numpy as np
from PyQt5 import QtCore, QtWidgets
import pyqtgraph as pg

from radarpipe.recorder.process import EMPTY, FULL_SCALE, LOST, OTHER_ON_DB, RAW_S, VIEWS
from radarpipe.viz.style import GRID, INK, INK_2, MUTED, RAMPS, SERIES, SURFACE

RED = RAMPS["diverging"][3]
TITLE_SIZE = "9pt"

# name, data flow, what am I looking at - in the order of process.VIEWS
STEPS = (
    ("Raw ADC", "antenna voltage  →  ADC  →  I/Q samples of one chirp",
     "During one chirp the radar samples what comes back {samples} times in {window_us} µs while its frequency "
     "sweeps {ghz} GHz, as two numbers per sample: I and Q. A reflector at distance R produces a tone whose frequency grows with R, so several reflectors "
     "give a sum of tones. Top: the newest chirp of one receiver. Left: that chirp for every frame of the last "
     "second, one row per frame (a grey row is a frame that was lost). Right: the level over the last minute."),
    ("Range FFT", "I/Q samples  →  FFT over the {samples} samples  →  one complex number per distance (range bin)",
     "The FFT separates the tones: bin k holds what was reflected from k × {bin_cm} cm. Peaks are reflectors (body, "
     "chair, wall); the tallest is often NOT the chest. This is done for 12 virtual channels (3 TX × 4 RX, the 4 "
     "chirp loops of a TX averaged); shown is their mean magnitude for the newest frame."),
    ("Target selection", "range bins over time  →  remove what does not move  →  the bin of the chest, and who else is there",
     "Left: every range bin over the last 10 s (bright = strong reflection). A wall is bright but constant; a "
     "breathing chest changes. Right: the power of what MOVED in the last 2 s per range bin. The subject is the "
     "nearest strong mover between {gate_lo} and {gate_hi} m (orange line; the grey band is the subject's own body) and the "
     "program does not jump to a stronger mover farther away. Anything else that moves nearly as strongly (above "
     "the dashed -6 dB line) and not in step with the subject is reported as somebody or something else in "
     "range: a person beside or behind, an arm or a hand in front (red line)."),
    ("Phase / I-Q", "complex value of the chest bin, frame after frame  →  circle fit  →  unwrapped phase",
     "Each frame gives one complex number at the chest bin. When the chest moves by d, that number turns by "
     "4π·d/λ (λ = {lambda_mm} mm), so the points run along an arc. The arc is not centred on zero: the centre is "
     "everything in that bin that does not move. Fit the circle, measure the angle around ITS centre, and remove "
     "the jumps at ±π (unwrap). Chest motion is invisible in one ADC chirp; it lives in this phase."),
    ("Chest displacement", "unwrapped phase  →  × λ / 4π  →  millimetres",
     "displacement = phase × wavelength / (4π): one radian is {mm_per_rad} mm. The slow wave is breathing (several mm), "
     "the small ripple riding on it is the heartbeat (a few tenths of a mm). Movement of the body is larger than "
     "both, which is why the person has to sit still."),
    ("Vital signs", "displacement  →  band-pass filters  →  spectrum  →  breathing rate, heart rate",
     "Left: the displacement filtered to the breathing band (0.1-0.5 Hz) and to the heart band (0.8-2 Hz at rest, "
     "to 3 Hz after exercise). Right: their spectra; a rate is the frequency of a peak × 60. The heart rate shown "
     "is tracked over time on all channels, because the single largest peak is often a harmonic of breathing."),
    ("BP estimation", "pulse waveform features  →  model  →  SYS / DIA   (not computed)",
     "No blood pressure is estimated here. The models tried so far (WaveBP, RF-BP, mmRBP, TRCCBP) are, on people "
     "they have not seen, no better than always answering the average, so a number on this screen would not be a "
     "measurement. What this program does for step 7 is collect its answer key: the Omron readings below, each "
     "tied to the radar frames recorded while the Omron was measuring."),
)


def label(text: str = "", size: int = 13, bold: bool = False, color: str = INK, centre: bool = False):
    widget = QtWidgets.QLabel(text)
    widget.setStyleSheet(f"font-size: {size}px; color: {color}; font-weight: {'600' if bold else '400'}; border: none;")
    widget.setWordWrap(True)
    if centre:
        widget.setAlignment(QtCore.Qt.AlignCenter)
    return widget


def plot_widget(title: str, x: str, y: str) -> pg.PlotWidget:
    """A plot that is only looked at: no mouse zoom, no menu, short title."""
    widget = pg.PlotWidget(background=SURFACE)
    item = widget.getPlotItem()
    item.setTitle(title, size=TITLE_SIZE)
    item.setLabel("bottom", x)
    item.setLabel("left", y)
    item.showGrid(x=True, y=True, alpha=0.3)
    item.setMenuEnabled(False)
    item.setMouseEnabled(False, False)
    item.hideButtons()
    return widget


def _image(plot: pg.PlotWidget, ramp: str, extra: str | None = None) -> pg.ImageItem:
    """An image in a plot with one of the style ramps as colour table (+ one extra colour at 255)."""
    stops = [pg.mkColor(colour).getRgb()[:3] for colour in RAMPS[ramp]]
    lut = pg.ColorMap(np.linspace(0, 1, len(stops)), stops).getLookupTable(nPts=255 if extra else 256)[:, :3]
    if extra:
        lut = np.vstack([lut, pg.mkColor(extra).getRgb()[:3]])
    item = pg.ImageItem()
    item.setLookupTable(lut.astype(np.uint8))
    plot.getPlotItem().addItem(item)
    return item


def _row(*widgets, stretch=()) -> QtWidgets.QWidget:
    page = QtWidgets.QWidget()
    box = QtWidgets.QHBoxLayout(page)
    box.setContentsMargins(0, 0, 0, 0)
    for k, widget in enumerate(widgets):
        box.addWidget(widget, stretch[k] if k < len(stretch) else 1)
    return page


class PipelineWindow(QtWidgets.QWidget):
    """`attach(processor)` connects it to the data; `show_snapshot` draws; hiding it stops the work."""

    def __init__(self, title: str):
        super().__init__(None, QtCore.Qt.Window)
        self.setWindowTitle(title)
        self.resize(1080, 720)
        self.setStyleSheet(f"QWidget {{ background: {SURFACE}; color: {INK}; font-size: 13px; }} "
                           f"QComboBox {{ background: white; border: 1px solid {MUTED}; border-radius: 4px; padding: 3px; }}")
        self.processor, self.readings = None, ""
        self._drawn, self._pages, self._ymax = None, {}, 0.0
        outer = QtWidgets.QHBoxLayout(self)
        self.steps = QtWidgets.QListWidget()
        self.steps.setFixedWidth(200)
        self.steps.setStyleSheet(f"QListWidget {{ border: 1px solid {GRID}; font-size: 14px; }} "
                                 f"QListWidget::item {{ padding: 9px; }} "
                                 f"QListWidget::item:selected {{ background: #dce9f9; color: {INK}; font-weight: 600; }}")
        self.steps.addItems([f"{n}   {name}" for n, (name, _, _) in enumerate(STEPS, 1)])
        outer.addWidget(self.steps)
        right = QtWidgets.QVBoxLayout()
        self.l_title, self.l_flow = label("", 18, bold=True), label("", 14, color=SERIES[0])
        self.l_about = label("", 13, color=INK_2)
        self.stack = QtWidgets.QStackedWidget()
        self.l_numbers, self.l_sync = label("", 15, bold=True), label("", 13, color=INK_2)
        for widget in (self.l_title, self.l_flow, self.l_about):
            right.addWidget(widget)
        right.addWidget(self.stack, 1)
        right.addWidget(self.l_numbers)
        right.addWidget(self.l_sync)
        outer.addLayout(right, 1)
        self.steps.currentRowChanged.connect(self._select)
        self.steps.setCurrentRow(0)

    # ------------------------------------------------------------------ which step is computed
    @property
    def key(self) -> str:
        return VIEWS[max(self.steps.currentRow(), 0)]

    def attach(self, processor) -> None:
        """The processor of the running (or reviewed) session; None when there is none."""
        self.processor = processor
        self._select(max(self.steps.currentRow(), 0))            # the texts quote this session's numbers
        self._tell()

    def _facts(self) -> dict:
        """The numbers the step texts quote, from the radar config of the session shown ("…" without one)."""
        names = ("samples", "window_us", "ghz", "bin_cm", "gate_lo", "gate_hi", "lambda_mm", "mm_per_rad")
        if self.processor is None:
            return dict.fromkeys(names, "…")
        cfg, (lo, hi) = self.processor.config, self.processor.gate_m
        window_s = cfg.num_samples / cfg.sample_rate_hz
        values = (cfg.num_samples, f"{window_s * 1e6:.0f}", f"{cfg.slope_hz_per_s * window_s / 1e9:.1f}",
                  f"{cfg.range_resolution_m * 100:.1f}", f"{lo:.2f}", f"{hi:.2f}", f"{cfg.wavelength_m * 1e3:.2f}",
                  f"{cfg.wavelength_m * 1e3 / (4 * np.pi):.2f}")
        return dict(zip(names, values))

    def _tell(self) -> None:
        if self.processor is not None:
            self.processor.view = self.key if self.isVisible() else None

    def _select(self, row: int) -> None:
        key, (name, flow, about) = VIEWS[row], STEPS[row]
        if key not in self._pages:                               # plots are built when a step is first opened
            self._pages[key] = getattr(self, f"_build_{key}")()
            self.stack.addWidget(self._pages[key])
        self.stack.setCurrentWidget(self._pages[key])
        self.l_title.setText(f"STEP {row + 1} of {len(STEPS)}  ·  {name.upper()}")
        facts = self._facts()
        self.l_flow.setText(flow.format(**facts))
        self.l_about.setText(about.format(**facts))
        self.l_numbers.setText("")
        self.l_sync.setText("")
        self._drawn = None
        self._tell()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._tell()

    def hideEvent(self, event) -> None:
        super().hideEvent(event)
        self._tell()

    def show_snapshot(self, snap) -> None:
        """Draw the open step from a snapshot (once per new set of arrays)."""
        if snap is None or not self.isVisible():
            return
        if snap.view != self.key or snap.data is None:
            self.l_sync.setText(f"Collecting data for this step: {snap.history_s:.0f} s so far "
                                "(nothing was computed while the step was closed)…")
            return
        if snap.data is self._drawn:
            return
        self._drawn = snap.data
        self.l_sync.setText("")
        self.l_numbers.setText(getattr(self, f"_draw_{self.key}")(snap, snap.data))

    # ------------------------------------------------------------------ 1 raw ADC
    def _build_adc(self):
        page = QtWidgets.QWidget()
        box = QtWidgets.QVBoxLayout(page)
        box.setContentsMargins(0, 0, 0, 0)
        tools = QtWidgets.QHBoxLayout()
        self.rx_box, self.part_box = QtWidgets.QComboBox(), QtWidgets.QComboBox()
        self.rx_box.addItems([f"RX{k}" for k in range(1, 5)])
        self.part_box.addItems(["I", "Q"])
        for caption, widget in (("Receiver", self.rx_box), ("Map shows", self.part_box)):
            widget.currentIndexChanged.connect(lambda _: self._raw_choice())
            tools.addWidget(label(caption, 12, color=INK_2))
            tools.addWidget(widget)
        tools.addStretch(1)
        box.addLayout(tools)
        wave = plot_widget("newest chirp: I blue, Q orange (red dashes = ADC full scale)", "ADC sample", "ADC counts")
        self.p_wave = wave.getPlotItem()
        self.wave = [self.p_wave.plot(pen=pg.mkPen(colour, width=2)) for colour in SERIES[:2]]
        for level in (-FULL_SCALE, FULL_SCALE):
            self.p_wave.addLine(y=level, pen=pg.mkPen(RED, style=QtCore.Qt.DashLine))
        box.addWidget(wave, 5)
        frames = plot_widget("the same chirp, every frame of the last second (grey row = frame lost)", "ADC sample", "time (s)")
        frames.getPlotItem().getAxis("left").setTicks([[(-RAW_S, f"-{RAW_S:g}"), (-RAW_S / 2, f"-{RAW_S / 2:g}"), (0, "now")]])
        self.adc_map = _image(frames, "diverging", INK_2)
        level = plot_widget("ADC level, last minute", "time (s)", "peak, % of full scale")
        level.getPlotItem().setYRange(0, 100, padding=0.02)
        level.getPlotItem().setXRange(-60, 0, padding=0.02)
        level.getPlotItem().getAxis("left").setTicks([[(value, str(value)) for value in (0, 25, 50, 75, 100)]])
        self.adc_level = level.getPlotItem().plot(pen=pg.mkPen(SERIES[0], width=2))
        box.addWidget(_row(frames, level, stretch=(3, 2)), 4)
        return page

    def _raw_choice(self) -> None:
        if self.processor is not None:
            self.processor.rx, self.processor.part = self.rx_box.currentIndex(), self.part_box.currentText()

    def _draw_adc(self, snap, data) -> str:
        self.wave[0].setData(data["adc"].real)
        self.wave[1].setData(data["adc"].imag)
        ymax = float(min(FULL_SCALE, 2.0 ** math.ceil(math.log2(max(snap.i_peak, snap.q_peak, 64.0) * 1.25))))
        if ymax != self._ymax:                                   # the scale moves in steps, not with every frame
            self._ymax = ymax
            self.p_wave.setYRange(-1.05 * ymax, 1.05 * ymax, padding=0)
            self.p_wave.getAxis("left").setTicks([[(k * ymax / 2, f"{k * ymax / 2:,.0f}") for k in range(-2, 3)]])
        values, state = data["map"], data["state"]
        scale = float(np.abs(values).max()) or 1.0
        cells = np.clip(values / scale * 127.0 + 127.0, 0, 254).astype(np.uint8)
        cells[state == EMPTY] = 127
        cells[state == LOST] = 255
        self.adc_map.setImage(cells.T, levels=(0, 255), autoLevels=False)
        self.adc_map.setRect(QtCore.QRectF(0.0, -RAW_S, cells.shape[1], RAW_S))
        self.adc_level.setData(data["trend_s"], data["trend_peak"])
        return (f"{len(data['adc'])} samples per chirp  ·  I peak {snap.i_peak:,.0f}  ·  Q peak {snap.q_peak:,.0f}  ·  "
                f"RMS {snap.rms:,.0f}  ·  peak {snap.peak_fs:.0%} of full scale  ·  clipping {snap.saturation:.2%}  ·  "
                f"lost rows {int((state == LOST).sum())} of {len(state)}")

    # ------------------------------------------------------------------ 2 range FFT
    def _build_fft(self):
        plot = plot_widget("range profile of the newest frame (mean of 12 channels)", "range (m)", "magnitude (dB)")
        item = plot.getPlotItem()
        self.fft_curve = item.plot(pen=pg.mkPen(SERIES[0], width=2))
        self.fft_peak = item.addLine(x=0, pen=pg.mkPen(MUTED, style=QtCore.Qt.DashLine), label="strongest",
                                     labelOpts={"position": 0.95, "color": INK_2})
        self.fft_chest = item.addLine(x=0, pen=pg.mkPen(SERIES[1], width=2), label="chest bin",
                                      labelOpts={"position": 0.85, "color": SERIES[1]})
        return plot

    def _draw_fft(self, snap, data) -> str:
        r, peak = data["range_m"], data["peak_bin"]
        self.fft_curve.setData(r, data["profile_db"])
        self.fft_peak.setValue(float(r[peak]))
        self.fft_chest.setValue(snap.range_m)
        return (f"{len(r)} range bins shown  ·  bin spacing {100 * (r[1] - r[0]):.1f} cm  ·  strongest reflection: bin {peak} "
                f"= {r[peak]:.2f} m  ·  chest: bin {snap.bin} = {snap.range_m:.2f} m")

    # ------------------------------------------------------------------ 3 target selection
    def _build_target(self):
        history = plot_widget("range bins over time (bright = strong reflection)", "time (s)", "range (m)")
        self.target_map = _image(history, "sequential")
        self.target_line = history.getPlotItem().addLine(y=0, pen=pg.mkPen(SERIES[1], width=2))
        moving = plot_widget("what moved in the last 2 s", "range (m)", "moving power (dB, 0 = strongest)")
        item = moving.getPlotItem()
        self.target_own = pg.LinearRegionItem(movable=False, brush=pg.mkBrush(137, 135, 129, 50), pen=pg.mkPen(None))
        item.addItem(self.target_own)
        self.target_curve = item.plot(pen=pg.mkPen(SERIES[0], width=2), symbol="o", symbolSize=4,
                                      symbolBrush=SERIES[0], symbolPen=None)
        self.target_mark = item.addLine(x=0, pen=pg.mkPen(SERIES[1], width=2))
        self.target_other = item.addLine(x=0, pen=pg.mkPen(RED, width=2))
        self.target_level = item.addLine(y=0, pen=pg.mkPen(MUTED, style=QtCore.Qt.DashLine))
        return _row(history, moving, stretch=(3, 2))

    def _draw_target(self, snap, data) -> str:
        r, image = data["range_m"], data["waterfall_db"]
        top = float(image.max())
        self.target_map.setImage(image, levels=(top - 40, top), autoLevels=False)
        self.target_map.setRect(QtCore.QRectF(-data["seconds"], 0.0, data["seconds"], float(r[-1])))
        self.target_line.setValue(snap.range_m)
        self.target_curve.setData(data["moving_m"], data["moving_db"])
        self.target_mark.setValue(snap.range_m)
        self.target_own.setRegion(data["own_m"])
        subject = float(np.interp(snap.range_m, data["moving_m"], data["moving_db"]))
        self.target_level.setValue(subject + OTHER_ON_DB)
        self.target_other.setVisible(snap.intruder)
        self.target_other.setValue(snap.other_m if snap.intruder else 0.0)
        others = "nothing else is moving in range" if not np.isfinite(snap.other_m) or snap.other_db < -30 else \
            (f"{'SOMEBODY / SOMETHING ELSE' if snap.intruder else 'strongest other mover'} at {snap.other_m:.2f} m: "
             f"{snap.other_db:+.0f} dB of the subject, in step with the subject {snap.other_copy:.0%}")
        return (f"subject: bin {snap.bin} = {snap.range_m:.2f} m, {'locked by hand' if snap.locked else 'chosen automatically'}, "
                f"confidence {snap.confidence:.0%}  ·  {others}")

    # ------------------------------------------------------------------ 4 phase / I-Q
    def _build_phase(self):
        circle = plot_widget("chest bin in the complex plane, last 10 s", "I", "Q")
        circle.getPlotItem().setAspectLocked(True)
        self.iq_points = circle.getPlotItem().plot(pen=None, symbol="o", symbolSize=4, symbolPen=None, symbolBrush=SERIES[0])
        self.iq_circle = circle.getPlotItem().plot(pen=pg.mkPen(SERIES[1], width=2))
        self.iq_centre = circle.getPlotItem().plot(pen=None, symbol="+", symbolSize=14, symbolPen=pg.mkPen(SERIES[1], width=2))
        phase = plot_widget("angle around the circle centre, unwrapped", "time (s)", "phase (rad)")
        self.phase_curve = phase.getPlotItem().plot(pen=pg.mkPen(SERIES[0], width=2))
        return _row(circle, phase, stretch=(2, 3))

    def _draw_phase(self, snap, data) -> str:
        centre, radius, angle = data["centre"], data["radius"], np.linspace(0, 2 * np.pi, 120)
        self.iq_points.setData(data["iq"].real, data["iq"].imag)
        self.iq_circle.setData(centre.real + radius * np.cos(angle), centre.imag + radius * np.sin(angle))
        self.iq_centre.setData([centre.real], [centre.imag])
        self.phase_curve.setData(data["t_s"], data["phase_rad"])
        span = float(np.ptp(data["phase_rad"]))
        return (f"circle radius {radius:,.0f}  ·  centre {abs(centre):,.0f} from the origin (the part that does not move)  ·  "
                f"phase swings {span:.1f} rad = {span * data['mm_per_rad']:.1f} mm of chest travel")

    # ------------------------------------------------------------------ 5 chest displacement
    def _build_displacement(self):
        plot = plot_widget("chest displacement, last 20 s", "time (s)", "displacement (mm)")
        self.disp_curve = plot.getPlotItem().plot(pen=pg.mkPen(SERIES[0], width=2))
        return plot

    def _draw_displacement(self, snap, data) -> str:
        self.disp_curve.setData(data["t_s"], data["disp_mm"])
        return (f"peak to peak (5 s) {snap.disp_pp_mm:.1f} mm  ·  surface speed {snap.motion_mm_s / 1000:.3f} m/s  ·  "
                f"movement {snap.motion.upper()}")

    # ------------------------------------------------------------------ 6 vital signs
    def _build_vitals(self):
        waves = QtWidgets.QWidget()
        box = QtWidgets.QVBoxLayout(waves)
        box.setContentsMargins(0, 0, 0, 0)
        breath = plot_widget("breathing band", "", "mm")
        heart = plot_widget("heart band", "time (s)", "mm")
        self.breath_curve = breath.getPlotItem().plot(pen=pg.mkPen(SERIES[0], width=2))
        self.heart_curve = heart.getPlotItem().plot(pen=pg.mkPen(SERIES[1], width=2))
        box.addWidget(breath)
        box.addWidget(heart)
        spectrum = plot_widget("spectra of the two bands (each scaled to 1)", "frequency (Hz)", "relative amplitude")
        self.spectra = [spectrum.getPlotItem().plot(pen=pg.mkPen(colour, width=2)) for colour in SERIES[:2]]
        self.rate_lines = [spectrum.getPlotItem().addLine(x=0, pen=pg.mkPen(colour, style=QtCore.Qt.DashLine))
                           for colour in SERIES[:2]]
        return _row(waves, spectrum, stretch=(3, 2))

    def _draw_vitals(self, snap, data) -> str:
        self.breath_curve.setData(data["t_s"], data["breath_mm"])
        self.heart_curve.setData(data["t_s"], data["heart_mm"])
        for curve, values in zip(self.spectra, (data["breath_spectrum"], data["heart_spectrum"])):
            curve.setData(data["freqs"], values / (float(values.max()) or 1.0))
        for line, rate in zip(self.rate_lines, (snap.breath_bpm, snap.heart_bpm)):
            line.setValue((rate or 0.0) / 60)
        rate = lambda value: "--" if value is None else f"{value:.0f} /min ({value / 60:.2f} Hz)"
        return (f"breathing {rate(snap.breath_bpm)}  ·  heart {rate(snap.heart_bpm)}  ·  largest single peak in the "
                f"heart band {data['single_peak_bpm']:.0f} /min  ·  heart band {data['band'][0]:g}-{data['band'][1]:g} Hz")

    # ------------------------------------------------------------------ 7 blood pressure
    def _build_bp(self):
        self.l_readings = label("", 15)
        self.l_readings.setAlignment(QtCore.Qt.AlignTop)
        return self.l_readings

    def _draw_bp(self, snap, data) -> str:
        self.l_readings.setText(self.readings or "No Omron reading has been entered in this session yet.")
        return "SYS  ---     DIA  ---     (no estimate: see the text above)"
