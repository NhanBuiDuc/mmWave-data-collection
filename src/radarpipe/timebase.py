"""The PC clock every device is stamped with, and the clock of the radar frames.

One clock for all arrivals: time.perf_counter() (Windows: QueryPerformanceCounter, steps of 100 ns, monotonic, never
stepped by a time synchronisation). In every file it is the column `pc_perf_s`. time.time() is not used for stamps:
in Python 3.10 on Windows it moves in steps of 15.6 ms. UNIX time (`epoch_s`) is derived from it, for people and for
other programs: epoch_s = pc_perf_s + epoch_minus_perf_s of ONE anchor per recording (`anchor()`, read from the
system's precise clock). Two rows 1 ms apart in pc_perf_s are therefore 1 ms apart in epoch_s as well.

A measured arrival is the true instant plus a delay that is never negative (network, Bluetooth, the operating system,
this program). `Envelope` takes the LOWER envelope of (arrival - device time): the arrivals with the smallest delay.
What stays inside every time is that smallest delay itself, a constant which arrivals alone cannot show.

Radar frames: frame k starts k frame periods after frame 0 on the radar's own clock. `FrameClockLog` writes
frame_clock.csv: for every frame the PC clock at which the first UDP packet holding bytes of it arrived. That packet
is sent inside the first chirp of the frame (a packet needs at most 1456 new bytes, the first chirp brings more), so
the lower envelope of these arrivals is the start of the frame plus a fraction of a millisecond. `FrameClock` turns
frame numbers into PC time and back; a frame that never came has no row and still has a time.
"""
from __future__ import annotations

import bisect
import ctypes
from datetime import datetime
from pathlib import Path
import sys
import time

import numpy as np

FRAME_CLOCK_FILE = "frame_clock.csv"
KNOT_S, WINDOW_S, CELL_S = 30.0, 60.0, 0.25     # envelope: a knot every 30 s from the points within 60 s; lowest point per 0.25 s
MIN_SPAN_S, MIN_POINTS = 5.0, 8                 # shorter than this: no slope; a window with fewer points gives no knot
PC_CLOCK = "time.perf_counter() of the recording PC, seconds (QueryPerformanceCounter: monotonic, steps of 100 ns)"


def now() -> float:
    """The PC clock of every stamp, seconds."""
    return time.perf_counter()


def precise_epoch() -> tuple[float, str]:
    """(UNIX time in seconds, where it was read from). Windows: the system's precise clock, not the 15.6 ms one."""
    if sys.platform == "win32":
        try:
            ticks = ctypes.c_uint64()
            ctypes.windll.kernel32.GetSystemTimePreciseAsFileTime(ctypes.byref(ticks))
            return ticks.value / 1e7 - 11644473600.0, "GetSystemTimePreciseAsFileTime"
        except Exception:
            pass
    return time.time(), "time.time"


def anchor(tries: int = 9) -> dict:
    """One pair (pc_perf_s, epoch_s) read together: of `tries` readings the one that took the shortest."""
    best = None
    for _ in range(tries):
        before = time.perf_counter()
        epoch, source = precise_epoch()
        after = time.perf_counter()
        if best is None or after - before < best["bracket_s"]:
            best = {"pc_perf_s": (before + after) / 2, "epoch_s": epoch, "bracket_s": after - before, "epoch_source": source}
    best["epoch_minus_perf_s"] = best["epoch_s"] - best["pc_perf_s"]
    best["time"] = iso(best["epoch_s"])
    return best


def iso(epoch_s: float) -> str:
    """UNIX time -> local time with the UTC offset, to the millisecond."""
    return datetime.fromtimestamp(epoch_s).astimezone().isoformat(timespec="milliseconds")


# ---------------------------------------------------------------------- lower envelope
def lower_line(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """(x0, value at x0, slope) of the line that lies under every point and is highest at x0 = mean(x): the edge of
    the lower convex hull that spans x0. For arrivals whose delay is never negative it is the line of the smallest
    delay; it is within the local scatter of that smallest delay over the whole stretch."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    x0, ref = float(x.mean()), float(y.min())
    if len(x) < 2 or float(np.ptp(x)) == 0.0:
        return x0, ref, 0.0
    order = np.lexsort((y, x))                           # by x; of equal x the lowest first
    hx: list[float] = []
    hy: list[float] = []
    for a, b in zip((x[order] - x0).tolist(), (y[order] - ref).tolist()):
        if hx and a == hx[-1]:
            continue
        while len(hx) >= 2 and (hx[-1] - hx[-2]) * (b - hy[-2]) - (hy[-1] - hy[-2]) * (a - hx[-2]) <= 0:
            hx.pop()
            hy.pop()
        hx.append(a)
        hy.append(b)
    if len(hx) < 2:
        return x0, ref + hy[0], 0.0
    i = min(max(bisect.bisect_right(hx, 0.0) - 1, 0), len(hx) - 2)
    slope = (hy[i + 1] - hy[i]) / (hx[i + 1] - hx[i])
    return x0, ref + hy[i] - slope * hx[i], slope


def cell_min(x: np.ndarray, y: np.ndarray, cell: float) -> tuple[np.ndarray, np.ndarray]:
    """The lowest point of every `cell` of x, with its own x: all a lower envelope needs, a fraction of the points."""
    if cell <= 0 or len(x) < 2:
        return x, y
    key = np.floor((x - x.min()) / cell).astype(np.int64)
    order = np.lexsort((y, key))
    pick = order[np.r_[True, np.diff(key[order]) != 0]]
    return x[pick], y[pick]


class Envelope:
    """The lower envelope of y over x as a piecewise-linear function: a knot every `knot` (units of x), each one the
    value of `lower_line` of the points within `window` round it, so a slow change of the slope (two crystals that warm
    up) is followed. Up to one window of data it is a single line. Outside the data it runs on along its end lines.
    `residual`: y minus the envelope for every point given, the delay above the smallest one."""

    def __init__(self, x, y, knot: float = KNOT_S, window: float = WINDOW_S, cell: float = CELL_S):
        x, y = np.asarray(x, float), np.asarray(y, float)
        keep = np.isfinite(x) & np.isfinite(y)
        x, y = x[keep], y[keep]
        if not len(x):
            raise ValueError("no point to fit a clock to")
        self.n, self.x_min, self.x_max = len(x), float(x.min()), float(x.max())
        span = self.x_max - self.x_min
        rx, ry = cell_min(x, y, cell)
        if len(x) < 3 or span < MIN_SPAN_S:
            self.kind = f"constant (the smallest value): {len(x)} points over {span:.1f} s are too few for a slope"
            self.xk, self.yk = np.array([self.x_min, self.x_min + 1.0]), np.full(2, float(y.min()))
        elif span <= window:
            x0, value, slope = lower_line(rx, ry)
            self.kind = "one line"
            self.xk = np.array([self.x_min, self.x_max])
            self.yk = value + slope * (self.xk - x0)
        else:
            centres = np.linspace(self.x_min, self.x_max, int(np.ceil(span / knot)) + 1)
            values = np.full(len(centres), np.nan)
            for j, c in enumerate(centres):
                lo = min(max(c - window / 2, self.x_min), self.x_max - window)
                inside = (rx >= lo) & (rx <= lo + window)
                if int(inside.sum()) >= MIN_POINTS:
                    x0, value, slope = lower_line(rx[inside], ry[inside])
                    values[j] = value + slope * (c - x0)
            good = np.isfinite(values)
            if good.sum() >= 2:
                values = np.interp(centres, centres[good], values[good])
                empty = int((~good).sum())
                self.kind = f"{len(centres)} knots" + (f", {empty} of them from their neighbours (too few points there)" if empty else "")
            else:
                values = np.full(len(centres), float(y.min()))
                self.kind = "constant (the smallest value): no window with enough points"
            self.xk, self.yk = centres, values
        self.residual = y - self(x)

    def __call__(self, x):
        x = np.asarray(x, float)
        xk, yk = self.xk, self.yk
        out = np.interp(x, xk, yk)
        first, last = (yk[1] - yk[0]) / (xk[1] - xk[0]), (yk[-1] - yk[-2]) / (xk[-1] - xk[-2])
        out = np.where(x < xk[0], yk[0] + first * (x - xk[0]), out)
        return np.where(x > xk[-1], yk[-1] + last * (x - xk[-1]), out)

    def forward(self, x):
        """x on the device's clock -> the PC clock (x + envelope)."""
        return np.asarray(x, float) + self(x)

    def inverse(self, t):
        """The PC clock -> x on the device's clock."""
        t = np.asarray(t, float)
        xk, tk = self.xk, self.xk + self.yk
        out = np.interp(t, tk, xk)
        first, last = (xk[1] - xk[0]) / (tk[1] - tk[0]), (xk[-1] - xk[-2]) / (tk[-1] - tk[-2])
        out = np.where(t < tk[0], xk[0] + first * (t - tk[0]), out)
        return np.where(t > tk[-1], xk[-1] + last * (t - tk[-1]), out)

    @property
    def drift_ppm(self) -> float:
        """How much faster (+) the PC clock runs than the device's, over the whole stretch, parts per million."""
        return float(1e6 * (self.yk[-1] - self.yk[0]) / (self.xk[-1] - self.xk[0]))

    def delay(self, scale: float = 1e3, digits: int = 3) -> dict:
        """The delays above the envelope: median, 90 %, 99 % and largest (scale 1e3: milliseconds), and how many points."""
        r = self.residual * scale
        return {"points": self.n, "median": round(float(np.median(r)), digits), "p90": round(float(np.percentile(r, 90)), digits),
                "p99": round(float(np.percentile(r, 99)), digits), "max": round(float(r.max()), digits),
                "lowest": round(float(r.min()), digits)}


# ---------------------------------------------------------------------- radar frames
class FrameClock:
    """Radar frame number <-> PC clock, from the arrivals of frame_clock.csv."""

    def __init__(self, frames, arrival, period_s: float):
        self.period_s = float(period_s)
        self.frames = np.asarray(frames, np.int64)
        x = self.frames * self.period_s
        self.env = Envelope(x, np.asarray(arrival, float) - x)

    @classmethod
    def load(cls, folder: Path, period_s: float) -> "FrameClock | None":
        path = Path(folder) / FRAME_CLOCK_FILE
        if not path.exists():
            return None
        table = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
        return cls(table[:, 0], table[:, 1], period_s) if len(table) else None

    def time_of(self, frame):
        """PC clock of the first packet of a frame (the start of its first chirp plus a fraction of a millisecond)."""
        x = np.asarray(frame, float) * self.period_s
        return x + self.env(x)

    def frame_at(self, pc_perf_s):
        """The frame number, with its fraction, that the radar was at."""
        return self.env.inverse(pc_perf_s) / self.period_s

    def summary(self, anchored: dict | None = None) -> dict:
        first, last = int(self.frames.min()), int(self.frames.max())
        t0, t_first, t_last = (float(v) for v in self.time_of([0, first, last]))
        fitted = (t_last - t_first) / (last - first) if last > first else self.period_s
        out = {"frames_stamped": int(len(self.frames)), "first_frame": first, "last_frame": last,
               "frame0_pc_perf_s": round(t0, 6), "period_cfg_s": self.period_s, "period_on_pc_clock_s": round(fitted, 12),
               "radar_minus_pc_ppm": round(1e6 * (self.period_s / fitted - 1), 2), "fit": self.env.kind,
               "delay_above_smallest_us": self.env.delay(1e6, 1)}
        if anchored:
            out["frame0_epoch_s"] = round(t0 + anchored["epoch_minus_perf_s"], 6)
            out["frame0_time"] = iso(out["frame0_epoch_s"])
        return out


class FrameClockLog:
    """Writes frame_clock.csv while a recording runs: frame, pc_perf_s, missing_bytes; a row for every frame that
    arrived with a clock. Flushed every second. `close` returns what meta.json says of it."""

    def __init__(self, folder: Path):
        self.path = Path(folder) / FRAME_CLOCK_FILE
        self.anchor = anchor()
        self.frames: list[int] = []
        self.arrivals: list[float] = []
        self._file = self.path.open("w", encoding="ascii", newline="\n")
        self._file.write("frame,pc_perf_s,missing_bytes\n")
        self._flushed = 0.0

    def add(self, index: int, arrival: float, missing: int = 0) -> None:
        if not arrival > 0.0:                            # a frame from a file or a test double carries no clock
            return
        self._file.write(f"{index},{arrival:.6f},{missing}\n")
        self.frames.append(index)
        self.arrivals.append(arrival)
        if arrival - self._flushed >= 1.0:
            self._file.flush()
            self._flushed = arrival

    def close(self, period_s: float | None = None) -> dict:
        if not self._file.closed:
            self._file.close()
        if not self.frames:                              # nothing to say: leave no empty table
            self.path.unlink(missing_ok=True)
            return {"file": None, "why": "no frame carried an arrival time (frames from a file, not from the radar)"}
        out = {"file": FRAME_CLOCK_FILE, "pc_perf_s": PC_CLOCK + "; the first UDP packet holding bytes of the frame",
               "epoch_s": "pc_perf_s + anchor.epoch_minus_perf_s", "anchor": self.anchor}
        if period_s:
            try:
                out.update(FrameClock(self.frames, self.arrivals, period_s).summary(self.anchor))
            except Exception as exc:                     # the table is on disk; a fit that fails must not stop meta.json
                out["fit_error"] = f"{type(exc).__name__}: {exc}"
        return out
