"""Readings and their average, the way a home upper-arm monitor reports blood pressure.

An oscillometric monitor does not show a running value. One measurement takes about half a
minute of a still arm and yields ONE reading; movement during it gives an error and the
measurement starts again. The average such monitors display is the mean of up to the last three
readings taken within ten minutes (the "average of 3 within 10 min" function of Omron monitors;
clinical guidance likewise averages two or three readings about a minute apart).

The radar model gives an estimate every few seconds. Here those estimates are grouped the same
way: a reading is the mean of the estimates of READING_S seconds of uninterrupted valid
conditions, and the average is the mean of up to AVERAGE_COUNT readings no older than
AVERAGE_WITHIN_S. Times are data time in seconds.
"""
from __future__ import annotations

from dataclasses import dataclass

READING_S = 30.0
AVERAGE_COUNT = 3
AVERAGE_WITHIN_S = 600.0


@dataclass(frozen=True)
class Reading:
    time_s: float              # end of the measurement
    sbp: float
    dbp: float
    estimates: int             # model estimates it is the mean of


class Readings:
    def __init__(self, reading_s: float = READING_S, count: int = AVERAGE_COUNT, within_s: float = AVERAGE_WITHIN_S):
        self.reading_s, self.count, self.within_s = reading_s, count, within_s
        self._current: list[tuple[float, float, float]] = []      # (time, sbp, dbp) of the running measurement
        self._started: float | None = None
        self.completed: list[Reading] = []

    def add(self, time_s: float, sbp: float, dbp: float) -> Reading | None:
        """One model estimate under valid conditions. Returns the reading it completes, if any."""
        if self._started is None:
            self._started = time_s
        self._current.append((time_s, sbp, dbp))
        if time_s - self._started < self.reading_s:
            return None
        n = len(self._current)
        reading = Reading(time_s, sum(e[1] for e in self._current) / n, sum(e[2] for e in self._current) / n, n)
        self.completed = (self.completed + [reading])[-self.count:]
        self._current, self._started = [], None
        return reading

    def interrupt(self) -> None:
        """Conditions became invalid (movement, wrong site, data loss): the running measurement
        is discarded, as a monitor aborts on arm movement. Completed readings stay."""
        self._current, self._started = [], None

    def progress_s(self, time_s: float) -> float:
        """Seconds of the running measurement so far (0 when none is running)."""
        return 0.0 if self._started is None else time_s - self._started

    def average(self, time_s: float) -> Reading | None:
        """Mean of the completed readings no older than `within_s` (None without one);
        `estimates` holds the number of readings averaged."""
        recent = [r for r in self.completed if time_s - r.time_s <= self.within_s]
        if not recent:
            return None
        return Reading(recent[-1].time_s, sum(r.sbp for r in recent) / len(recent),
                       sum(r.dbp for r in recent) / len(recent), len(recent))
