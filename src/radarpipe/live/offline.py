"""Run the live engine over a recording in data time (no threads, no clock): the same code path
as the live view, reproducible, for bench verification and tests."""
from __future__ import annotations

import queue

import numpy as np

from radarpipe.io.recording import ADC_FILE, Recording
from radarpipe.live.engine import LiveEngine, LiveParams
from radarpipe.live.stream import Frame
from radarpipe.dsp import vitals


class _NoSource:
    def __init__(self, config, label: str):
        self.config, self.queue, self.label = config, queue.Queue(), label


def track_raw(config, raw: bytes, params: LiveParams | None = None, every: int = 20, label: str = "offline"):
    """Feed raw frame bytes through ingestion + tracking, one update per `every` frames.
    Returns (engine, [(data time s, tracking result dict), ...])."""
    engine = LiveEngine(_NoSource(config, label), params, log=lambda _: None)
    bpf = config.bytes_per_frame
    n = len(raw) // bpf
    out = []
    for k in range(0, n, every):
        engine._ingest([Frame(i, raw[i * bpf:(i + 1) * bpf], 0) for i in range(k, min(n, k + every))])
        now = engine.count / config.frame_rate_hz
        out.append((now, engine.track(now)))
    return engine, out


def track_recording(recording: Recording, params: LiveParams | None = None, every: int = 20):
    return track_raw(recording.config, (recording.path / ADC_FILE).read_bytes(), params, every, recording.path.name)


def summarise(recording: Recording, settle_s: float = 3.0) -> dict:
    """What the live view would report for this recording, reduced to numbers a bench protocol
    can be checked against: presence share, median distance / direction / movement of the main
    person after `settle_s`, and breathing / heart rate from the whole recording."""
    engine, results = track_recording(recording)
    later = [r for t, r in results if t >= settle_s]
    people = [r["person"] for r in later if r["person"] is not None]
    out = {"updates": len(later), "presence_share": len(people) / max(len(later), 1),
           "extra_people_share": float(np.mean([len(r["people"]) > 1 for r in later])) if later else 0.0}
    if not people:
        return out
    out.update({"nearest_m": float(np.median([p.nearest_m for p in people])),
                "range_m": float(np.median([p.range_m for p in people])),
                "azimuth_deg": float(np.median([p.azimuth_deg for p in people])),
                "elevation_deg": float(np.median([p.elevation_deg for p in people])),
                "motion_mm_s": float(np.median([p.motion_mm_s for p in people])),
                "motion_level": max((p.motion_level for p in people), key=[p.motion_level for p in people].count)})
    n = int(min(engine.count, engine.capacity))
    if n >= 8 * engine.fs:
        from radarpipe.dsp import slowtime
        disp = slowtime.site_signal(engine.recent(n, people[-1].bin), engine.cfg.wavelength_m)[3]
        from radarpipe.dsp import heart_rate
        lo, hi = heart_rate.body_bins(people[-1].bin, engine.bins)
        heart = heart_rate.estimate(engine.recent(n, slice(lo, hi)), engine.fs, engine.cfg.wavelength_m)
        out.update({"breath_bpm": vitals.breathing_and_heart(disp, engine.fs).breath.bpm, "heart_bpm": heart.bpm})
    return out
