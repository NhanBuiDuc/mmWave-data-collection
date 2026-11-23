"""Polar H10 heart rate + the radar's frame clock -> the H10's heart rate on the radar's time axis.

Everything here comes from the BELT. Nothing here is a heart rate measured by the radar: files live in <recording>/h10
and every value of the belt is named h10_... so that the two can never be taken for one another.

    <recording>/frame_clock.csv     radar: frame, pc_perf_s of its first packet (radarpipe.timebase)
    <recording>/h10/raw.csv         every Heart Rate packet as it came: pc_perf_s, epoch_s, source (hr), hex
    <recording>/h10/events.csv      connect, disconnect, contact, battery ...
    <recording>/h10/capture.json    the anchor pc_perf_s <-> epoch_s, the device, from when to when packets were kept
  made from these by `build` (and made again at any time by `radarpipe h10 sync <recording>`; raw.csv is never changed):
    <recording>/h10/hr.csv          one row per Heart Rate packet: when it ARRIVED (PC clock, UNIX time, radar frame),
                                    h10_hr_bpm, h10_contact, the RR intervals it carries (h10_rr_ms), and a mark where
                                    packets before it are missing
    <recording>/h10/sync.json       the radar's frame clock, what arrived, what is missing and where, and the H10 heart
                                    rate of every 10 s of the recording

Clocks
    pc_perf_s    time.perf_counter() of the recording PC: both devices are stamped with it when their packets arrive
    epoch_s      UNIX time = pc_perf_s + the anchor's epoch_minus_perf_s (one anchor per recording)
    radar_frame  the radar frame number, with its fraction, at that instant; frame k itself is at k
    radar_t_s    radar_frame x the frame period of the cfg: seconds from the start of radar frame 0
A Heart Rate packet carries no time of its own: its time is its arrival. The belt sends one about every second while
its electrodes touch; with dry electrodes it sends nothing. Whatever arrives is kept, whenever it arrives. Nothing is
counted from the number of packets received, so a missing packet or a dropped link leaves a hole (marked) and moves
nothing else. A radar frame that never came has no row in frame_clock.csv and still has a time.

What the arrival time does not say: the belt reports a beat late. Measured on this belt (H10 1CC77038, firmware 5.0.0)
with its own ECG on 2026-09-07 (H10Polar/data and data2, 41 and 125 beats): the packet that carries the RR interval of
a beat arrived 1.5 to 3.0 s after the beat (median 2.2 and 2.3 s). REPORT_DELAY_S is that median; the H10 heart rate of
a window is given both from the packets that arrived inside it and with this delay taken off.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from radarpipe import __version__
from radarpipe.h10.protocol import parse_hr
from radarpipe.timebase import PC_CLOCK, FrameClock, iso

H10_DIR = "h10"
RAW_FILE, EVENTS_FILE, CAPTURE_FILE = "raw.csv", "events.csv", "capture.json"
HR_FILE, SYNC_FILE = "hr.csv", "sync.json"
RAW_COLUMNS = ("pc_perf_s", "epoch_s", "source", "hex")
EVENT_COLUMNS = ("pc_perf_s", "epoch_s", "time", "event", "detail")
HR_COLUMNS = ("packet", "pc_perf_s", "epoch_s", "time", "radar_frame", "radar_t_s", "in_recording", "h10_hr_bpm",
              "h10_contact", "h10_rr_ms", "missing_before_s")

HR_PACKET_GAP_S = 1.6        # Heart Rate packets come about once a second: further apart, at least one is missing
REPORT_DELAY_S = 2.3         # a beat is in the packet that arrives this long after it (median; see the module text)
REPORT_DELAY_MEASURED = ("H10 1CC77038 with its own ECG, 2026-09-07 (H10Polar/data, data2): Heart Rate packet arrival minus "
                         "beat = 1.76 .. 2.97 s (median 2.35 s, 41 beats) and 1.49 .. 2.87 s (median 2.23 s, 125 beats). "
                         "Not measured at other heart rates (these: 72 and 79 /min).")
HR_WINDOW_S = 10.0
MIN_INTERVALS = 3            # a window's heart rate from RR intervals needs at least this many
DROP_EVENTS = ("disconnect", "stale")


# ---------------------------------------------------------------------- reading
def read_raw(path: Path) -> list[tuple[float, str, bytes]]:
    """raw.csv -> [(pc_perf_s, source, bytes)], in the order of arrival. A row cut off by a killed program is left out."""
    out = []
    with Path(path).open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            try:
                out.append((float(row["pc_perf_s"]), row["source"], bytes.fromhex(row["hex"])))
            except (KeyError, TypeError, ValueError):
                continue
    return out


def _json(path: Path) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def decode(packets) -> tuple[list, int]:
    """Heart Rate packets -> ([(pc_perf_s, bpm, contact, [rr_ms])], how many could not be read)."""
    out, bad = [], 0
    for perf, source, data in packets:
        if source != "hr":
            continue
        try:
            bpm, contact, rr = parse_hr(data)
        except Exception:
            bad += 1
            continue
        out.append((perf, bpm, contact, rr))
    return out, bad


def missing_stretches(arrival: np.ndarray, start: float, stop: float) -> list[tuple[float, float]]:
    """Where between `start` and `stop` no Heart Rate packet says anything: every pause between two packets longer than
    HR_PACKET_GAP_S, and the time before the first / after the last packet when it is longer than that, cut to
    [start, stop]."""
    if stop <= start:
        return []
    before, after = arrival[arrival < start], arrival[arrival > stop]
    # a packet shortly before the start (after the stop) still covers the first (last) second; with none there, nothing does
    edges = np.r_[max(float(before[-1]) if len(before) else -np.inf, start - HR_PACKET_GAP_S),
                  arrival[(arrival >= start) & (arrival <= stop)],
                  min(float(after[0]) if len(after) else np.inf, stop + HR_PACKET_GAP_S)]
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        if b - a > HR_PACKET_GAP_S:
            lo, hi = max(float(a), start), min(float(b), stop)
            if hi > lo:
                out.append((lo, hi))
    return out


# ---------------------------------------------------------------------- build
def build(folder: Path, log=None) -> dict:
    """Make hr.csv and sync.json of `<folder>/h10` again from raw.csv and the radar's frame_clock.csv; returns sync.json."""
    folder = Path(folder)
    h10 = folder / H10_DIR
    say = log or (lambda text: None)
    packets = read_raw(h10 / RAW_FILE)
    capture = _json(h10 / CAPTURE_FILE)
    shift = (capture.get("anchor") or {}).get("epoch_minus_perf_s")
    if shift is None:                                    # no capture.json (a killed program): the two columns of raw.csv
        with (h10 / RAW_FILE).open(encoding="utf-8", newline="") as f:
            first = next(csv.DictReader(f), None)
        shift = float(first["epoch_s"]) - float(first["pc_perf_s"]) if first else 0.0
    epoch = lambda t: t + shift
    hr, bad = decode(packets)
    arrival = np.array([p[0] for p in hr], float)
    out = {"software": f"radarpipe {__version__} h10.sync", "recording": folder.name,
           "source": "Polar H10 belt, Heart Rate Measurement packets. No value in this file was measured by the radar.",
           "clocks": {"pc_perf_s": PC_CLOCK + "; a Heart Rate packet's time is its ARRIVAL",
                      "epoch_s": f"pc_perf_s + {shift:.6f} (one anchor: capture.json)",
                      "radar_frame": "radar frame number with its fraction; frame k is at k (frame_clock.csv, first packet of the frame)",
                      "radar_t_s": "radar_frame x frame period of the cfg"},
           "report_delay": {"seconds": REPORT_DELAY_S, "what": "a beat is in the Heart Rate packet that arrives about this long after it",
                            "measured": REPORT_DELAY_MEASURED},
           "capture": capture,
           "packets": {"hr": len(hr), "undecodable": bad, "rr_intervals": sum(len(p[3]) for p in hr),
                       "interval_median_s": round(float(np.median(np.diff(arrival))), 3) if len(hr) > 1 else None}}

    # ---- the radar's frame clock
    radar, period = None, None
    try:
        from radarpipe.config import RadarConfig
        from radarpipe.io.recording import CFG_FILE
        period = 1.0 / RadarConfig.from_file(folder / CFG_FILE).frame_rate_hz
        radar = FrameClock.load(folder, period)
    except (OSError, ValueError):
        pass
    if radar is not None:
        first, last = int(radar.frames.min()), int(radar.frames.max())
        span = (float(radar.time_of(first)), float(radar.time_of(last)))
        out["radar"] = {**radar.summary({"epoch_minus_perf_s": shift}),
                        "frames_without_a_stamp": last - first + 1 - int(len(np.unique(radar.frames)))}
        frames = radar.frame_at(arrival) if len(hr) else np.zeros(0)
    else:
        span = (float(arrival[0]), float(arrival[-1])) if len(hr) else None
        out["radar"] = None
        frames = np.full(len(hr), np.nan)
    inside = (arrival >= span[0]) & (arrival <= span[1]) if span else np.zeros(0, bool)

    # ---- hr.csv
    number = lambda v, digits: "" if not np.isfinite(v) else f"{v:.{digits}f}"
    with (h10 / HR_FILE).open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(HR_COLUMNS)
        for k, (perf, bpm, contact, rr) in enumerate(hr):
            pause = perf - hr[k - 1][0] if k else 0.0
            w.writerow((k, f"{perf:.6f}", f"{epoch(perf):.6f}", iso(epoch(perf)), number(frames[k], 2),
                        number(frames[k] * period, 4) if period else "", int(inside[k]), bpm, contact,
                        " ".join(f"{v:.1f}" for v in rr), f"{pause:.3f}" if pause > HR_PACKET_GAP_S else ""))
    if span is None:
        out.update({"recording_span": None, "h10_hr": None, "facts": {"h10_packets_in_the_recording": False}})
        (h10 / SYNC_FILE).write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
        say(describe(out))
        return out

    # ---- the recording: what is there, what is missing
    seconds = span[1] - span[0]
    holes = missing_stretches(arrival, *span)
    lost = float(sum(b - a for a, b in holes))
    radar_t = (lambda t: round(float(radar.frame_at(t)) * period, 3)) if radar is not None else (lambda t: None)
    events = []
    if (h10 / EVENTS_FILE).exists():
        with (h10 / EVENTS_FILE).open(encoding="utf-8", newline="") as f:
            events = [r for r in csv.DictReader(f) if r.get("pc_perf_s")]
    drops = [{"pc_perf_s": float(e["pc_perf_s"]), "radar_t_s": radar_t(float(e["pc_perf_s"])), "event": e["event"],
              "detail": e.get("detail", "")} for e in events if e["event"] in DROP_EVENTS and span[0] <= float(e["pc_perf_s"]) <= span[1]]
    bpm = np.array([p[1] for p in hr], float)
    no_contact = int(sum(1 for k, p in enumerate(hr) if inside[k] and p[2] == "no"))
    out["recording_span"] = {
        "from_pc_perf_s": round(span[0], 6), "to_pc_perf_s": round(span[1], 6), "seconds": round(seconds, 3),
        "from_time": iso(epoch(span[0])), "to_time": iso(epoch(span[1])),
        "h10_packets": int(inside.sum()), "h10_rr_intervals": int(sum(len(p[3]) for k, p in enumerate(hr) if inside[k])),
        "h10_hr_bpm": {"min": float(bpm[inside].min()), "mean": round(float(bpm[inside].mean()), 2), "max": float(bpm[inside].max())}
        if inside.any() else None,
        "seconds_without_packets": round(lost, 3),
        "seconds_with_packets_percent": round(100 * (1 - lost / seconds), 2) if seconds > 0 else None,
        "missing_stretches": [{"from_pc_perf_s": round(a, 6), "to_pc_perf_s": round(b, 6), "seconds": round(b - a, 3),
                               "from_radar_t_s": radar_t(a), "to_radar_t_s": radar_t(b)} for a, b in holes],
        "link_drops": drops, "packets_without_contact": no_contact}

    # ---- the H10 heart rate, window by window
    def window(lo: float, hi: float, delay: float) -> dict:
        a, b = span[0] + lo + delay, span[0] + hi + delay
        pick = (arrival > a) & (arrival <= b)
        rr = [v for k in np.flatnonzero(pick) for v in hr[k][3]]
        return {"packets": int(pick.sum()), "rr_intervals": len(rr),
                "h10_hr_bpm_from_rr": round(60000.0 / float(np.mean(rr)), 2) if len(rr) >= MIN_INTERVALS else None,
                "h10_hr_bpm_belt": round(float(bpm[pick].mean()), 2) if pick.any() else None,
                "complete": not missing_stretches(arrival, a, b)}

    windows = []
    for k in range(int(np.ceil(seconds / HR_WINDOW_S))) if seconds > 0 else []:
        lo, hi = k * HR_WINDOW_S, min((k + 1) * HR_WINDOW_S, seconds)
        if hi - lo >= 1.0:
            windows.append({"from_s": lo, "to_s": round(hi, 3), "delay_removed": window(lo, hi, REPORT_DELAY_S),
                            "by_arrival": window(lo, hi, 0.0)})
    valued = sum(1 for w in windows if w["delay_removed"]["h10_hr_bpm_from_rr"] is not None)
    whole = sum(1 for w in windows if w["delay_removed"]["complete"])
    out["h10_hr"] = {
        "window_s": HR_WINDOW_S, "time_zero": "the first radar frame of the recording" if radar is not None else "the first Heart Rate packet",
        "h10_hr_bpm_from_rr": f"60000 / mean of the RR intervals (ms) carried by the packets of the window; none with fewer than {MIN_INTERVALS}",
        "h10_hr_bpm_belt": "mean of the heart rate values the belt itself sent in those packets (its own running average)",
        "delay_removed": f"the packets that arrived {REPORT_DELAY_S:g} s after the window: the beats that happened inside it",
        "by_arrival": "the packets that arrived inside the window: the beats of about 2 s earlier",
        "complete": "no missing stretch of packets touches the window",
        "windows_total": len(windows), "windows_with_a_value": valued, "windows_complete": whole, "windows": windows}
    out["facts"] = {"h10_packets_in_the_recording": bool(inside.any()), "radar_frame_clock": radar is not None,
                    "no_missing_stretch": not holes, "no_link_drop": not drops, "electrode_contact_in_every_packet": no_contact == 0}
    (h10 / SYNC_FILE).write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    say(describe(out))
    return out


def describe(sync: dict) -> str:
    """One line for the window of a recording program."""
    if sync.get("error"):
        return f"H10 belt: {sync['error']}"
    span = sync.get("recording_span")
    if not span or not span.get("h10_packets"):
        return "H10 belt: no Heart Rate packet arrived during the recording"
    hr, windows = span["h10_hr_bpm"], sync["h10_hr"]
    return (f"H10 belt: {span['h10_packets']} heart rate packets in the recording (packets during "
            f"{span['seconds_with_packets_percent']:.1f} % of {span['seconds']:.1f} s), H10 HR {hr['min']:.0f}-{hr['max']:.0f} "
            f"(mean {hr['mean']:.1f}), {len(span['missing_stretches'])} stretch(es) without packets, {len(span['link_drops'])} link drop(s); "
            f"H10 heart rate for {windows['windows_with_a_value']} of {windows['windows_total']} windows of {windows['window_s']:g} s"
            + ("" if sync.get("radar") else "; no radar frame clock"))


def check_lines(check: dict, window: bool = True) -> list[str]:
    """What `H10Service.check` found, as lines for a recording window (`window`) or a terminal."""
    if not check["packets"]:
        why = ("Bluetooth is off on this PC: turn it on (Windows: Settings > Bluetooth & devices)" if check["state"] == "bluetooth-off"
               else "The belt must be worn and its electrodes wet")
        return [f"H10 check: no Heart Rate packet in the last {check['seconds']:g} s (link: {check['state']}). {why}; "
                "the link keeps trying and every packet that comes is kept."]
    gap = check["interval_s"]
    lines = [f"H10 check: {check['packets']} Heart Rate packets in {check['seconds']:g} s"
             + (f", one every {gap['median']:.2f} s ({gap['min']:.2f}-{gap['max']:.2f}), {check['pauses_longer_than_gap']} pause(s) "
                f"longer than {HR_PACKET_GAP_S} s" if gap else "")
             + f"; H10 HR {check['h10_hr_bpm']['min']:.0f}-{check['h10_hr_bpm']['max']:.0f}, contact {'/'.join(check['contact'])}, "
             f"{check['rr_intervals']} RR intervals; newest packet {check['newest_packet_age_s']:.1f} s ago",
             f"  clock: every packet is stamped on arrival with the PC clock (perf_counter); UNIX time read from "
             f"{check['anchor']['epoch_source']} within {check['anchor']['bracket_s'] * 1e6:.0f} us"]
    radar = check.get("radar")
    if radar:
        lines.append(f"  radar: frames are stamped with the same clock; the newest H10 packet arrived at radar frame "
                     f"{radar['frame_of_newest_packet']:.1f} (t = {radar['t_s_of_newest_packet']:.3f} s); frame clock from "
                     f"{radar['frames_stamped']} frames, delay above the smallest: median {radar['delay_above_smallest_us']['median']:.0f} us")
    elif window:
        lines.append("  radar: not running now, so no radar frame to compare with. Press 'Align' or 'Start', then the H10 button "
                     "again: the check then also says on which radar frame the belt's packets arrive")
    else:
        lines.append("  radar: not part of this check (the button 'Connect + check H10' of the Data Recorder checks both)")
    return lines
