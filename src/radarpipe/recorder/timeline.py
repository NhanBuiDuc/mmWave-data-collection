"""A recorded session on one time axis, for the review program (`radarpipe review`): what the radar,
the Omron and the Polar H10 say, each placed at the time it belongs to.

Time axis: seconds from radar frame 0 (frame / frame rate), as every table of the session uses.
    Omron        START = first Space (frame_start), numbers = second Space (frame_end). The reading
                 belongs to the middle of the measurement: numbers - max(Space-to-Space, OMRON_S) / 2,
                 the rule of train_RF-BP/make_labels.py (a shorter Space-to-Space means the first
                 Space came late). The delay to the radar segment after it (record_start - numbers)
                 and from the segment before it (START - record_end) are listed.
    radar        heart and breathing rate of RATE_WINDOW_S windows every RATE_STEP_S, placed at the
                 middle of the last 10 s of the window (the heart rate is the median of those 10 s,
                 dsp.heart_rate.estimate; with HR_CHAIN "SCG" scg.WINDOW_S windows every SCG_STEP_S, placed at
                 their middle: dsp.scg's rate is that of the whole window, nan where the window fails
                 dsp.scg's quality gate); none (nan) for a window that lost
                 more than LOSS_LIMIT of its frames, as the Recorder shows no rates then; the chest displacement
                 of the whole session.
    Polar H10    h10/hr.csv: radar_t_s of the packet's arrival minus h10.sync.REPORT_DELAY_S (the belt
                 reports a beat about 2.3 s late). The belt's heart rate, never the radar's.

The radar part reads all of adc_data.bin once (chunks of CHUNK frames) and keeps only the range bins
of the chest gate; the result is kept in <session>/derived/review/timeline.npz and used again while
adc_data.bin and this code are unchanged. No Qt here. No blood pressure is estimated: SBP / DBP are
the Omron's.
"""
from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import numpy as np

from radarpipe.dsp import angle, heart_rate, scg, slowtime, vitals
from radarpipe.dsp.spectral import range_fft, split_tx
from radarpipe.h10.sync import H10_DIR, HR_FILE, REPORT_DELAY_S
from radarpipe.recorder.plan import CUFF_GUARD_S, RADAR
from radarpipe.recorder.process import GATE_M, LOSS_LIMIT

OMRON_S = 40.0                      # train_RF-BP/make_labels.py CUFF_S: one Omron measurement
CHUNK = 1000                        # frames decoded at a time (base_line / v2: 100 MB of complex samples)
RATE_WINDOW_S, RATE_STEP_S, RATE_REPORT_S = 20.0, 5.0, 10.0
SHOW_FS = 20.0                      # the displacement is shown at this rate (block means)
DISP_BLOCK_S = 10.0                 # the displacement is demodulated in pieces this long (each its own circle fit)
# heart-rate estimator of the curve: "E0" (chest bin +- 1, 8-s STFT, as the Recorder showed it) or "SP1" / "SP4" / "SP5"
# (results/spbench/FINDINGS.md). Against a Polar H10 on the five 5-min sessions (mean error, Farchan left out):
# E0 4.20, SP1 3.09, SP4 2.74 /min; both better on 5 / 5 sessions (results/spbench/run_review_hr.py). "SCG": the
# beat-to-beat rate of dsp.scg (~2 s per window: ~40 s for a 5-min session, kept in the cache like the others).
HR_CHAIN = "E0"
SCG_STEP_S = 15.0
CACHE = Path("derived") / "review" / "timeline.npz"


def reading_time(row: dict) -> float:
    """Seconds from frame 0 that an Omron reading belongs to: the middle of its measurement."""
    start, end = float(row["t_start_s"]), float(row["t_end_s"])
    return end - max(end - start, OMRON_S) / 2


def _events(session, kind: str) -> list[int]:
    return [int(e["frame"]) for e in session.events if e["type"] == kind]


def omron_rows(session) -> list[dict]:
    """One row per Omron measurement that was not given up (rows of bp_readings.csv), with its times and
    the delays to the radar segment after it and from the one before it (None when none is next to it)."""
    fps = session.config.frame_rate_hz
    starts, ends, cuffs = _events(session, "record_start"), _events(session, "record_end"), _events(session, "cuff_start")
    out = []
    for row in session.readings:
        if row.get("note") == "failed":
            continue
        f0, f1 = int(row["frame_start"]), int(row["frame_end"])
        nxt = [s for s in starts if s >= f1 and not any(f1 < c < s for c in cuffs)]
        prev = [e for e in ends if e <= f0 and not any(e < c < f0 for c in cuffs)]
        typed = row["sbp"] not in ("", None)
        out.append({**row, "start_s": f0 / fps, "numbers_s": f1 / fps, "reading_s": reading_time(row),
                    "omron_s": (f1 - f0) / fps, "typed": typed,
                    "to_radar_s": (nxt[0] - f1) / fps if nxt else None,
                    "from_radar_s": (f0 - prev[-1]) / fps if prev else None})
    return out


def radar_rows(session) -> list[dict]:
    """The radar steps recorded to their end (steps.csv), with their QC verdict when there is one."""
    fps, qc = session.config.frame_rate_hz, {row.get("step"): row for row in session.qc}
    out = []
    for row in session.steps:
        if row["type"] == RADAR and row["status"] in ("done", "repeated"):
            check = qc.get(row["step"], {})
            verdict = {1: "PASS", 0: "FAIL"}.get(check.get("qc_pass"), "")
            out.append({**row, "start_s": row["frame_start"] / fps, "end_s": row["frame_end"] / fps,
                        "seconds": (row["frame_end"] - row["frame_start"]) / fps, "qc": verdict,
                        "qc_reasons": check.get("reasons", "")})
    return out


def h10_series(folder: Path) -> tuple[np.ndarray, np.ndarray]:
    """(seconds from radar frame 0 of the beat, h10_hr_bpm) of the belt's packets inside the recording,
    the report delay taken off; empty without h10/hr.csv or without a radar frame clock."""
    path = Path(folder) / H10_DIR / HR_FILE
    t, hr = [], []
    if path.exists():
        with path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("radar_t_s") and row.get("h10_hr_bpm"):
                    t.append(float(row["radar_t_s"]) - REPORT_DELAY_S)
                    hr.append(float(row["h10_hr_bpm"]))
    return np.array(t, float), np.array(hr, float)


def _code() -> str:
    digest = hashlib.sha256()
    for name in ("recorder/timeline.py", "dsp/heart_rate.py", "dsp/slowtime.py", "dsp/vitals.py", "dsp/spectral.py",
                 "dsp/angle.py") + (("dsp/scg.py", "dsp/filters.py") if HR_CHAIN == "SCG" else ()):
        digest.update((Path(__file__).resolve().parents[1] / name).read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()[:16]


def _key(session) -> str:
    adc = session.recording.path / "adc_data.bin"
    stat = adc.stat()
    return f"{stat.st_size}:{stat.st_mtime_ns}:{_code()}:{HR_CHAIN}"


def chest_channels(session, gate_m=GATE_M, progress=None) -> tuple[np.ndarray, int, np.ndarray]:
    """([frame, 12 virtual channels, bin] of the bins of the chest gate and one more on either side
    (scg.SPREAD more with the SCG chain), the range bin of index 0, which frames never came). A frame
    that never came (all zeros) repeats the frame before it."""
    cfg = session.config
    lo, hi = cfg.bin_gate(*gate_m)
    pad = scg.SPREAD if HR_CHAIN == "SCG" else 1
    keep = slice(max(1, lo - pad), min(cfg.num_range_bins, hi + 1 + pad))
    n = session.num_frames
    out = np.zeros((n, len(cfg.tx_order) * cfg.num_rx, keep.stop - keep.start), np.complex64)
    for start in range(0, n, CHUNK):
        stop = min(n, start + CHUNK)
        adc = session.adc(start, stop)
        x = range_fft(split_tx(adc, cfg.chirps_per_loop).mean(axis=1), cfg.num_range_bins)[..., keep]
        out[start:stop] = x.reshape(stop - start, -1, x.shape[-1])
        if progress is not None:
            progress(0.7 * stop / n)
    lost = ~out.reshape(n, -1).any(axis=1)
    empty = np.flatnonzero(lost)
    for k in empty[empty > 0]:
        out[k] = out[k - 1]
    return out, keep.start, lost


def _heart(win: np.ndarray, b: int, cfg):
    """dsp.heart_rate.estimate of one window with the HR_CHAIN estimator (chest bin b of the window's bins)."""
    fs, wavelength = cfg.frame_rate_hz, cfg.wavelength_m
    if HR_CHAIN == "SCG":
        beams = angle.beam_weights(cfg.tx_order, cfg.rx_channels, heart_rate.SP4_DIRECTIONS)
        beats = scg.heart_beats(win[:, :, max(0, b - scg.SPREAD):b + scg.SPREAD + 1], fs, wavelength, beams)
        return beats if beats.ok else None                    # as the Recorder: only windows that pass the gate
    if HR_CHAIN == "E0":
        return heart_rate.estimate(win[:, :, b - 1:b + 2], fs, wavelength, report_s=RATE_REPORT_S,
                                   band=heart_rate.RESTING_BAND_HZ)
    sp = heart_rate.sp1_spread(cfg.range_resolution_m)
    body = win[:, :, max(0, b - sp):b + sp + 1]
    extra = None
    if HR_CHAIN in ("SP4", "SP5"):
        beams = angle.beam_weights(cfg.tx_order, cfg.rx_channels, heart_rate.SP4_DIRECTIONS)
        extra = np.einsum("fcb,cd->fdb", body, beams)
    return heart_rate.estimate(body, fs, wavelength, report_s=RATE_REPORT_S, band=heart_rate.RESTING_BAND_HZ,
                               stft_s=heart_rate.SP1_STFT_S, extra=extra, accel=HR_CHAIN == "SP5")


def compute(session, progress=None, use_cache: bool = True) -> dict:
    """The radar's part of the timeline (see the module text). `progress(share)` is told how far it is."""
    cache = session.path / CACHE
    key = _key(session)
    if use_cache and cache.exists():
        try:
            with np.load(cache, allow_pickle=False) as stored:
                if str(stored["key"]) == key:
                    return {name: stored[name] for name in stored.files if name != "key"}
        except (OSError, ValueError, KeyError):
            pass
    cfg = session.config
    fs, wavelength = cfg.frame_rate_hz, cfg.wavelength_m
    channels, first, lost = chest_channels(session, progress=progress)
    lo, hi = cfg.bin_gate(*GATE_M)
    radar = radar_rows(session)
    use = np.zeros(len(channels), bool)
    for row in radar:
        use[int(row["frame_start"]):int(row["frame_end"])] = True
    if not use.any():
        use[:] = True
    power = slowtime.moving_power(channels[use])
    inside = np.arange(max(lo, first + 1), min(hi, first + channels.shape[2] - 2) + 1) - first
    b = int(inside[np.argmax(power[inside])])
    # one circle fit for a whole session puts the centre far off (the body moves, the cuff arm moves): the
    # breathing then shows as hundredths of a millimetre. Each DISP_BLOCK_S gets its own fit and detrend.
    block = int(DISP_BLOCK_S * fs)
    disp = np.concatenate([slowtime.site_signal(channels[s:s + block, :, b], wavelength)[3]
                           for s in range(0, len(channels), block) if len(channels[s:s + block]) >= 2])
    step = max(1, int(round(fs / SHOW_FS)))
    shown = disp[:len(disp) // step * step].reshape(-1, step).mean(axis=1)
    window, hop, report = int(RATE_WINDOW_S * fs), int(RATE_STEP_S * fs), RATE_REPORT_S
    if HR_CHAIN == "SCG":
        window, hop, report = int(scg.WINDOW_S * fs), int(SCG_STEP_S * fs), scg.WINDOW_S
    starts = list(range(0, len(channels) - window + 1, hop))
    t_rate, hr, rr = [], [], []
    for i, s in enumerate(starts):
        win = channels[s:s + window]
        if lost[s:s + window].mean() > LOSS_LIMIT:            # repeated frames make a rate of their own
            t_rate.append((s + window) / fs - report / 2)
            hr.append(np.nan)
            rr.append(np.nan)
            continue
        heart = _heart(win, b, cfg)
        breath = vitals.breathing_and_heart(slowtime.site_signal(win[:, :, b], wavelength)[3], fs).breath
        t_rate.append((s + window) / fs - report / 2)
        hr.append(np.nan if heart is None else heart.bpm)
        rr.append(breath.bpm)
        if progress is not None:
            progress(0.7 + 0.3 * (i + 1) / len(starts))
    out = {"t_disp_s": (np.arange(len(shown)) + 0.5) * step / fs, "disp_mm": shown.astype(np.float32),
           "t_rate_s": np.array(t_rate), "radar_hr_bpm": np.array(hr), "radar_rr_bpm": np.array(rr),
           "chest_bin": np.array(first + b), "chest_m": np.array((first + b) * cfg.range_resolution_m)}
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, key=np.array(key), **out)
    except OSError:
        pass                                        # a read-only folder: computed again next time
    return out


def summary(session) -> dict:
    """What the review program says of a session besides the pictures."""
    meta, info = session.meta, session.info
    rows = omron_rows(session)
    fps = session.config.frame_rate_hz
    return {"folder": session.path.name, "subject": info.get("subject", meta.get("subject_id", "")),
            "operator": info.get("operator", meta.get("operator", "")), "started": meta.get("started", ""),
            "plan": info.get("plan", ""), "protocol": meta.get("protocol", ""), "config": meta.get("config_summary", ""),
            "config_sha256": meta.get("config_sha256", ""), "distance_cm": info.get("distance_cm"),
            "posture": info.get("posture", ""), "cuff_arm": info.get("cuff_arm", ""), "omron_model": info.get("omron_model", ""),
            "notes": info.get("notes", ""), "seconds": session.num_frames / fps,
            "frames_lost": meta.get("frames_skipped", 0) + meta.get("lossy_frames", 0),
            "clean_exit": meta.get("clean_exit"), "h10": bool((meta.get("h10") or {}).get("attached")),
            "frame_clock": bool((meta.get("frame_clock") or {}).get("file")),
            "omron_entry": meta.get("omron_entry", "at once"), "guard_s": meta.get("omron_guard_s") or CUFF_GUARD_S,
            "readings": len(rows), "readings_typed": sum(r["typed"] for r in rows)}
