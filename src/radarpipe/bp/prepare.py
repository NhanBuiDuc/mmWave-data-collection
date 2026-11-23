"""wavebp_sbpdbp: a recorded session -> the segment files the model is trained and used on, the phase
calibration of the board, and the check a radar step gets while the session is still running.

    python -m radarpipe.bp.prepare prepare --session recordings/sessions/<session> --calib calibration/<id>.json
    python -m radarpipe.bp.prepare prepare --session recordings/sessions/<session> --no-calib
    python -m radarpipe.bp.prepare calibrate --recording <recording of the reflector at 1.00 m>
    python -m radarpipe.bp.prepare geometry-check --calib calibration/<id>.json --az-recording <dir> --el-recording <dir>
(`radarpipe bp <action> ...` once cli.py registers `add_arguments` and `run`.)

`prepare` runs steps B1-B10 of the implementation plan (2026-10-07) on every piece of a session
that train_RF-BP/make_labels.py names (radar steps and the 60 s pieces of a rest, all tiers) and
writes into <session>/derived/wavebp_sbpdbp/ one S<nn>.npz per piece and one session.json:
    B1 decode (the repo's decoder)     B2 + B3 loop mean and range FFT -> 12 virtual channels
    lost frames: runs of <= 2 are interpolated, more than that or > 0.1 % fails the piece
    B4 phase calibration               B5 chest bin = most mean total power in 0.30-0.70 m, bins k-1 .. k+2,
                                          strongest bin of every second
    B6 200 -> 125 Hz, with a second on either side where the file has it
    B8 windows of 1024 samples that pass the motion rule and touch nothing make_labels forbids
    B9 best of the 91 directions       B10 label, tier and the calibration reading C from make_labels
Nothing else in the session folder is written (its own session.json is the Recorder's file). Sizes
come from the session's config_used.cfg: a session of any radar configuration is read, and every
file names the configuration (config_sha256), the calibration (calib_id) and this code.

The QC of a piece is four checks (`qc_checks`): frames, chest_bin (against the typed laser
distance), adc (no word at an int16 limit), hr (radar heart rate against the Omron pulse of the
readings next to the piece). `step_qc` gives the Recorder the same numbers through the same
functions right after a radar step. No blood pressure is estimated or printed here: SBP / DBP in
these files are Omron readings and the labels made from them.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from radarpipe import __version__
from radarpipe.bp.geometry import GRID, TABLES, direction_energies, positions
from radarpipe.bp.phase_calibration import (  # noqa: F401  (config_sha256 belongs to this module's interface)
    CHECK_DEG, CHECK_TOL_DEG, REFLECTOR_M, CalibrationMismatch, PhaseCalibration, apply_calibration,
    config_sha256, geometry_check, measure, next_path)
from radarpipe.bp.wavebp_inputs import (
    AHA_GROUPS, BIN_OFFSETS, CHEST_INDEX, FS, GATE_M, HEART_BAND_HZ, MAX_GAP_FRAMES, MAX_LOST_PCT, MIN_TEST_WINDOWS,
    MOTION_TOL_BINS, N_TEST_WINDOWS, TRAIN_STEP, WINDOW, aha_group, block_bins, chest_bin, cut_125hz, fill_gaps,
    keep_bins, range_profiles_chunked, test_starts, train_starts, window_ok)
from radarpipe.config import RadarConfig
from radarpipe.dsp import heart_rate
from radarpipe.io.recording import ADC_FILE, CFG_FILE, Recording

METHOD = "wavebp_sbpdbp"
DERIVED = Path("derived") / METHOD            # inside the session folder
SUMMARY_FILE = "session.json"                 # in the derived folder; not the Recorder's <session>/session.json
LABELS_DIR = Path(__file__).resolve().parents[4] / "train_RF-BP"          # where make_labels.py lives
MARGIN_S = 1.0                    # [OURS] plan B6: a piece is resampled with this much on either side
ADC_LIMITS = (-32768, 32767)      # [HW] the int16 limit codes; a word there was clipped (scripts/hw_test_lit.py, H4)
HR_TOL_BPM = 5.0                  # [OURS] plan A6: radar heart rate within this of the Omron pulse
CHEST_TOL_BINS = 1                # [OURS] plan A6: chest bin within this of the bin of the laser distance
DIRECTION_TOL_DEG = 20            # [OURS] plan H8: best direction within this of (0, 0)
QC_CHECKS = ("frames", "chest_bin", "adc", "hr")
EDGE = "edge"                     # extra reason: the chest bin is too near the end of the range profile for 4 bins
# the files whose text decides the numbers in a segment file (code_version)
CODE_FILES = ("bp/wavebp_inputs.py", "bp/geometry.py", "bp/phase_calibration.py", "bp/prepare.py",
              "dsp/spectral.py", "dsp/heart_rate.py", "io/recording.py")


class PrepareError(RuntimeError):
    """Something `prepare` needs is missing; the message says what and where it is expected."""


def code_version() -> str:
    """"radarpipe <version>+<12 hex>": the package version and the sha256 over CODE_FILES (line
    ends normalised). The folders are no git repositories, so this stands in for a commit."""
    digest, root = hashlib.sha256(), Path(__file__).resolve().parents[1]
    for name in CODE_FILES:
        digest.update((root / name).read_bytes().replace(b"\r\n", b"\n"))
    return f"radarpipe {__version__}+{digest.hexdigest()[:12]}"


def _is_number(value) -> bool:
    return (isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)
            and bool(np.isfinite(value)))


# ---------------------------------------------------------------------- B1: reading the radar file
def open_source(session, meta: dict | None = None):
    """What the functions below read from: a session or recording folder (opened here), or one
    that is open already: anything with .config, .meta, .num_frames, .path and .adc(a, b)
    (recorder.store.Session) or .cube(slice) (io.recording.Recording). With `meta` a folder is
    opened without touching its meta.json, which the Recorder replaces every few seconds while it
    records."""
    if not isinstance(session, (str, os.PathLike)):
        return session
    if meta is None:
        return Recording.load(session)
    return Recording(Path(session), RadarConfig.from_file(Path(session) / CFG_FILE), meta)


def _adc(source, start: int, stop: int) -> np.ndarray:
    """complex64 [frame, chirp, rx, sample] of the frames start .. stop-1 that the file holds."""
    return source.adc(start, stop) if hasattr(source, "adc") else source.cube(slice(start, stop))


def read_frames(source, start: int, stop: int) -> tuple[np.ndarray, np.ndarray]:
    """(adc complex64 [frame, chirp, rx, sample] through the repo's decoder, the int16 words of the
    same frames as they lie in adc_data.bin) for the frames start .. stop-1; fewer when the file
    ends before `stop`. Chirp c of a frame is loop c // 3, slot c % 3 = TX1, TX3, TX2 with our cfgs;
    sampleSwap = 1 (Q first in the stream) is undone by the decoder."""
    adc = _adc(source, start, stop)
    cfg = source.config
    if getattr(source, "path", None) is None:      # no file to look into: the decoder is exact, the words are its parts
        return adc, np.concatenate([adc.real.ravel(), adc.imag.ravel()]).astype("<i2")
    words = np.fromfile(Path(source.path) / ADC_FILE, dtype="<i2", count=len(adc) * (cfg.bytes_per_frame // 2),
                        offset=start * cfg.bytes_per_frame)
    return adc, words


def adc_limits(words: np.ndarray) -> tuple[int, int]:
    """(how many int16 words sit at a limit code, the largest magnitude among them)."""
    if not words.size:
        return 0, 0
    return (int(np.count_nonzero((words == ADC_LIMITS[0]) | (words == ADC_LIMITS[1]))),
            int(np.abs(words.astype(np.int32)).max()))


def lost_mask(meta: dict, start: int, stop: int, stored: int | None = None) -> np.ndarray:
    """bool [stop - start]: which of the frames start .. stop-1 did not arrive whole, from what the
    Recorder writes into meta.json: `gaps` [[first frame, count]] (nothing arrived) and `lossy_runs`
    [[first frame, count, missing bytes]] (a part is missing: the frame counts as lost). Each list
    stops at 1000 entries; when the totals (frames_skipped, lossy_frames) say that more happened,
    every frame after the last listed run counts as lost. So does a frame beyond the `stored` ones."""
    lost = np.zeros(max(0, stop - start), bool)
    listed_to = float("inf")
    for key, total in (("gaps", "frames_skipped"), ("lossy_runs", "lossy_frames")):
        runs = [(int(first), int(first) + int(count)) for first, count, *_ in meta.get(key) or []]
        for a, b in runs:
            lost[max(a, start) - start:max(min(b, stop), start) - start] = True
        if sum(b - a for a, b in runs) < (meta.get(total) or 0):
            listed_to = min(listed_to, runs[-1][1] if runs else 0)
    for first in (listed_to, float("inf") if stored is None else stored):
        if first < stop:
            lost[max(int(first), start) - start:] = True
    return lost


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """(first, stop) of every run of True."""
    edges = np.flatnonzero(np.diff(np.concatenate([[False], np.asarray(mask, bool), [False]]).astype(np.int8)))
    return list(zip(edges[0::2].tolist(), edges[1::2].tolist()))


def longest_run(mask: np.ndarray) -> int:
    """Length of the longest run of True."""
    return max((stop - first for first, stop in _runs(mask)), default=0)


# ---------------------------------------------------------------------- B2-B5 and the QC numbers of a stretch
@dataclass
class Stretch:
    """What `measure_stretch` finds in the frames of one piece: all the QC needs, before any calibration."""
    prof: np.ndarray              # complex64 [frame, ch, bin]: range profiles (leading bins), short gaps filled
    lost: np.ndarray              # bool [frame]
    frames_ok: bool               # the lost frames are few and short enough (and none at an end)
    saturated: int                # int16 words at a limit code
    adc_peak: int                 # largest |word|
    k: int                        # chest bin
    edge: bool                    # k-1 .. k+2 do not all exist
    block_bins: np.ndarray        # int [seconds]: strongest bin of every second
    hr_bpm: float                 # radar heart rate; nan when the stretch is too short or the frames check failed
    stored: int                   # frames in the file when it was read
    meta: dict                    # the lost-frame lists that were used

    @property
    def lost_pct(self) -> float:
        return float(100.0 * self.lost.mean()) if len(self.lost) else 0.0


def radar_heart_rate(prof: np.ndarray, k: int, config) -> float:
    """Heart rate (/min) of a stretch from its range profiles [frame, ch, bin] with the estimator
    the Recorder shows (`dsp.heart_rate.estimate`: all channels of the chest bin and its two
    neighbours, the wide band); nan when the stretch is shorter than one of its 8 s windows or holds
    a channel that does not move at all (the estimator's circle fit has nothing to fit then)."""
    lo, hi = heart_rate.body_bins(k, prof.shape[2])
    try:
        found = heart_rate.estimate(prof[:, :, lo:hi], config.frame_rate_hz, config.wavelength_m,
                                    band=heart_rate.WIDE_BAND_HZ)
    except ValueError:
        return float("nan")
    return float(found.bpm) if found is not None and np.isfinite(found.bpm) else float("nan")


def measure_stretch(source, frame_start: int, frame_stop: int, meta: dict | None = None,
                    throttle: float = 0.0) -> Stretch:
    """B1-B3, the chest bin and the QC numbers of the frames frame_start .. frame_stop-1, read in
    chunks (`throttle` seconds of sleep after each, for a caller that shares the machine with the
    capture). `meta` replaces the lost-frame lists of the session's meta.json, which may be seconds
    old while the session runs. Frames the file does not hold yet count as lost."""
    cfg, frames = source.config, frame_stop - frame_start
    if frames <= 0:
        raise ValueError(f"no frames in {frame_start} .. {frame_stop}")
    meta = source.meta if meta is None else meta
    gate = cfg.bin_gate(*GATE_M)
    bins = min(cfg.num_range_bins, gate[1] + BIN_OFFSETS[-1] + 1)        # the gate and what the 4 kept bins need
    stored, limits = int(source.num_frames), [0, 0]

    def read(a: int, b: int) -> np.ndarray:
        adc, words = read_frames(source, a, b)
        count, peak = adc_limits(words)
        limits[:] = limits[0] + count, max(limits[1], peak)
        return adc

    prof = range_profiles_chunked(read, cfg, frame_start, min(frame_stop, stored), bins,
                                  (lambda: time.sleep(throttle)) if throttle > 0 else None)
    prof = np.concatenate([prof, np.zeros((frames - len(prof),) + prof.shape[1:], prof.dtype)])
    lost = lost_mask(meta, frame_start, frame_stop, stored)
    prof, ok = fill_gaps(prof, lost, MAX_GAP_FRAMES, MAX_LOST_PCT)
    k = chest_bin(prof, gate)
    edge = k + BIN_OFFSETS[0] < 0 or k + BIN_OFFSETS[-1] >= cfg.num_range_bins
    rate = radar_heart_rate(prof, k, cfg) if ok else float("nan")        # zeros where frames are missing: no rate
    blocks = block_bins(prof, gate, int(round(cfg.frame_rate_hz)))
    return Stretch(prof, lost, ok, limits[0], limits[1], k, edge, blocks, rate, stored, meta)


def qc_checks(stretch: Stretch, laser_bin: int | None = None, pr_before=None, pr_after=None) -> dict:
    """The four checks of a piece, each True (passed), False (failed) or None (cannot be decided):
        frames      lost frames within the limits of `fill_gaps`
        chest_bin   the chest bin within CHEST_TOL_BINS of the bin of the laser distance (None without one)
        adc         no int16 word at a limit code
        hr          radar heart rate within HR_TOL_BPM of the Omron pulse of the reading before and of
                    the reading after the piece, each where there is one (None without a pulse or a rate)
    A chest bin without its 4 bins (`edge`) fails chest_bin."""
    pulses = [p for p in (pr_before, pr_after) if _is_number(p)]
    chest = None if laser_bin is None else abs(stretch.k - laser_bin) <= CHEST_TOL_BINS
    rate = None
    if pulses and np.isfinite(stretch.hr_bpm):
        rate = all(abs(stretch.hr_bpm - p) <= HR_TOL_BPM for p in pulses)
    return {"frames": bool(stretch.frames_ok), "chest_bin": False if stretch.edge else chest,
            "adc": stretch.saturated == 0, "hr": rate}


def qc_verdict(checks: dict, edge: bool = False) -> tuple[bool, list[str]]:
    """(qc_pass, the names of the failed checks): a piece passes when no check failed; a check that
    could not be decided does not fail it."""
    reasons = [name for name in QC_CHECKS if checks[name] is False] + [EDGE] * bool(edge)
    return not reasons, reasons


def step_qc(session, frame_start: int, frame_stop: int, distance_m: float | None, pr_before=None, pr_after=None,
            meta: dict | None = None, throttle: float = 0.0, frames_planned: int | None = None) -> dict:
    """The QC of one radar step for the Recorder, right after the step (plan A6): the numbers and
    checks `prepare` will find for the same frames, without labels, calibration or any file written.
    `session` is the session folder or an open session; it may still be recording: only frames below
    `frame_stop` are read, and `meta` gives the lost-frame lists as they are now (keys gaps,
    lossy_runs, frames_skipped, lossy_frames as in meta.json; without it the folder's meta.json is
    read). `distance_m` is the typed laser distance (None: chest_bin stays undecided), `pr_before` /
    `pr_after` the Omron pulse of the readings around the step. With `frames_planned` the frames
    check also asks for exactly that many frames. `throttle`: seconds to sleep between chunks of
    the file."""
    source = open_source(session, meta)
    st = measure_stretch(source, frame_start, frame_stop, meta, throttle)
    cfg, expected = source.config, frame_stop - frame_start
    laser_bin = cfg.range_bin(distance_m) if _is_number(distance_m) else None
    checks = qc_checks(st, laser_bin, pr_before, pr_after)
    if frames_planned is not None and expected != frames_planned:
        checks["frames"] = False
    qc_pass, reasons = qc_verdict(checks, st.edge)
    lost = int(st.lost.sum())
    return {"frames": expected - lost, "frames_expected": expected, "lost_frames": lost, "lost_pct": st.lost_pct,
            "max_gap": longest_run(st.lost), "chest_bin": int(st.k), "chest_m": float(st.k * cfg.range_resolution_m),
            "laser_bin": laser_bin, "saturated": int(st.saturated), "adc_peak": int(st.adc_peak),
            "hr_bpm": st.hr_bpm if np.isfinite(st.hr_bpm) else None, "checks": checks, "qc_pass": qc_pass,
            "reasons": reasons}


# ---------------------------------------------------------------------- B4, B6, B9: the signals of a piece
@dataclass
class SegmentSignals:
    """B1-B6, the direction search and the QC numbers of one piece (`segment_signals`)."""
    x: np.ndarray                 # complex64 [virtual channel, 4 kept bins, sample at FS]
    k: int                        # chest bin
    bins: np.ndarray              # int [4]: the kept range bins (k-1 .. k+2)
    chest_m: float
    block_bins: np.ndarray        # int [seconds]
    lost: np.ndarray              # bool [frame]
    lost_pct: float
    max_gap: int                  # longest run of lost frames
    frames: int
    saturated: int                # int16 words at a limit code
    adc_peak: int
    hr_bpm: float                 # nan when the piece is too short or its frames check failed
    best_dir: tuple               # (az, el) in degrees
    dir_energy: np.ndarray        # float [len(GRID)] in the order of geometry.GRID
    pos: np.ndarray               # float [virtual channel, 2]: (x, z) in lambda/2 used for steering
    geometry_table: str
    qc_reasons: list              # what fails without knowing the laser distance or a pulse: frames, adc, edge
    fs: float
    stretch: Stretch


def margins(meta: dict, frame_start: int, frame_stop: int, stored: int, fps: float) -> tuple[int, int]:
    """Frames read before and after a piece for the resampler: MARGIN_S on a side where the file has
    those frames and none of them is lost, else 0."""
    m = int(round(MARGIN_S * fps))
    whole = lambda a, b: a >= 0 and not lost_mask(meta, a, b, stored).any()
    return m * whole(frame_start - m, frame_start), m * whole(frame_stop, frame_stop + m)


def _geometry(calib: PhaseCalibration | None, config, table: str) -> tuple[np.ndarray, str]:
    """(positions [n, 2], where they come from): the geometry in the calibration when it has one,
    else the table."""
    pos = calib.positions() if calib is not None else None
    if pos is not None:
        return pos, calib.geometry_table
    return positions(config.tx_order, config.rx_channels, table), table


def segment_signals(session, frame_start: int, frame_stop: int, calib: PhaseCalibration | None = None,
                    table: str = "angle", meta: dict | None = None, throttle: float = 0.0) -> SegmentSignals:
    """Steps B1-B6 and B9 for the frames frame_start .. frame_stop-1 of a session (a folder or an
    open one). With `calib` the channels are multiplied by its coefficients (it must belong to the
    session's radar configuration: CalibrationMismatch) and its geometry is used; else the geometry
    table `table`, and the steered results mean nothing. Sample 0 of `x` is frame_start."""
    source = open_source(session, meta)
    cfg, frames = source.config, frame_stop - frame_start
    if calib is not None:
        calib.require(config_sha256(cfg), cfg.chirps_per_loop * cfg.num_rx)
    st = measure_stretch(source, frame_start, frame_stop, meta, throttle)
    lead, tail = margins(st.meta, frame_start, frame_stop, st.stored, cfg.frame_rate_hz)
    around = lambda a, b: range_profiles_chunked(lambda i, j: _adc(source, i, j), cfg, a, b, st.prof.shape[2])
    prof = np.concatenate([around(frame_start - lead, frame_start), st.prof, around(frame_stop, frame_stop + tail)])
    if calib is not None:
        prof = apply_calibration(prof, calib.phase_coef)
    k_kept = min(max(st.k, -BIN_OFFSETS[0]), prof.shape[2] - 1 - BIN_OFFSETS[-1])      # at an edge: 4 bins that exist
    x = cut_125hz(keep_bins(prof, k_kept), cfg.frame_rate_hz, lead, frames).astype(np.complex64)
    pos, name = _geometry(calib, cfg, table)
    energy = np.zeros(len(GRID))
    if x.shape[-1] > 1:
        energy = direction_energies(x[:, CHEST_INDEX], pos, FS, HEART_BAND_HZ, GRID)
    return SegmentSignals(
        x=x, k=st.k, bins=k_kept + np.asarray(BIN_OFFSETS), chest_m=float(st.k * cfg.range_resolution_m),
        block_bins=st.block_bins, lost=st.lost, lost_pct=st.lost_pct, max_gap=longest_run(st.lost), frames=frames,
        saturated=st.saturated, adc_peak=st.adc_peak, hr_bpm=st.hr_bpm, best_dir=GRID[int(np.argmax(energy))],
        dir_energy=energy, pos=pos, geometry_table=name, qc_reasons=qc_verdict(qc_checks(st), st.edge)[1], fs=FS,
        stretch=st)


# ---------------------------------------------------------------------- B8: windows
def valid_starts(starts: list[int], k: int, blocks: np.ndarray, bad_s: list[tuple[float, float]], fs: float = FS,
                 win: int = WINDOW) -> list[int]:
    """The window starts that may be used: the motion rule (`window_ok`) holds and the window
    [start, start + win) touches no span of `bad_s` ((start s, stop s) counted from the first sample
    of the piece: motion flags of the Recorder, lost frames, the cuff with its guard, a pause, the
    exercise)."""
    clear = lambda s: not any(a < (s + win) / fs and b > s / fs for a, b in bad_s)
    return [s for s in starts if window_ok(s, k, blocks, fs, win, MOTION_TOL_BINS) and clear(s)]


# ---------------------------------------------------------------------- B10: labels and the session's readings
def make_labels_module(labels_dir: Path | None = None):
    """train_RF-BP/make_labels.py, imported from its folder: pieces, labels and tiers are made by
    that one program and are not written a second time here."""
    folder = Path(labels_dir) if labels_dir else LABELS_DIR
    if not (folder / "make_labels.py").exists():
        raise PrepareError(f"make_labels.py is expected in {folder} (the train_RF-BP folder); "
                           "name its folder with --labels-dir")
    if str(folder) not in sys.path:
        sys.path.append(str(folder))
    try:
        module = importlib.import_module("make_labels")
    except ImportError as exc:
        raise PrepareError(f"make_labels.py in {folder} cannot be imported: {exc}") from exc
    if Path(module.__file__).resolve().parent != folder.resolve():
        raise PrepareError(f"make_labels was loaded from {Path(module.__file__).parent}, not from {folder}")
    return module


def calibration_reading(labels, tables) -> dict | None:
    """The calibration reading C of a session: make_labels.calibration (mean of the readings between
    the first rest and the first radar step) with the mean pulse of those readings where they have
    one, their times and the AHA group of C. None when the session has none."""
    found = labels.calibration(tables)
    if found is None:
        return None
    sbp, dbp, ids = found
    used = [(when, row) for when, row in tables.readings if str(row["reading_id"]) in ids]
    pulses = [row["pr"] for _, row in used if _is_number(row.get("pr"))]
    group = aha_group(sbp, dbp)
    return {"sbp": float(sbp), "dbp": float(dbp), "pr": float(np.mean(pulses)) if pulses else None,
            "reading_ids": list(ids), "aha_group": group, "aha_name": AHA_GROUPS[group],
            "t_first_s": float(min(when for when, _ in used)), "t_last_s": float(max(when for when, _ in used))}


def pick_s_cal(segments: list[dict], c: dict | None, exercise: list[tuple[float, float]]) -> dict:
    """S_cal, the piece whose prediction is compared with C: the first labelled piece (tier A or B)
    that starts after the last calibration reading, ends before any exercise and has a prediction
    (qc_pass and at least MIN_TEST_WINDOWS test windows); when there is none, the last piece before
    the first calibration reading. `segments` in time order, with seg_id, tier, t_start, t_end,
    qc_pass, n_test. Returns seg_id (None when there is no such piece), the rule that chose it,
    whether it has a prediction, and why."""
    if c is None:
        return {"seg_id": None, "rule": None, "has_prediction": False, "why": "the session has no calibration reading"}
    predicted = lambda s: bool(s["qc_pass"]) and s["n_test"] >= MIN_TEST_WINDOWS
    exercise_from = min((start for start, _ in exercise), default=float("inf"))
    for s in segments:
        if s["tier"] in ("A", "B") and s["t_start"] >= c["t_last_s"] and s["t_end"] <= exercise_from and predicted(s):
            return {"seg_id": s["seg_id"], "rule": "after", "has_prediction": True,
                    "why": "first labelled piece after the calibration readings and before any exercise "
                           "that has a prediction"}
    before = [s for s in segments if s["t_end"] <= c["t_first_s"]]
    if before:
        return {"seg_id": before[-1]["seg_id"], "rule": "before", "has_prediction": predicted(before[-1]),
                "why": "no labelled piece with a prediction between the calibration readings and the exercise: "
                       "the last piece before the first calibration reading"}
    return {"seg_id": None, "rule": None, "has_prediction": False,
            "why": "no labelled piece with a prediction after the calibration readings and no piece before them"}


def laser_distance(meta: dict, info: dict) -> float | None:
    """The typed chest distance in metres: meta.json distance_m, else the Recorder's session.json
    distance_cm, else None."""
    if _is_number(meta.get("distance_m")):
        return float(meta["distance_m"])
    return float(info["distance_cm"]) / 100.0 if _is_number(info.get("distance_cm")) else None


def session_start(meta: dict) -> float | None:
    """Seconds since 1970 of frame 0: meta.json first_frame_pc_time, else started."""
    for key in ("first_frame_pc_time", "started"):
        try:
            return datetime.fromisoformat(str(meta[key])).timestamp()
        except (KeyError, ValueError):
            continue
    return None


# ---------------------------------------------------------------------- B7: the files
def _piece_arrays(seg_id: str, row: dict, sig: SegmentSignals, checks: dict, starts: dict, ids: dict) -> dict:
    """Everything of one S<nn>.npz, as arrays: the keys of plan B7 and what the later steps need
    besides (see `load_segment`). Text is stored as numpy text, so the file loads without pickle."""
    number = lambda key: float(row[key]) if _is_number(row.get(key)) else float("nan")
    qc_pass, reasons = qc_verdict(checks, sig.stretch.edge)
    label = np.array([number("sbp"), number("dbp")])
    fps = ids["fps"]
    t0, t1 = row["frame_start"] / fps, row["frame_end"] / fps
    out = {
        "X": sig.x, "k": sig.k, "bins": sig.bins.astype(np.int64), "chest_m": sig.chest_m,
        "block_bins": sig.block_bins.astype(np.int64), "best_dir": np.array(sig.best_dir, np.int64),
        "dir_energy": sig.dir_energy, "train_starts": np.array(starts["train"], np.int64),
        "test_starts": np.array(starts["test"], np.int64),
        "label": label, "tier": row["tier"], "readings_used": str(row.get("readings_used", "")),
        "dynamic": int(row.get("dynamic", 0)), "uses_first_reading": int(row.get("uses_first_reading", 0)),
        "t_start": t0, "t_end": t1, "t_centre": 0.5 * (t0 + t1),
        "qc_pass": int(qc_pass), "qc_reasons": np.array(reasons, dtype=str), "lost_pct": sig.lost_pct,
        "max_gap": sig.max_gap, "session_id": ids["session_id"], "subject_id": ids["subject_id"], "seg_id": seg_id,
        "config_sha256": ids["config_sha256"], "calib_id": ids["calib_id"], "code_version": ids["code_version"],
        # beyond the plan's table
        "name": str(row["name"]), "part": str(row["part"]), "why": str(row.get("why", "")), "hr_bpm": sig.hr_bpm,
        "pos": sig.pos, "geometry_table": sig.geometry_table, "calib_checked": int(ids["calib_checked"]),
        "frame_start": int(row["frame_start"]), "frame_end": int(row["frame_end"]), "frames": sig.frames,
        "when": float("nan") if ids["start"] is None else ids["start"] + 0.5 * (t0 + t1), "fs": sig.fs, "fps": fps,
        "sigma_sbp": number("sigma_sbp"), "sigma_dbp": number("sigma_dbp"),
        "aha_group": aha_group(*label) if np.all(np.isfinite(label)) else -1,
        "laser_m": float("nan") if ids["laser_m"] is None else ids["laser_m"], "lost_frames": int(sig.lost.sum()),
        "adc_saturated": sig.saturated, "adc_peak": sig.adc_peak,
    }
    out.update({f"{key}_{side}": number(f"{key}_{side}") for side in ("head", "tail") for key in ("sbp", "dbp", "pr")})
    out.update({f"qc_{name}": {True: 1, False: 0, None: -1}[checks[name]] for name in QC_CHECKS})
    return {key: np.asarray(value) for key, value in out.items()}


def _save_npz(path: Path, arrays: dict) -> None:
    """np.savez (not compressed: the files are read often) into place in one step."""
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp, path)


def _write_json(path: Path, data: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _plain(a: np.ndarray):
    if a.ndim == 0:
        return a.item()
    return [str(v) for v in a] if a.dtype.kind == "U" else a


def load_segment(path: Path) -> dict:
    """One S<nn>.npz as a dict of plain values: numbers and text as Python values, qc_reasons as a
    list of str, the rest as numpy arrays.
        X complex64 [channel, 4, n]   k, bins int [4], chest_m, block_bins int [seconds]
        best_dir int [2] (az, el), dir_energy float [91] in the order of geometry.GRID, pos float [channel, 2]
        train_starts, test_starts int [] (the valid ones)     label float [2] (SBP, DBP; nan without one)
        tier, readings_used, dynamic, uses_first_reading, sigma_sbp, sigma_dbp, aha_group (-1 without a label)
        sbp / dbp / pr _head / _tail (nan where there is none), name, part, why
        t_start, t_end, t_centre (s from frame 0), when (s since 1970), frame_start, frame_end (exclusive), frames
        qc_pass, qc_reasons, qc_frames / qc_chest_bin / qc_adc / qc_hr (1 pass, 0 fail, -1 not decidable),
        lost_pct, lost_frames, max_gap, hr_bpm, laser_m, adc_saturated, adc_peak
        session_id, subject_id, seg_id, config_sha256, calib_id ("none" without a calibration),
        calib_checked (1: the calibration's geometry check passed), geometry_table, code_version, fs, fps"""
    with np.load(path, allow_pickle=False) as data:
        return {key: _plain(data[key]) for key in data.files}


def list_segments(session_dir: Path) -> list[Path]:
    """The segment files of a session folder (or of a derived folder itself) in the order of their
    pieces: those the folder's session.json names, or every S<nn>.npz when it has none."""
    folder = Path(session_dir)
    folder = folder / DERIVED if (folder / DERIVED).is_dir() else folder
    if (folder / SUMMARY_FILE).exists():
        summary = json.loads((folder / SUMMARY_FILE).read_text(encoding="utf-8"))
        if summary.get("method") == METHOD:
            return [folder / s["file"] for s in summary["segments"]]
    return sorted(folder.glob("S[0-9]*.npz"))


# ---------------------------------------------------------------------- one session
def _prepare_piece(seg_id: str, row: dict, source, calib: PhaseCalibration | None, table: str, bad: list,
                   ids: dict) -> tuple[dict, dict]:
    """(the arrays of S<nn>.npz, the piece's entry in session.json) for one row of make_labels.pieces.
    `bad` = make_labels.bad_spans of the session."""
    fps = ids["fps"]
    t0 = row["frame_start"] / fps
    sig = segment_signals(source, row["frame_start"], row["frame_end"], calib, table)
    checks = qc_checks(sig.stretch, ids["laser_bin"], row.get("pr_head"), row.get("pr_tail"))
    bad_s = [(a - t0, b - t0) for a, b, _ in bad] + [(a / fps, b / fps) for a, b in _runs(sig.lost)]
    n = sig.x.shape[-1]
    starts = {"train": valid_starts(train_starts(n), sig.k, sig.block_bins, bad_s),
              "test": valid_starts(test_starts(n), sig.k, sig.block_bins, bad_s)}
    arrays = _piece_arrays(seg_id, row, sig, checks, starts, ids)
    value = lambda key: float(arrays[key]) if np.isfinite(arrays[key]) else None
    entry = {
        "seg_id": seg_id, "file": f"{seg_id}.npz", "name": row["name"], "part": row["part"], "tier": row["tier"],
        "why": row.get("why", ""), "qc_pass": int(arrays["qc_pass"]),
        "qc_reasons": [str(r) for r in arrays["qc_reasons"]], "checks": checks, "n_train": len(starts["train"]),
        "n_test": len(starts["test"]), "k": int(sig.k), "chest_m": sig.chest_m, "hr_bpm": value("hr_bpm"),
        "pr_head": value("pr_head"), "pr_tail": value("pr_tail"), "lost_pct": sig.lost_pct,
        "label": arrays["label"].tolist() if np.all(np.isfinite(arrays["label"])) else None,
        "readings_used": str(row.get("readings_used", "")), "dynamic": int(row.get("dynamic", 0)),
        "uses_first_reading": int(row.get("uses_first_reading", 0)), "best_dir": [int(v) for v in sig.best_dir],
        "geometry_table": sig.geometry_table, "frame_start": int(row["frame_start"]),
        "frame_end": int(row["frame_end"]), "t_start": float(arrays["t_start"]), "t_end": float(arrays["t_end"])}
    return arrays, entry


def _share(values: list) -> dict:
    """How many of the decided (not None) values are true."""
    decided = [bool(v) for v in values if v is not None]
    return {"ok": sum(decided), "of": len(decided)}


def _qc_summary(segments: list[dict]) -> dict:
    """The QC of a session: counts by tier and by failed check, and the numbers the plan's H8 asks."""
    near = lambda d: abs(d[0]) <= DIRECTION_TOL_DEG and abs(d[1]) <= DIRECTION_TOL_DEG
    return {"segments": len(segments), "qc_pass": sum(s["qc_pass"] for s in segments),
            "tiers": {tier: sum(s["tier"] == tier for s in segments) for tier in "ABX"},
            "failed": {name: sum(name in s["qc_reasons"] for s in segments) for name in QC_CHECKS + (EDGE,)},
            "h8": {"qc_pass": _share([bool(s["qc_pass"]) for s in segments]),
                   "chest_bin": _share([s["checks"]["chest_bin"] for s in segments]),
                   "hr": _share([s["checks"]["hr"] for s in segments]),
                   "direction": _share([near(s["best_dir"]) for s in segments])}}


def _piece_line(s: dict, laser_bin: int | None) -> str:
    show = lambda v, form: "-" if v is None else format(v, form)
    verdict = "pass" if s["qc_pass"] else "FAIL " + ", ".join(s["qc_reasons"])
    return (f"{s['seg_id']}  {s['name']:<11} {s['part']:<8} {s['tier']}  k {s['k']:>3} = {s['chest_m']:.2f} m "
            f"(laser bin {show(laser_bin, 'd')})  lost {s['lost_pct']:.3f} %  HR {show(s['hr_bpm'], '.1f'):>5} | "
            f"PR {show(s['pr_head'], '.0f'):>3} / {show(s['pr_tail'], '.0f'):<3}  "
            f"windows {s['n_train']:>2} / {s['n_test']}  dir ({s['best_dir'][0]:+d}, {s['best_dir'][1]:+d})  "
            f"QC {verdict}")


def _summary_line(qc: dict) -> str:
    part = lambda key: f"{qc['h8'][key]['ok']} of {qc['h8'][key]['of']}"
    return (f"pieces {qc['segments']} (tier A {qc['tiers']['A']}, B {qc['tiers']['B']}, X {qc['tiers']['X']}); "
            f"H8 numbers: qc_pass {part('qc_pass')}; "
            f"chest bin within {CHEST_TOL_BINS} bin of the laser distance {part('chest_bin')}; "
            f"heart rate within {HR_TOL_BPM:g} /min of the Omron pulse {part('hr')} (pieces next to a reading); "
            f"best direction within {DIRECTION_TOL_DEG} deg of (0, 0) {part('direction')}")


def _parameters(labels, table: str) -> dict:
    return {"gate_m": GATE_M, "bin_offsets": BIN_OFFSETS, "fs": FS, "window": WINDOW, "train_step": TRAIN_STEP,
            "n_test_windows": N_TEST_WINDOWS, "min_test_windows": MIN_TEST_WINDOWS, "motion_tol_bins": MOTION_TOL_BINS,
            "max_lost_pct": MAX_LOST_PCT, "max_gap_frames": MAX_GAP_FRAMES, "margin_s": MARGIN_S,
            "heart_band_hz": HEART_BAND_HZ, "hr_tol_bpm": HR_TOL_BPM, "chest_tol_bins": CHEST_TOL_BINS,
            "direction_grid": {"az_deg": [GRID[0][0], GRID[-1][0]], "el_deg": [GRID[0][1], GRID[-1][1]],
                               "directions": len(GRID)},
            "geometry_table": table, "labels": str(Path(labels.__file__).resolve()),
            "label_rules": {key: value for key, (value, *_) in labels.PARAMS.items()}}


def prepare_session(session_dir: Path, calib_path: Path | None = None, out_dir: Path | None = None,
                    labels_dir: Path | None = None, log=print, table: str = "angle") -> dict:
    """B1-B10 for every piece of one session folder: S01.npz, S02.npz ... (in time order) and
    session.json in `out_dir` (default <session>/derived/wavebp_sbpdbp). `calib_path` = the phase
    calibration file, None = none (calib_id "none"; the steered results then mean nothing). A
    calibration of another radar configuration is refused (CalibrationMismatch) before anything is
    written; a missing make_labels.py raises PrepareError. `log` gets one line per piece and the
    summary. Returns what session.json holds, plus "out_dir"."""
    folder = Path(session_dir)
    labels = make_labels_module(labels_dir)
    tables, rows = labels.read(folder), labels.pieces(folder)
    source = Recording.load(folder)
    cfg, meta = source.config, source.meta
    sha = config_sha256(cfg)
    calib = PhaseCalibration.load(calib_path) if calib_path is not None else None
    if calib is not None:
        calib.require(sha, cfg.chirps_per_loop * cfg.num_rx)
    info_file = folder / "session.json"
    info = json.loads(info_file.read_text(encoding="utf-8")) if info_file.exists() else {}
    laser_m = laser_distance(meta, info)
    ids = {"session_id": folder.name, "subject_id": str(meta.get("subject_id") or tables.subject),
           "config_sha256": sha, "calib_id": calib.calib_id if calib else "none", "code_version": code_version(),
           "calib_checked": bool(calib and (calib.geometry_check or {}).get("passed")), "start": session_start(meta),
           "fps": cfg.frame_rate_hz, "laser_m": laser_m, "laser_bin": None if laser_m is None else cfg.range_bin(laser_m)}
    out = Path(out_dir) if out_dir else folder / DERIVED
    out.mkdir(parents=True, exist_ok=True)
    if meta.get("config_sha256") not in (None, sha):
        log(f"note: meta.json names radar configuration {str(meta['config_sha256'])[:12]}..., "
            f"config_used.cfg is {sha[:12]}...")
    log(f"{folder.name}: {len(rows)} pieces, radar configuration {sha[:12]}... ({cfg.num_samples} samples, "
        f"{cfg.bytes_per_frame} bytes a frame, {cfg.range_resolution_m * 100:.2f} cm a bin), "
        f"calibration {ids['calib_id']}, laser distance {'none' if laser_m is None else format(laser_m, '.2f') + ' m'}")
    bad, segments = labels.bad_spans(tables), []
    for number, row in enumerate(rows, 1):
        arrays, entry = _prepare_piece(f"S{number:02d}", row, source, calib, table, bad, ids)
        _save_npz(out / entry["file"], arrays)
        segments.append(entry)
        log(_piece_line(entry, ids["laser_bin"]))
    c = calibration_reading(labels, tables)
    summary = {"method": METHOD, "session_id": ids["session_id"], "subject_id": ids["subject_id"],
               "created": datetime.now().isoformat(timespec="seconds"), "config_sha256": sha,
               "calib_id": ids["calib_id"], "calib_file": None if calib_path is None else str(calib_path),
               "calib_checked": ids["calib_checked"], "geometry_table": _geometry(calib, cfg, table)[1],
               "code_version": ids["code_version"], "fps": ids["fps"], "fs": FS, "laser_m": laser_m,
               "laser_bin": ids["laser_bin"], "C": c, "s_cal": pick_s_cal(segments, c, tables.exercise),
               "exercise": [[float(a), float(b)] for a, b in tables.exercise], "segments": segments,
               "qc": _qc_summary(segments), "parameters": _parameters(labels, table)}
    _write_json(out / SUMMARY_FILE, summary)
    log(_summary_line(summary["qc"]))
    stale = sorted(p.name for p in out.glob("S[0-9]*.npz") if p.name not in {s["file"] for s in segments})
    if stale:
        log(f"note: {out} also holds {', '.join(stale)} of an earlier run; {SUMMARY_FILE} does not name them")
    return {**summary, "out_dir": str(out)}


# ---------------------------------------------------------------------- commands
def add_arguments(parser: argparse.ArgumentParser) -> None:
    """The arguments of `radarpipe bp <action>`: prepare, calibrate, geometry-check."""
    sub = parser.add_subparsers(dest="action", required=True, metavar="action")
    p = sub.add_parser("prepare", help="a session folder -> derived/wavebp_sbpdbp/S<nn>.npz and session.json")
    p.add_argument("--session", type=Path, required=True, help="the session folder")
    which = p.add_mutually_exclusive_group(required=True)
    which.add_argument("--calib", type=Path, help="the phase calibration file of the session's radar configuration")
    which.add_argument("--no-calib", action="store_true",
                       help="no calibration: a check of the pipeline only, steering means nothing")
    p.add_argument("--labels-dir", type=Path, default=None, help=f"folder of make_labels.py (default {LABELS_DIR})")
    p.add_argument("--out", type=Path, default=None, help="where to write (default <session>/derived/wavebp_sbpdbp)")
    p.add_argument("--geometry", choices=TABLES, default="angle",
                   help="array geometry table when the calibration has none (default %(default)s)")
    c = sub.add_parser("calibrate", help="recording of a corner reflector straight ahead -> calibration/<id>.json")
    c.add_argument("--recording", type=Path, required=True, help="folder made by `radarpipe record` (about 10 s)")
    c.add_argument("--distance", type=float, default=REFLECTOR_M,
                   help="laser distance of the reflector in m (default %(default)s)")
    c.add_argument("--out", type=Path, default=None, help="file to write (default calibration/calib_<date>_<n>.json)")
    g = sub.add_parser("geometry-check",
                       help="reflector 20 deg to the side and 20 deg up -> which array geometry is true")
    g.add_argument("--calib", type=Path, required=True, help="the calibration file; the result is written into it")
    g.add_argument("--az-recording", type=Path,
                   help="reflector at +20 deg azimuth (the side that shall count as positive), elevation 0")
    g.add_argument("--el-recording", type=Path, help="reflector raised by 20 deg, azimuth 0")
    g.add_argument("--true-deg", type=float, default=CHECK_DEG)
    g.add_argument("--tol-deg", type=float, default=CHECK_TOL_DEG)
    g.add_argument("--az10-recording", type=Path, help="optional cross-check: reflector at 10 deg azimuth")
    g.add_argument("--el10-recording", type=Path, help="optional cross-check: reflector raised by 10 deg")
    g.add_argument("--out", type=Path, default=None, help="write the checked calibration here instead of into --calib")


def _run_prepare(args) -> int:
    began = time.perf_counter()
    summary = prepare_session(args.session, None if args.no_calib else args.calib, args.out, args.labels_dir,
                              table=args.geometry)
    print(f"{len(summary['segments'])} segment files and {SUMMARY_FILE} in {summary['out_dir']}  "
          f"({time.perf_counter() - began:.1f} s)")
    return 0


def _run_calibrate(args) -> int:
    path = args.out or next_path()
    if path.exists():
        raise PrepareError(f"{path} exists; a calibration file is not replaced (sessions name it)")
    calib = measure(args.recording, args.distance, calib_id=path.stem)
    calib.save(path)
    print(f"{calib.calib_id}: radar configuration {calib.cfg_sha256[:12]}..., reflector in bin {calib.ref_bin} "
          f"(typed {calib.distance_m:.2f} m), {len(calib.phase_coef)} channels -> {path}")
    print("  phase (deg): " + " ".join(f"{np.degrees(np.angle(v)):+.0f}" for v in calib.phase_coef))
    print("  amplitude against channel 0 (dB): " + " ".join(f"{a:+.1f}" for a in calib.amp_db))
    print("  all amplitudes within 3 dB" if not calib.amp_warnings else
          f"  more than 3 dB off (reported, not corrected): channels {calib.amp_warnings}")
    print("  the geometry is not checked yet: run geometry-check")
    return 0


def _run_geometry(args) -> int:
    if args.az_recording is None and args.el_recording is None:
        raise PrepareError("give --az-recording, --el-recording or both (the check passes only with both)")
    calib = PhaseCalibration.load(args.calib)
    report = geometry_check(calib, args.az_recording, args.el_recording, args.true_deg, args.tol_deg,
                            args.az10_recording, args.el10_recording)
    show = lambda v: "   -" if v is None else f"{v:+4d}"
    print(f"{'slots':<12} x  z   az peak  el peak   (reflector at {args.true_deg:+g} deg, tolerance {args.tol_deg:g})")
    for t in report["tried"]:
        print(f"{str(tuple(t['slots'])):<12} {t['sign_x']:+d} {t['sign_z']:+d}   {show(t['az_peak'])}     "
              f"{show(t['el_peak'])}   {'fits' if t['fits'] else ''}{'  <- the geometry in the file' * t['current']}")
    if "direct" in report:
        print("  direct method: " + json.dumps(report["direct"]))
    print(f"result: {report['which']}; passed: {report['passed']}; geometry now: {calib.geometry_table}")
    calib.save(args.out or args.calib)
    return 0 if report["passed"] else 1


def run(args) -> int:
    """Run the action of parsed arguments (`add_arguments`); 0 = done, 1 = the geometry check did
    not pass, 2 = something needed is missing or does not fit (the message says what)."""
    if hasattr(sys.stdout, "reconfigure"):             # Vietnamese step names on a Windows console
        sys.stdout.reconfigure(errors="replace")
    action = {"prepare": _run_prepare, "calibrate": _run_calibrate, "geometry-check": _run_geometry}[args.action]
    try:
        return action(args)
    except (PrepareError, CalibrationMismatch, FileNotFoundError) as exc:
        print(f"bp {args.action}: {exc}", file=sys.stderr)
        return 2


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="radarpipe bp", description=__doc__.split("\n\n")[0])
    add_arguments(parser)
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
