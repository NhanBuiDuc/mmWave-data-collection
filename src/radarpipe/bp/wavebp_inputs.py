"""WaveBP inputs and read-out without the network (numpy / scipy only, no torch).

What turns a displacement signal into model windows, and a predicted BP waveform into SBP / DBP.
Dataset loading, the offline pipeline, plots and the live viewer need only this, so they work
without PyTorch; `radarpipe.bp.wavebp` re-exports everything here next to the model itself.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import find_peaks

from radarpipe.dsp.filters import bandpass, derivative, resample

FS = 125.0
WINDOW = 1024                                   # 8.19 s at 125 Hz


def aha_category(sbp: float, dbp: float) -> int:
    """0 hypotension, 1 normal, 2 elevated, 3 hypertension stage 1, 4 stage 2 (AHA 2017)."""
    if sbp < 90 or dbp < 60:
        return 0
    if sbp >= 140 or dbp >= 90:
        return 4
    if sbp >= 130 or dbp >= 80:
        return 3
    if sbp >= 120:
        return 2
    return 1


# ------------------------------------------------------------------ inputs
def radar_channels(displacement_mm: np.ndarray, fs: float) -> np.ndarray:
    """[2, n] at 125 Hz: 0.5-15 Hz displacement and its 2nd derivative (not yet normalised)."""
    x = resample(bandpass(displacement_mm, fs, (0.5, 15.0)), fs, FS)
    return np.stack([x, derivative(x, FS, order=2, window_s=0.06)])


def normalise_window(w: np.ndarray) -> np.ndarray:
    """Per window and channel: zero mean, unit SD (radar gain and distance drop out)."""
    return (w - w.mean(axis=-1, keepdims=True)) / (w.std(axis=-1, keepdims=True) + 1e-9)


def windows(channels: np.ndarray, step: int, abp: np.ndarray | None = None):
    """Yield (start, input [2, 1, WINDOW], abp window or None)."""
    n = channels.shape[-1]
    for s in range(0, n - WINDOW + 1, step):
        yield s, normalise_window(channels[:, s: s + WINDOW])[:, None, :].astype(np.float32), \
            (abp[s: s + WINDOW].astype(np.float32) if abp is not None else None)


EDGE = int(FS)              # 1 s at each window end: WaveBP reports the edges as least accurate


def beat_values(abp: np.ndarray, fs: float = FS) -> tuple[np.ndarray, np.ndarray]:
    """SBP (maxima) and DBP (minima) per beat of a BP waveform (min distance 0.33 s). Peaks are
    found on the waveform minus its 1.5 s moving median, so a slow BP swing (Valsalva, tilt)
    does not hide beats behind a prominence set by the whole window's range."""
    beat = abp - median_filter(abp, size=max(3, int(1.5 * fs) | 1), mode="nearest")
    prom = max(5.0, 0.3 * float(np.ptp(beat)))
    peaks, _ = find_peaks(beat, distance=int(0.33 * fs), prominence=prom)
    troughs, _ = find_peaks(-beat, distance=int(0.33 * fs), prominence=prom)
    return abp[peaks], abp[troughs]


def bp_from_waveform(abp: np.ndarray) -> tuple[float, float]:
    """(SBP, DBP) of one predicted window: median of beat maxima / minima away from the window
    edges (`EDGE`), or the 95th / 5th percentile when no beat can be segmented (a nearly flat
    prediction)."""
    core = abp[EDGE:-EDGE] if len(abp) > 4 * EDGE else abp
    sbp, dbp = beat_values(core)
    if len(sbp) and len(dbp):
        return float(np.median(sbp)), float(np.median(dbp))
    return float(np.percentile(core, 95)), float(np.percentile(core, 5))


# ====================================================================== wavebp_sbpdbp
# Inputs of the WaveBP-SBP/DBP variant (implementation plan of 2026-10-07, part B): radar frames ->
# 12 virtual channels x 4 range bins at 125 Hz -> fixed windows of 1024 samples -> I/Q views. One
# function per step, the same for training, inference and the Recorder's live check. Everything
# above belongs to the older displacement path and keeps its rules (its `aha_category` tests
# hypotension first; `aha_group` below follows the plan's order). Sizes come from the RadarConfig
# of the session and from the arrays, never from literals such as 256, 12 or a bin number.
# Every number carries its source: [PAPER] WaveBP (Hu et al., IMWUT 2024), [OURS] our choice where
# the paper is silent or does not apply, [HW] decided by the hardware.
from fractions import Fraction  # noqa: E402  (the section was appended; its imports stay with it)

from scipy.signal import resample_poly  # noqa: E402

from radarpipe.dsp.spectral import range_fft, split_tx  # noqa: E402

BIN_OFFSETS = (-1, 0, 1, 2)       # [OURS] the 4 kept range bins around the chest bin k (paper: "4 adjacent bins")
CHEST_INDEX = BIN_OFFSETS.index(0)        # where the chest bin sits among the kept bins (1)
GATE_M = (0.30, 0.70)             # [OURS] chest gate in metres; bins through RadarConfig.bin_gate
TRAIN_STEP = 128                  # [PAPER] training windows start every 128 samples (1.02 s)
N_TEST_WINDOWS = 7                # [OURS] test windows of a 60 s piece, side by side
MIN_TEST_WINDOWS = 4              # [OURS] fewer valid test windows: the piece gets no prediction
MOTION_TOL_BINS = 1               # [OURS] motion rule: the strongest bin of a second may be k +- 1
MAX_LOST_PCT = 0.1                # [OURS] more lost frames than this share (%) reject the piece
MAX_GAP_FRAMES = 2                # [OURS] longest run of lost frames that is interpolated
HEART_BAND_HZ = (0.8, 3.0)        # [OURS] 48-180 beats/min: the band of the direction search
AHA_GROUPS = ("hypotension", "normal", "elevated", "stage1", "stage2")    # [OURS] index = expert (plan B10)
SINGLE_EXPERT = AHA_GROUPS.index("normal")     # [OURS] the expert every window uses under `gate: single`
MIN_SUBJECTS_PER_EXPERT = 3       # [OURS] a group with fewer training subjects is merged (plan B10)
CHUNK_BYTES = 32 << 20            # raw ADC read at a time: a 60 s piece is 590 MB on disk


# ---------------------------------------------------------------------- B2 + B3: range profiles
def range_profiles(adc: np.ndarray, config, bins: int | None = None) -> np.ndarray:
    """adc [frame, chirp, rx, sample] complex -> loop-averaged range profiles
    [frame, n_slots * n_rx, bins], complex64 for complex64 input. Virtual channel
    v = slot * n_rx + rx, slots in firing order (TX1, TX3, TX2 with our cfgs): v 0-3 = TX1 x RX1-4,
    v 4-7 = TX3, v 8-11 = TX2 [HW]. The loops of each TX are averaged before the range FFT: the same
    numbers as averaging afterwards, a quarter of the FFTs, about 6 dB less noise [HW]. The range
    FFT is the repo's `dsp.spectral.range_fft` (periodic Hann, unit coherent gain, no zero padding,
    static part kept) [OURS: the paper names no window]. `bins` = how many leading range bins to
    keep (default all of `config.num_range_bins`)."""
    frames, chirps, n_rx, _ = adc.shape
    slots = config.chirps_per_loop
    if chirps != config.chirps_per_frame or n_rx != config.num_rx:
        raise ValueError(f"adc is {adc.shape}, the configuration says {config.chirps_per_frame} chirps x {config.num_rx} RX")
    bins = config.num_range_bins if bins is None else min(int(bins), config.num_range_bins)
    return range_fft(split_tx(adc, slots).mean(axis=1), bins).reshape(frames, slots * n_rx, bins)


def range_profiles_chunked(read, config, start: int, stop: int, bins: int | None = None, between=None) -> np.ndarray:
    """`range_profiles` of the frames start .. stop-1 without holding their raw data at once:
    `read(a, b)` returns adc [frame, chirp, rx, sample] of frames a .. b-1 and is asked for at most
    CHUNK_BYTES of raw data at a time; `between()` is called after every chunk (a pause that leaves
    the processor to somebody else). Fewer frames come back when `read` runs out of data."""
    step = max(1, CHUNK_BYTES // config.bytes_per_frame)
    kept = config.num_range_bins if bins is None else min(int(bins), config.num_range_bins)
    parts = [np.zeros((0, config.chirps_per_loop * config.num_rx, kept), np.complex64)]
    for a in range(start, stop, step):
        adc = read(a, min(stop, a + step))
        parts.append(range_profiles(adc, config, kept))
        if between is not None:
            between()
        if len(adc) < min(stop, a + step) - a:
            break
    return np.concatenate(parts)


def fill_gaps(prof: np.ndarray, lost: np.ndarray, max_gap: int = MAX_GAP_FRAMES,
              max_lost_pct: float = MAX_LOST_PCT) -> tuple[np.ndarray, bool]:
    """prof [frame, ...] complex and lost [frame] bool (frames that did not arrive whole) ->
    (prof, ok). Runs of at most `max_gap` lost frames are replaced by the straight line between
    their neighbours (complex values), so that the resampler sees no zeros [OURS]. ok is False, and
    prof is returned as it came, when more than `max_lost_pct` % of the frames are lost, a run is
    longer, or a run touches the first or the last frame."""
    lost = np.asarray(lost, bool)
    idx = np.flatnonzero(lost)
    if idx.size == 0:
        return prof, True
    if lost.mean() * 100 > max_lost_pct:
        return prof, False
    out = prof.copy()
    for run in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
        a, b = run[0] - 1, run[-1] + 1
        if len(run) > max_gap or a < 0 or b >= len(prof):
            return prof, False
        for i in run:
            w = (i - a) / (b - a)
            out[i] = (1 - w) * prof[a] + w * prof[b]
    return out, True


# ---------------------------------------------------------------------- B5: chest bin, kept bins
def chest_bin(prof: np.ndarray, gate: tuple[int, int]) -> int:
    """prof [frame, ch, bin] -> the bin of the gate (first_bin, last_bin, inclusive, as
    `RadarConfig.bin_gate(*GATE_M)` returns it) with the highest mean total power over all channels
    [OURS: WaveBP runs a CFAR first; in 0.30-0.70 m there is only the seated person]."""
    b0, b1 = gate
    power = (np.abs(prof[:, :, b0:b1 + 1]) ** 2).sum(axis=1).mean(axis=0)
    return b0 + int(np.argmax(power))


def keep_bins(prof: np.ndarray, k: int, first_bin: int = 0) -> np.ndarray:
    """prof [frame, ch, bin] -> [ch, 4, frame] with the range bins k + BIN_OFFSETS (k-1 .. k+2); the
    chest bin is index CHEST_INDEX. `first_bin` = the range bin that index 0 of prof holds.
    ValueError when one of the four bins is not in prof."""
    idx = k - first_bin + np.asarray(BIN_OFFSETS)
    if idx[0] < 0 or idx[-1] >= prof.shape[2]:
        raise ValueError(f"bins {k + BIN_OFFSETS[0]} .. {k + BIN_OFFSETS[-1]} are not all inside the range profile")
    return np.ascontiguousarray(np.transpose(prof[:, :, idx], (1, 2, 0)))


def block_bins(prof: np.ndarray, gate: tuple[int, int], block: int) -> np.ndarray:
    """Strongest bin of the gate in every block of `block` frames (one second: round(frame rate))
    -> int [n_blocks], for the motion rule. Frames after the last whole block are not used."""
    b0, b1 = gate
    power = (np.abs(prof[:, :, b0:b1 + 1]) ** 2).sum(axis=1)                 # [frame, gate bin]
    n = prof.shape[0] // block
    return b0 + power[:n * block].reshape(n, block, -1).mean(axis=1).argmax(axis=1)


# ---------------------------------------------------------------------- B6: 125 Hz
def to_125hz(x: np.ndarray, fs_in: float) -> np.ndarray:
    """[..., frame] at `fs_in` -> [..., frame * FS / fs_in] at FS = 125 Hz [PAPER: the model's rate]:
    polyphase resampling (200 -> 125 Hz is up 5, down 8) with scipy's default anti-alias filter
    [OURS]. padtype='mean' is needed: the static reflection at the chest bin is large, and padding
    with zeros puts about 20 % of it into the first and last ten samples."""
    ratio = Fraction(FS / fs_in).limit_denominator(1000)
    return resample_poly(x, ratio.numerator, ratio.denominator, axis=-1, padtype="mean")


def samples_125hz(frames: int, fs_in: float) -> int:
    """Samples at FS of `frames` frames at `fs_in` (12 000 frames at 200 Hz -> 7 500)."""
    return int(round(frames * FS / fs_in))


def cut_125hz(x: np.ndarray, fs_in: float, lead: int, frames: int) -> np.ndarray:
    """`to_125hz` of a piece that was read together with the frames around it: x [..., lead +
    frames + tail] -> the samples of the `frames` frames after the first `lead`. The Recorder records
    without a break, so a piece is resampled with a second on either side and cut out afterwards:
    the ends of the piece are then as good as its middle."""
    first = samples_125hz(lead, fs_in)
    return to_125hz(x, fs_in)[..., first:first + samples_125hz(frames, fs_in)]


# ---------------------------------------------------------------------- B8: windows
def train_starts(n: int, win: int = WINDOW, step: int = TRAIN_STEP) -> list[int]:
    """First samples of the training windows of a piece of n samples: 0, step, 2 * step, ...
    (51 windows from 0 to 6400 for 7500 samples) [PAPER]."""
    return list(range(0, n - win + 1, step))


def test_starts(n: int, win: int = WINDOW, count: int = N_TEST_WINDOWS) -> list[int]:
    """First samples of the test windows: up to `count` windows side by side, as many as fit, centred
    in the piece (166, 1190, ..., 6310 for 7500 samples) [OURS]."""
    count = min(count, n // win)
    off = (n - count * win) // 2
    return [off + i * win for i in range(count)]


def window_ok(start: int, k: int, blocks: np.ndarray, fs: float = FS, win: int = WINDOW,
              tol: int = MOTION_TOL_BINS) -> bool:
    """Motion rule [OURS: the paper only says that large movements are left out]: the window of `win`
    samples from `start` is kept when the strongest bin (`blocks`, one per second from the first
    sample of the piece) of every second it covers lies within `tol` bins of the chest bin k. A
    window that reaches into a second without a block is not kept."""
    first, last = int(start // fs), int((start + win - 1) // fs)
    if start < 0 or last >= len(blocks):
        return False
    return bool(np.all(np.abs(np.asarray(blocks[first:last + 1]) - k) <= tol))


# ---------------------------------------------------------------------- B9: one view for the model
def to_model_input(z: np.ndarray) -> np.ndarray:
    """z [4, T] complex (one view: 4 range bins) -> [2, 4, T] float32, I then Q, both divided by the
    one RMS of the complex view, which keeps the phase [OURS: the paper names no normalisation]."""
    z = z / (np.sqrt(np.mean(np.abs(z) ** 2)) + 1e-12)
    return np.stack([z.real, z.imag]).astype(np.float32)


# ---------------------------------------------------------------------- B10: labels and expert groups
def aha_group(sbp: float, dbp: float) -> int:
    """Index into AHA_GROUPS (= the expert) of one blood-pressure pair in mmHg. The higher group
    wins [OURS: the paper only points to the AHA table]. Equal to the plan's table on whole numbers;
    values between them (a label of 129.5) go by the same thresholds without a hole."""
    if sbp >= 140 or dbp >= 90:
        return 4                                   # stage 2
    if sbp >= 130 or dbp >= 80:
        return 3                                   # stage 1
    if sbp >= 120:
        return 2                                   # elevated (DBP is below 80 here)
    if sbp < 90 or dbp < 60:
        return 0                                   # hypotension
    return 1                                       # normal


def aha_merge(groups_by_subject: dict, min_subjects: int = MIN_SUBJECTS_PER_EXPERT) -> dict[int, int]:
    """{group: the expert it is sent to} for a training set [OURS]. `groups_by_subject` = for every
    training subject the `aha_group` of each of its training segments; a subject counts for every
    group one of its segments falls into. A group with fewer than `min_subjects` subjects goes to the
    nearest group (by index: hypotension, normal, elevated, stage 1, stage 2) that has enough; of two
    equally near the one nearer to normal, and for normal itself the higher one. When no group has
    enough, every group goes to SINGLE_EXPERT."""
    everyone = range(len(AHA_GROUPS))
    subjects = [sum(g in set(groups) for groups in groups_by_subject.values()) for g in everyone]
    enough = [g for g in everyone if subjects[g] >= min_subjects]
    if not enough:
        return {g: SINGLE_EXPERT for g in everyone}
    nearest = lambda g: min(enough, key=lambda e: (abs(e - g), abs(e - SINGLE_EXPERT), -e))
    return {g: g if g in enough else nearest(g) for g in everyone}


def segment_label(t_before: float, y_before, t_after: float, y_after, t_centre: float) -> np.ndarray:
    """The straight line between the Omron readings before and after a piece, read at its middle
    (the formula only; which readings count and the tier are decided by train_RF-BP/make_labels.py)."""
    a = (t_centre - t_before) / (t_after - t_before)
    return np.asarray(y_before, float) + a * (np.asarray(y_after, float) - np.asarray(y_before, float))
