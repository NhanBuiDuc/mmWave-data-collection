"""Hardware tests H1-H6 of docs/SPEC_bp_3tx_200fps_lit.md (section 5), H7 and H8 of the implementation plan
(implementation_plan/implementation.md, section 9.3) and the rows of the report table.

Run from trial_v1 with PYTHONPATH=src, radar and DCA1000 connected (`radarpipe check` passes) and
no Radar BP Recorder open:

    python -X utf8 scripts/hw_test_lit.py h1
    python -X utf8 scripts/hw_test_lit.py h2
    python -X utf8 scripts/hw_test_lit.py h3 --distance 0.45
    python -X utf8 scripts/hw_test_lit.py h4
    python -X utf8 scripts/hw_test_lit.py h5 --pr 72
    python -X utf8 scripts/hw_test_lit.py h6 --distance 1.00
    python -X utf8 scripts/hw_test_lit.py h7 --phase-calib calibration/<id>.json [--az-side left] [--direct] [--write-geometry]
    python -X utf8 scripts/hw_test_lit.py h8 --session recordings/sessions/<session> [--phase-calib calibration/<id>.json]
    python -X utf8 scripts/hw_test_lit.py report
    python -X utf8 scripts/hw_test_lit.py --cfg wave_bp h1        the same tests for configs/wave_bp.cfg

Every test (H8 excepted) captures with the cfg under test: configs/base_line.cfg (the baseline, slope 65
MHz/us, the default; the spec was written for it under its former name bp_3tx_200fps_lit.cfg) or, with
--cfg wave_bp before the test name, configs/wave_bp.cfg (slope 66.5). Captures go to
recordings/cfg_lit/<cfg>/, each test prints its numbers, says PASS or FAIL by the criterion of the spec and
writes results/cfg_lit/<cfg>/<test>_<time>.json.
`report` prints the table of spec section 6 from the newest result of every test ("not run" where
there is none). With --replay <recording folder> ... a test analyses existing recordings instead
of capturing (no device is touched); --span START_S STOP_S takes a stretch of a long one (not h7, h8). A
replay says which cfg its recordings were made with; a recording of another cfg than the new one gives
numbers, never a PASS or FAIL. H3 to H7 print what their own captures lost: a capture that lost more
than the H2 limit is marked LOSSY and gives no PASS, one without a whole frame gives NO RESULT.
H8 captures nothing: it reads a session made by `radarpipe recorder`, so its result is always a replay.

Before a capture the script refuses to start when a cfg file is not the frozen one (sha256), a
`radarpipe recorder` is running (same COM port, same UDP ports) or the list of running programs
cannot be read.

What the operator sets up
    h1  nothing: the radar is started 5 times, 2 s of frames each (a start is good with 95 % of them).
    h2  nothing: 3 captures of 60 s (1.8 GB on disk). Close programs that load the disk or network.
    h3  a flat metal plate or a corner reflector straight in front of the antenna; --distance is the
        laser distance antenna -> reflector (default 0.45 m). Nothing nearer than the reflector.
    h4  a person seated, chest 0.40 m from the antenna (the nearest position). Two captures of 10 s:
        rxGain 158 (30 dB, the cfg) and rxGain 168 (40 dB). The second is for the report only; its
        commands are built in memory, no file is written to configs/ and no default changes.
    h5  the same person on the same seat, chest 0.45 m, at rest. Four captures of 60 s: old chirp,
        new cfg, old, new; Enter starts each. Omron pulse rate: --pr, or typed before each run.
        Nobody else moves in the room during a run (the noise floor is read from 2-4.5 m).
    h6  ONE target exactly on the boresight at --distance (laser): a corner reflector moved a few
        millimetres to and fro, or a person sitting still. It has to move: the calibration takes
        the range bin with the most moving power in 0.2-2 m. Writes calibration.json, the file
        every radarpipe command loads (the same code as `radarpipe calibrate --recording <folder>
        --distance <m>`); a file that was there is kept as calibration.before_<time>.json, it
        belongs to the old profile. Nothing is written from a capture marked LOSSY.
    h7  a phase calibration file of this cfg (calibration/<id>.json, made by `radarpipe bp calibrate`):
        --phase-calib, else the newest file in calibration/ made with this cfg. A corner reflector 1.00 m
        in front of the radar along the boresight (laser), the room empty, reflector still. The script
        asks first which side counts as positive azimuth (--az-side left / right; the array model has no
        left or right, the result file keeps the answer), then prompts for two captures of 10 s: the
        reflector 20 deg to that side (36.4 cm) at antenna height, then 20 deg up (36.4 cm above the
        antenna centre, azimuth 0). --direct adds two more, at 10 deg (17.6 cm), for the direct phase
        method: a cross-check that is reported and does not decide. With --replay: the folders of the
        azimuth and the elevation capture, then optionally the two 10 deg ones, in this order. PASS when
        phase_calibration.geometry_check finds exactly one of the 24 geometries it tries (3 TX groups in 6
        orders, both signs of x and of z; the calibration's own is one of them) with both peaks at +20 +-5
        deg. --write-geometry (off) stores the geometry and the check in the calibration file, also when
        the check fails, as `radarpipe bp geometry-check` does; nothing is written from a capture marked
        LOSSY or of another cfg.
    h8  a session of one person made by `radarpipe recorder` with the full protocol: --session <folder>.
        Runs `radarpipe bp prepare` on it (radarpipe.bp.prepare.prepare_session, into the session's
        derived/wavebp_sbpdbp as the command does) with --phase-calib, else the newest file in calibration/
        made with the session's cfg; --no-calib runs it without (numbers only: steering means nothing). PASS
        when prepare ran to the end, every piece is qc_pass, the chest bin lies within 1 bin of the laser
        distance, the radar heart rate lies within 5 /min of the Omron pulse in >= 80 % of the pieces that
        have one and the best direction lies within 20 deg of (0, 0). A check that cannot be decided (no
        laser distance, no piece next to an Omron reading) gives numbers only.
"""
from __future__ import annotations

import argparse
from array import array
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import socket
import sys
import time

import numpy as np

from radarpipe import __version__, calibration
from radarpipe.bp import phase_calibration, prepare
from radarpipe.bp.phase_calibration import CalibrationMismatch, PhaseCalibration
from radarpipe.config import RadarConfig
from radarpipe.dsp import heart_rate, slowtime
from radarpipe.dsp.spectral import interpolate_peak, range_fft, split_tx
from radarpipe.integrity import sha256_file
from radarpipe.io.dca1000 import read_data_packet
from radarpipe.io.recording import ADC_FILE, CFG_FILE, META_FILE, Recording
from radarpipe.live.stream import Frame, FrameAssembler
from radarpipe.recorder.engine import SLOW_S, SNAPSHOT_S
from radarpipe.recorder.process import FULL_SCALE, SATURATION_LEVEL, Processor

ROOT = Path(__file__).resolve().parents[1]
CFGS = {name: ROOT / "configs" / f"{name}.cfg" for name in ("base_line", "wave_bp")}      # the project's two cfg files
CFGS["v2"] = ROOT / "configs" / "IWR6843AOP_BP_RawADC_v2_candidate.cfg"     # 2026-10-14: the raw-ADC configuration v2 (slope 100.02, 8 Msps)
CFG_LIT = CFGS["base_line"]                          # the cfg under test ("new" below); --cfg chooses the other one
CFG_SHA256 = {"base_line.cfg": "e5605a5bc4fae24ccbf60ec7b33d52196c8765d66a64f0e52bbc7e4003500950",
              "wave_bp.cfg": "38fd1fc40be04d064ca63dbc70e942ec22fff8ce1871d167f1d9891ab0d296af",
              "IWR6843AOP_BP_RawADC_v2_candidate.cfg": "138c2c3f4924b0a612e29c8f7bc966c537b90d00817a148668056dd38398fb2c"}
# the chirp of the sessions recorded on 2026-10-05 ("old" below), for the A/B test H5: built in memory
# from the cfg under test, there is no cfg file of it
OLD_PROFILE = "profileCfg 0 60 7 3 24 0 0 166 1 128 6250 0 0 158"
OLD_CHIRP = "the old chirp (166 MHz/us, 128 samples at 6.25 Msps; no cfg file)"
RESULTS, RECORDINGS = ROOT / "results" / "cfg_lit", ROOT / "recordings" / "cfg_lit"
TESTS = {"h1": (2.0, "sensorStart 5 times in a row"), "h2": (60.0, "frame loss: 3 captures of 60 s"),      # seconds per
         "h3": (5.0, "range of a reflector at a laser-measured distance"),                                # capture, what
         "h4": (10.0, "ADC level with a person at 0.40 m, rxGain 30 dB and 40 dB"),
         "h5": (60.0, "old cfg against new cfg on the same person: chest bin, SNR, heart rate"),
         "h6": (10.0, "board calibration with the new cfg"),
         "h7": (10.0, "array geometry: a corner reflector 20 deg to the side and 20 deg up (plan A2)"),
         "h8": (0.0, "bp prepare and its four numbers on a recorded session of one person (no capture)")}
RECORDED = ("h8",)                  # tests that read a session and capture nothing (0.0 s above): their result is a replay

H1_STARTS, H1_MIN_SHARE = 5, 0.95      # of the frames asked for, whole: a demo that asserts soon after sensorStart sends a few
H2_RUNS, H2_FRAMES, H2_MAX_LOSS_PERCENT = 3, 12_000, 0.1      # H2_FRAMES: 60 s at 200 frames/s; h2() takes 60 s of the cfg's own rate
H2_RUN_S, H2_LONG_S = 60.0, 600.0       # --seconds from H2_LONG_S on is the long run: one capture, saved as h2long_*.json
H3_BIN_TOLERANCE, H3_RANGE_TOLERANCE_M = 1, 0.01
LEAKAGE_M, SEARCH_MAX_M = 0.12, 3.0     # the reflector is looked for between these; nearer bins hold the TX leakage
H4_DISTANCE_M, H4_GAIN_CODES = 0.40, (158, 168)      # rxGain: the low 6 bits are the gain in dB
H5_SEAT_M = (0.40, 0.50)
CAL_MIN_SNR_DB, CAL_MIN_COHERENCE = 15.0, 0.8       # what `radarpipe calibrate` asks of the target before it saves
# the captures of H7 as (key, axis, deg of the reflector off the boresight) in the order phase_calibration.geometry_check
# takes them; the last two are the direct phase method's
H7_CAPTURES = (("az", "az", phase_calibration.CHECK_DEG), ("el", "el", phase_calibration.CHECK_DEG),
               ("az_direct", "az", phase_calibration.DIRECT_DEG), ("el_direct", "el", phase_calibration.DIRECT_DEG))
H7_SIDES = ("left", "right")       # of the boresight, seen from the radar looking out
H8_MIN_HR_SHARE = 0.8              # plan 9.3: of the pieces that have an Omron pulse
NOISE_M, NOISE_PERCENTILE = (2.0, 4.5), 10      # far bins both cfgs have (the old one ends at 5.6 m, its last
HEART_BAND_HZ, PR_WINDOW_HZ = (0.8, 3.0), 0.1   # 0.4 m lie in the roll-off of its anti-alias filter)
SETTLE_S = 1.0                   # the first second after sensorStart is left out, as `radarpipe calibrate` does
BLOCK_FRAMES = 500               # decoded at a time: 49 MB of complex samples with the new cfg
FREE_MARGIN_BYTES = 1 << 30
SNR_DEFINITION = (
    "Per range bin after the range FFT (Hann window of unit gain) of the 4 loops averaged per TX, mean over the "
    f"12 virtual channels and the frames. Noise floor N: for every bin at {NOISE_M[0]:g}-{NOISE_M[1]:g} m (both "
    "cfgs have them) half the mean squared change from one frame to the next - the power of what is new in every "
    f"frame; walls and slow movers drop out - and of these bins the {NOISE_PERCENTILE}th percentile. "
    "(a) snr_whole_db = 10 log10(mean |x|^2 of the chest bin / N): the whole reflection. "
    "(b) snr_moving_db = 10 log10(power of the chest bin after its time mean is removed / N): its moving part. "
    f"(c) heart_peak_db = 20 log10(largest line of the amplitude spectrum of the chest displacement in "
    f"{HEART_BAND_HZ[0]:g}-{HEART_BAND_HZ[1]:g} Hz / median of that band); heart_at_pr_db is the same for the "
    f"largest line within {PR_WINDOW_HZ:g} Hz of the Omron pulse rate. N is taken where the IF lies above the "
    "high-pass corners of both cfgs, so (a) and (b) carry the full attenuation of the high-pass filter at the "
    "chest's IF. They also carry the integration gain of the ADC window (samples / sample rate), which is not "
    "the receiver: at equal noise density N falls by 10 log10(window new / window old), the level of the chest "
    "bin does not change with the window. That number is printed as the expected window gain, and the two levels "
    f"are given beside (a) and (b), in dB re full scale ({FULL_SCALE}): chest_dbfs = mean |x|^2 of the chest bin, "
    "noise_dbfs = N.")


class Refused(Exception):
    """A test must not start (changed cfg, a Recorder running or not known, disk nearly full, a file or an
    option that the test cannot use: H7 and H8 name theirs)."""


class NoFrames(RuntimeError):
    """A capture or a stretch of a recording without a whole frame of samples: nothing to analyse."""


# ---------------------------------------------------------------------- what must hold before a capture
def config_sha256(config: RadarConfig) -> str:
    """The hash a session's meta.json carries (recorder.store): of the commands sent, endless frame count."""
    return hashlib.sha256(("\n".join(config.capture_commands(0)) + "\n").encode("utf-8")).hexdigest()


def old_config() -> RadarConfig:
    """The cfg under test with the old chirp, in memory only (the recording keeps the commands sent)."""
    return RadarConfig.from_commands([OLD_PROFILE if line.split()[0] == "profileCfg" else line
                                      for line in RadarConfig.from_file(CFG_LIT).commands])


def cfg_name(config: RadarConfig) -> str:
    """'new' / 'old' for the two configurations of the A/B test, else 'other' (for example another rxGain)."""
    known = {config_sha256(RadarConfig.from_file(CFG_LIT)): "new", config_sha256(old_config()): "old"}
    return known.get(config_sha256(config), "other")


def cfg_identity(config: RadarConfig) -> dict:
    """Which cfg a recording was made with, as a result file names it: the cfg file when these are its
    commands, with the sha256 of the file (none for the old chirp and for other commands, for
    example another rxGain), the hash of the commands and the summary."""
    name = cfg_name(config)
    return {"cfg": {"new": f"configs/{CFG_LIT.name}", "old": OLD_CHIRP}.get(name, "other commands than the cfg file"),
            "cfg_sha256": sha256_file(CFG_LIT) if name == "new" else None, "config_sha256": config_sha256(config),
            "summary": config.summary()}


def recorder_processes(rows: list[dict] | None = None) -> list[str]:
    """Running `radarpipe recorder` programs (rows: ProcessId / CommandLine of every process).
    Refused when Windows does not give the list: then nobody knows whether the ports are free."""
    if rows is None:
        from radarpipe.io.diagnostics import _powershell_json
        try:
            rows = _powershell_json("Get-CimInstance Win32_Process | Select-Object ProcessId, CommandLine")
            if not rows:                                 # this program is a process: an empty list is no list
                raise ValueError("PowerShell printed no process")
        except Exception as exc:                         # PowerShell missing or timed out, output that is not JSON
            raise Refused(f"the list of running programs could not be read ({type(exc).__name__}: {exc}), so it is not "
                          "known whether a Radar BP Recorder is running. No capture is started.") from exc
    return [f"pid {r['ProcessId']}: {r['CommandLine']}" for r in rows if int(r["ProcessId"]) != os.getpid()
            and re.search(r"radarpipe\S*\s+recorder\b", r.get("CommandLine") or "")]


def guard(*cfgs: Path, rows: list[dict] | None = None) -> None:
    """Refused unless every cfg file is the frozen one and no Recorder is running."""
    for cfg in cfgs:
        found = sha256_file(cfg)
        if found != CFG_SHA256[cfg.name]:
            raise Refused(f"{cfg} was changed: sha256 {found}, expected {CFG_SHA256[cfg.name]}. "
                          "The cfg must stay as it is (spec section 7).")
    running = recorder_processes(rows)
    if running:
        raise Refused("a Radar BP Recorder is running; it uses the same COM port and UDP ports 4096 / 4098. "
                      "Close it first:\n  " + "\n  ".join(running))


# ---------------------------------------------------------------------- capture (the only part that needs the device)
class _SequenceTap:
    """The data socket as dca1000.read_data_packet reads it, keeping what that function drops: the
    DCA1000 sequence number (first 4 bytes) of the datagram read last."""

    def __init__(self, sock):
        self.sock, self.sequence = sock, 0

    def recvfrom(self, size: int):
        packet, sender = self.sock.recvfrom(size)
        self.sequence = int.from_bytes(packet[:4], "little")
        return packet, sender


def memory_mb() -> dict:
    """RAM of this process (now and its peak) and what the PC has free, in MB, from Windows; {} elsewhere or on failure."""
    try:
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [(n, ctypes.c_size_t) for n in (
                "peak_set", "set", "peak_paged", "paged", "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile")]

        class Status(ctypes.Structure):
            _fields_ = [("length", wintypes.DWORD), ("load", wintypes.DWORD)] + [(n, ctypes.c_ulonglong) for n in (
                "total", "free", "page_total", "page_free", "virtual_total", "virtual_free", "extended")]

        c, s = Counters(), Status()
        c.cb, s.length = ctypes.sizeof(c), ctypes.sizeof(s)
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        kernel.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        if not kernel.K32GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(c), c.cb) or not kernel.GlobalMemoryStatusEx(ctypes.byref(s)):
            return {}
        return {"process_mb": c.set / 2 ** 20, "process_peak_mb": c.peak_set / 2 ** 20, "pc_free_mb": s.free / 2 ** 20,
                "pc_total_mb": s.total / 2 ** 20}
    except Exception:
        return {}


def sequence_numbers(sequence: list[int]) -> dict:
    """What the DCA1000 sequence numbers show. Every packet carries the count of packets sent, so a
    number that never came is a lost packet. Only between the first and the last packet seen: a loss
    before or after them shows in the byte counts alone."""
    seq = np.asarray(sequence, dtype=np.int64)
    if not len(seq):
        return {"packets": 0, "first_sequence": None, "last_sequence": None, "packets_lost": 0,
                "packets_repeated": 0, "packets_out_of_order": 0}
    unique = np.unique(seq)
    return {"packets": len(seq), "first_sequence": int(unique[0]), "last_sequence": int(unique[-1]),
            "packets_lost": int(unique[-1] - unique[0] + 1 - len(unique)), "packets_repeated": len(seq) - len(unique),
            "packets_out_of_order": int(np.count_nonzero(np.diff(seq) < 0))}


def receive(sock, config: RadarConfig, frames: int, adc_path: Path, wait_s: float = 5.0, idle_s: float = 2.0,
            sync_s: float = 1.0) -> dict:
    """UDP packets -> frames -> adc_data.bin while they arrive, until the last byte of `frames`
    frames came, the stream was silent for idle_s (wait_s before the first packet) or the time is up.

    The frames are rebuilt as the live source does it (FrameAssembler); frame k lies at byte
    k * bytes_per_frame and bytes that never came are zeros, as in a Recorder session. The file is
    synced to the disk every sync_s, so the time spent in the write calls is the disk's own speed.
    Returns the counts: frames, bytes, packets by sequence number, and the write rates."""
    bpf, expected = config.bytes_per_frame, config.bytes_per_frame * frames
    tap, asm, sequence = _SequenceTap(sock), FrameAssembler(bpf), array("q")      # 8 bytes a packet: 4 million packets in 10 minutes
    n = dict.fromkeys(("end", "ok", "lossy", "got", "rejected"), 0)
    per_minute_frames = int(60 * config.frame_rate_hz)
    minutes = [dict.fromkeys(("frames_ok", "frames_lossy", "bytes_missing", "packets", "packets_lost"), 0)
               for _ in range(-(-frames // per_minute_frames))]            # by frame index; the packets by their time of arrival
    seen, free_ram = None, []                             # the sequence number read last; the PC's free RAM at every sync
    busy = [0.0, 0.0]                                    # seconds inside write / sync calls: all of them, the longest
    first = last = None
    sock.settimeout(0.2)
    with Path(adc_path).open("wb", buffering=1 << 20) as f:

        def timed(call, *arguments) -> None:
            began = time.perf_counter()
            call(*arguments)
            took = time.perf_counter() - began
            busy[0], busy[1] = busy[0] + took, max(busy[1], took)

        def sync() -> None:
            f.flush()
            os.fsync(f.fileno())

        def store(ready: list[Frame]) -> None:
            for frame in ready:
                if frame.index >= frames:
                    continue
                if frame.index != n["end"]:              # frames the assembler gave up on stay a hole of zeros
                    f.seek(frame.index * bpf)
                timed(f.write, frame.data)
                n["end"] = frame.index + 1
                n["lossy" if frame.missing else "ok"] += 1
                n["got"] += bpf - frame.missing
                minute = minutes[frame.index // per_minute_frames]
                minute["frames_lossy" if frame.missing else "frames_ok"] += 1
                minute["bytes_missing"] += frame.missing

        began = synced = time.perf_counter()
        deadline = began + frames / config.frame_rate_hz + wait_s
        while time.perf_counter() < deadline and asm.high < expected:
            try:
                packet = read_data_packet(tap)
            except socket.timeout:
                if time.perf_counter() - (last or began) > (idle_s if last else wait_s):
                    break
                continue
            if packet is None:                           # not from the DCA1000 or malformed
                n["rejected"] += 1
                continue
            last = time.perf_counter()
            first = first or last
            sequence.append(tap.sequence)
            minute = minutes[min(int((last - first) // 60), len(minutes) - 1)]
            minute["packets"] += 1
            if seen is not None and tap.sequence > seen + 1:
                minute["packets_lost"] += tap.sequence - seen - 1
            seen = tap.sequence if seen is None else max(seen, tap.sequence)
            asm.add(*packet)
            store(asm.pop_ready())
            if last - synced >= sync_s:
                timed(sync)
                synced = last
                free_ram.append(memory_mb().get("pc_free_mb"))
        store(asm.pop_ready(flush=True))
        timed(sync)
        done = time.perf_counter()
    written = (n["ok"] + n["lossy"]) * bpf
    for k, minute in enumerate(minutes):                 # frames that never came: all their bytes are missing
        asked = min(per_minute_frames, frames - k * per_minute_frames)
        minute["frames_skipped"] = asked - minute["frames_ok"] - minute["frames_lossy"]
        minute["bytes_missing"] += minute["frames_skipped"] * bpf
        minute["loss_percent"] = 100.0 * (asked - minute["frames_ok"]) / asked
    memory, free_ram = memory_mb(), [v for v in free_ram if v is not None]
    return {"per_minute": minutes, "process_ram_mb": memory.get("process_mb"), "process_ram_peak_mb": memory.get("process_peak_mb"),
            "pc_ram_free_min_mb": min(free_ram) if free_ram else memory.get("pc_free_mb"), "pc_ram_total_mb": memory.get("pc_total_mb"),
            "frames_requested": frames, "frames_complete": n["end"], "frames_ok": n["ok"], "frames_lossy": n["lossy"],
            "frames_skipped": asm.skipped_frames, "bytes_expected": expected, "bytes_received": n["got"],
            "bytes_missing": expected - n["got"], "late_bytes": asm.late_bytes, "rejected_packets": n["rejected"],
            **sequence_numbers(sequence),
            "first_packet_s": None if first is None else round(first - began, 3),
            "receive_time_s": None if first is None else round(last - first, 3),
            "needed_mb_s": bpf * config.frame_rate_hz / 1e6,
            "file_mb_s": None if first is None else written / 1e6 / (done - first),
            "disk_mb_s": written / 1e6 / busy[0] if busy[0] > 0 and written else None,
            "write_busy_s": round(busy[0], 3), "longest_write_ms": round(busy[1] * 1e3, 1)}


def finish(path: Path, config: RadarConfig, commands: list[str], stats: dict) -> Recording:
    """config_used.cfg and meta.json beside adc_data.bin: the folder is an ordinary radarpipe recording."""
    (path / CFG_FILE).write_text("\n".join(commands) + "\n", encoding="utf-8")
    meta = {**stats, "config_summary": config.summary(), "config_sha256": config_sha256(config),
            "source": "scripts/hw_test_lit.py", "time": datetime.now().isoformat(timespec="seconds")}
    (path / META_FILE).write_text(json.dumps(_plain(meta), indent=2), encoding="utf-8")
    return Recording.load(path)


def capture(config: RadarConfig, frames: int, path: Path, port: str = "COM4", packet_delay_us: int = 25,
            log=print) -> Recording:
    """One finite capture into the new folder `path`. The bring-up is io.capture.start_stream, the
    one `radarpipe record` and the Recorder use; then receive() instead of receive_packets, which
    keeps neither the sequence numbers nor a per-frame count and holds the whole capture in memory.
    Raises what the bring-up raises: OSError (UDP ports), serial.SerialException (COM port),
    DCA1000Error (no answer to a command), RadarCLIError (no boot banner, a command refused,
    sensorStart without "Done")."""
    from radarpipe.io.capture import CaptureOptions, start_stream
    from radarpipe.io.dca1000 import DCA1000, open_data_socket
    from radarpipe.io.radar_cli import RadarCLI
    options = CaptureOptions(cli_port=port, packet_delay_us=packet_delay_us)
    commands = config.capture_commands(frames)
    path.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(path.parent).free
    if free < config.bytes_per_frame * frames + FREE_MARGIN_BYTES:
        raise Refused(f"{free / 1e9:.1f} GB free under {path.parent}: this capture needs "
                      f"{config.bytes_per_frame * frames / 1e9:.2f} GB and 1 GB must stay free")
    began = time.perf_counter()
    data_sock = open_data_socket()
    try:
        with DCA1000() as dca, RadarCLI(options.cli_port) as cli:
            try:
                firmware = start_stream(dca, cli, data_sock, commands, options, log)
                start_s = time.perf_counter() - began
                path.mkdir()
                stats = receive(data_sock, config, frames, path / ADC_FILE)
            finally:
                cli.send("sensorStop", 0.5)
                dca.stop_record()
    finally:
        data_sock.close()
    return finish(path, config, commands, {**stats, "firmware": firmware, "start_s": round(start_s, 2),
                                           "packet_delay_us": packet_delay_us})


def _try_capture(config: RadarConfig, frames: int, path: Path, args) -> tuple[Recording | None, dict]:
    """capture() for the tests that count failures: (recording or None, {error, took_s, log})."""
    lines, began = [], time.perf_counter()
    try:
        rec, error = capture(config, frames, path, args.port, args.packet_delay, lines.append), None
    except Refused:
        raise
    except Exception as exc:                             # every way a start can fail is a result here, not a crash
        first = exc.__context__
        error = f"{type(exc).__name__}: {exc}" + (f" (after {type(first).__name__}: {first})" if first else "")
        rec, error = None, " / ".join(error.splitlines())    # one line: the firmware's answer has line breaks
    return rec, {"error": error, "took_s": round(time.perf_counter() - began, 2), "log": lines}


# ---------------------------------------------------------------------- analysis (recordings only, no device)
def _span(rec: Recording, span) -> tuple[int, int]:
    """(start, stop) frames of --span START_S STOP_S; the whole recording without it."""
    if not span:
        return 0, rec.num_frames
    fs = rec.config.frame_rate_hz
    return max(0, int(span[0] * fs)), min(rec.num_frames, int(span[1] * fs))


def channel_blocks(rec: Recording, bins: int, start: int, stop: int):
    """Virtual channels [frame, tx * rx, bin] of frames start .. stop-1, the first `bins` range bins,
    block by block (a minute of the new cfg is 1.2 GB as complex samples). The loops of each TX are
    averaged before the range FFT, as recorder.process does."""
    cfg = rec.config
    for k in range(start, stop, BLOCK_FRAMES):
        adc = rec.cube(slice(k, min(stop, k + BLOCK_FRAMES)))
        yield range_fft(split_tx(adc, cfg.chirps_per_loop).mean(axis=1), bins).reshape(len(adc), -1, bins)


def start_numbers(rec: Recording) -> dict:
    """H1: did this start deliver its frames - at least H1_MIN_SHARE of them whole, a stream that
    ends soon after sensorStart is a failed start - and how long did it take (the capture's meta.json)."""
    meta = rec.meta
    ok = meta.get("frames_ok", rec.num_frames if not meta.get("bytes_missing") else 0)
    asked = meta.get("frames_requested", rec.num_frames)
    return {"recording": str(rec.path), "delivered": 0 < ok >= H1_MIN_SHARE * asked, "frames_ok": ok,
            "frames_requested": asked, "start_s": meta.get("start_s"),
            "first_packet_s": meta.get("first_packet_s"), "firmware": meta.get("firmware")}


def loss_numbers(rec: Recording) -> dict:
    """H2: what a capture lost, from its meta.json. capture() above writes every number; a Recorder
    session has the frame counts but no sequence numbers; `radarpipe record` counts missing bytes
    only, so its damaged frames are the fewest that these bytes can be (`counted_per_frame` false).

    A Recorder session (recorder.store) is asked for every frame up to the last one it wrote,
    received + skipped, so each damaged or skipped frame is a lost one. Its frames_expected, the
    count by the PC clock from the first frame written, is used where it is larger: in the sessions
    of 2026-10-05 it lies 15-18 frames below the frames received and would hide as many damaged ones."""
    meta, bpf, in_file = rec.meta, rec.config.bytes_per_frame, rec.num_frames
    wanted = meta.get("frames_requested") or meta.get("frames_expected") or in_file
    missing = meta.get("bytes_missing", 0)
    counted = "frames_ok" in meta or "frames_received" in meta
    if "frames_ok" in meta:
        ok = meta["frames_ok"]
    elif counted:
        ok = meta["frames_received"] - meta.get("lossy_frames", 0)
        wanted = max(wanted, meta["frames_received"] + meta.get("frames_skipped", 0))
    else:
        ok = in_file - -(-missing // bpf)
    lost = max(wanted - ok, 0)
    return {"recording": str(rec.path), "frames_requested": wanted, "frames_ok": ok, "frames_lost": lost,
            "loss_percent": 100.0 * lost / wanted if wanted else 100.0, "counted_per_frame": counted,
            "frames_damaged": meta.get("frames_lossy", meta.get("lossy_frames")), "frames_skipped": meta.get("frames_skipped"),
            "gaps": len(meta["gaps"]) if "gaps" in meta else None,      # stretches of a session without any frame
            "packets": meta.get("packets"), "packets_lost": meta.get("packets_lost"), "bytes_missing": missing,
            "needed_mb_s": bpf * rec.config.frame_rate_hz / 1e6, "file_mb_s": meta.get("file_mb_s"),
            "disk_mb_s": meta.get("disk_mb_s"), "longest_write_ms": meta.get("longest_write_ms"),
            "per_minute": meta.get("per_minute"), "process_ram_peak_mb": meta.get("process_ram_peak_mb"),
            "pc_ram_free_min_mb": meta.get("pc_ram_free_min_mb"), "pc_ram_total_mb": meta.get("pc_ram_total_mb")}


def capture_numbers(rec: Recording, start: int = 0, stop: int | None = None) -> dict:
    """H3 to H6: what the capture under analysis lost (loss_numbers: of the whole recording, also
    when a stretch of it is analysed) and `lossy`: more than the H2 limit, so no PASS can rest on
    it. NoFrames when there is nothing to analyse: no whole frame, or every word of the stretch
    is zero (bytes that never came are zeros in adc_data.bin)."""
    cfg, loss = rec.config, loss_numbers(rec)
    stop = rec.num_frames if stop is None else stop
    filled = any(np.fromfile(rec.path / ADC_FILE, dtype="<i2", count=min(BLOCK_FRAMES, stop - k) * cfg.bytes_per_frame // 2,
                             offset=k * cfg.bytes_per_frame).any() for k in range(start, stop, BLOCK_FRAMES))
    if not filled or loss["frames_ok"] <= 0:
        raise NoFrames(f"{rec.path}: no whole frame to analyse (frames {loss['frames_ok']}/{loss['frames_requested']} whole"
                       + ("" if filled else "; no frame in the file or the stretch" if stop <= start else
                          f"; every 16-bit word of the {stop - start} frames is zero") + ")")
    return {**loss, "lossy": loss["loss_percent"] > H2_MAX_LOSS_PERCENT}


def static_reflection(rec: Recording, distance_m: float, start: int = 0, stop: int | None = None) -> dict:
    """H3: range bin and fine range of the strongest reflection that does not move. Per virtual
    channel the frames are averaged first (what moves or is noise drops out), then the power of the
    12 channels. The bins nearer than LEAKAGE_M hold the TX leakage and are not searched, and the
    peak is a local maximum (the skirt of the leakage is not one). Fine range: parabola through the
    log power of the peak and its neighbours, minus the range bias of the active calibration."""
    cfg, res = rec.config, rec.config.range_resolution_m
    stop = rec.num_frames if stop is None else stop
    lo, hi = cfg.bin_gate(LEAKAGE_M, SEARCH_MAX_M, first=1)
    total = sum(block.sum(axis=0) for block in channel_blocks(rec, cfg.num_range_bins, start, stop))    # all bins: the mirror bin below
    profile = (np.abs(total / max(stop - start, 1)) ** 2).mean(axis=0)
    peaks = sorted((k for k in range(lo, hi + 1) if profile[k - 1] <= profile[k] > profile[k + 1]),
                   key=lambda k: -profile[k]) or [lo + int(np.argmax(profile[lo:hi + 1]))]
    b, bias = peaks[0], calibration.active().range_bias_m
    fine = interpolate_peak(np.log(profile + 1e-30), b) * res - bias
    expected = cfg.range_bin(distance_m)
    mirror = cfg.num_range_bins - b      # where the reflector would stand with I and Q exchanged (the negative beat frequency)
    return {"recording": str(rec.path), "frames": stop - start, "laser_m": distance_m,
            "expected_bin_exact": distance_m / res, "mirror_bin": mirror, "mirror_db_below_peak": _db(profile[b] / profile[mirror]),
            "ignored_bins": [0, lo - 1], "searched_m": [lo * res, hi * res],
            "peak_bin": b, "peak_bin_range_m": b * res, "expected_bin": expected,
            "peak_dbfs": _db(profile[b] / FULL_SCALE ** 2), "range_bias_m": bias, "fine_range_m": fine,
            "fine_minus_laser_m": fine - distance_m,
            "next_peaks": [{"bin": k, "range_m": k * res, "db_below_peak": _db(profile[b] / profile[k])} for k in peaks[1:3]],
            "bin_ok": abs(b - expected) <= H3_BIN_TOLERANCE, "range_ok": abs(fine - distance_m) <= H3_RANGE_TOLERANCE_M}


def rx_gain(config: RadarConfig) -> int:
    """The rxGain code of profileCfg (its last field); the gain in dB is code & 63."""
    return int(next(line.split()[14] for line in config.commands if line.split()[0] == "profileCfg"))


def with_rx_gain(config: RadarConfig, code: int) -> RadarConfig:
    """The same configuration with another rxGain, in memory only: nothing is written to configs/,
    the recording keeps the commands that were sent (config_used.cfg)."""
    return RadarConfig.from_commands([" ".join(line.split()[:14] + [str(code)]) if line.split()[0] == "profileCfg"
                                      else line for line in config.commands])


def adc_levels(rec: Recording, start: int = 0, stop: int | None = None) -> dict:
    """H4: the stored 16-bit words against their limits. Counted on the raw int16 stream: words at
    or beyond the Recorder's clipping level (recorder.process.SATURATION_LEVEL), words exactly at
    the two limit codes, and the largest |I| or |Q| of every RX in dBFS (full scale 32768)."""
    cfg, path = rec.config, rec.path / ADC_FILE
    stop = rec.num_frames if stop is None else stop
    words, per_rx = cfg.bytes_per_frame // 2, cfg.bytes_per_frame // 2 // cfg.chirps_per_frame // cfg.num_rx
    peak, clipped, at_min, at_max = np.zeros(cfg.num_rx, np.int64), 0, 0, 0
    for k in range(start, stop, BLOCK_FRAMES):
        raw = np.fromfile(path, dtype="<i2", count=min(BLOCK_FRAMES, stop - k) * words, offset=k * cfg.bytes_per_frame)
        size = np.abs(raw.astype(np.int32))
        clipped += int(np.count_nonzero(size >= SATURATION_LEVEL))
        at_min, at_max = at_min + int(np.count_nonzero(raw == -FULL_SCALE)), at_max + int(np.count_nonzero(raw == FULL_SCALE - 1))
        peak = np.maximum(peak, size.reshape(-1, cfg.chirps_per_frame, cfg.num_rx, per_rx).max(axis=(0, 1, 3)))
    code = rx_gain(cfg)
    return {"recording": str(rec.path), "frames": stop - start, "rx_gain_code": code, "rx_gain_db": code & 63,
            "words": (stop - start) * words, "clipping_level": SATURATION_LEVEL, "clipped": clipped,
            "at_minus_32768": at_min, "at_plus_32767": at_max, "peak_counts": [int(p) for p in peak],
            "peak_dbfs": [_db((p / FULL_SCALE) ** 2) for p in peak]}


def follow_chest(rec: Recording, start: int, stop: int) -> dict:
    """The chest bin as the Recorder chooses it: the frames go through recorder.process.Processor
    (its range gate, its rule) with a snapshot every 0.25 s and slow() every 2 s, as the Recorder's
    engine runs it. The bin is the one held for most of the stretch; the fine range is the
    Recorder's distance to the chest (to a fraction of a bin, minus the range bias)."""
    cfg, res = rec.config, rec.config.range_resolution_m
    processor = Processor(cfg)
    processor.active = True
    bpf, block, every = cfg.bytes_per_frame, max(1, int(SNAPSHOT_S * cfg.frame_rate_hz)), int(SLOW_S / SNAPSHOT_S)
    bins, fine = [], []
    with (rec.path / ADC_FILE).open("rb") as f:
        f.seek(start * bpf)
        for n, first in enumerate(range(start, stop, block)):
            data = f.read(min(block, stop - first) * bpf)
            processor.push([Frame(first + k, data[k * bpf:(k + 1) * bpf], 0) for k in range(len(data) // bpf)])
            if n % every == every - 1:
                processor.slow()
            snap = processor.snapshot()
            if snap is not None and snap.bin >= 0:
                bins.append(snap.bin)
                fine.append(snap.fine_m)
    (lo, hi), seat = processor.gate, [cfg.range_bin(m) for m in H5_SEAT_M]
    out = {"gate_m": [lo * res, hi * res], "seat_bins": seat, "bin": None}
    if bins:
        values, counts = np.unique(bins, return_counts=True)
        b = int(values[np.argmax(counts)])
        there = [m for m, k in zip(fine, bins) if k == b and np.isfinite(m)]
        out.update({"bin": b, "bin_range_m": b * res, "bin_share": float(counts.max() / len(bins)),
                    "bin_changes": int(np.count_nonzero(np.diff(bins))), "in_seat": seat[0] <= b <= seat[1],
                    "fine_range_m": float(np.median(there)) if there else None})
    return out


def heart_band(displacement_mm: np.ndarray, fs: float, pr: float | None = None) -> dict:
    """(c) of SNR_DEFINITION: the largest line of the displacement spectrum in the heart band
    against the band's median, and where it is; with an Omron pulse rate also the line beside it."""
    x = displacement_mm - displacement_mm.mean()
    n = max(8192, 1 << int(np.ceil(np.log2(4 * len(x)))))
    spectrum = np.abs(np.fft.rfft(x * np.hanning(len(x)), n))
    freqs = np.fft.rfftfreq(n, 1 / fs)
    band = (freqs >= HEART_BAND_HZ[0]) & (freqs <= HEART_BAND_HZ[1])
    floor, k = float(np.median(spectrum[band])), np.flatnonzero(band)[np.argmax(spectrum[band])]
    out = {"heart_peak_db": _db((spectrum[k] / floor) ** 2), "heart_peak_bpm": float(60 * freqs[k]), "heart_at_pr_db": None}
    near = band & (np.abs(freqs - pr / 60) <= PR_WINDOW_HZ) if pr else None
    if near is not None and near.any():
        out["heart_at_pr_db"] = _db((spectrum[near].max() / floor) ** 2)
    return out


def chest_numbers(rec: Recording, pr: float | None = None, start: int = 0, stop: int | None = None) -> dict:
    """H5, one run: the chest bin chosen automatically and whether it is on the seat, the SNR of
    that bin (SNR_DEFINITION), and the radar heart rate (dsp.heart_rate, resting band, the whole
    run) against the Omron pulse rate."""
    cfg, fs = rec.config, rec.config.frame_rate_hz
    stop = rec.num_frames if stop is None else stop
    out = {"recording": str(rec.path), "cfg": cfg_name(cfg), "summary": cfg.summary(), "frames": stop - start,
           "pr_bpm": pr, **follow_chest(rec, start, stop)}
    b, settle = out["bin"], int(SETTLE_S * fs)
    if b is None:                                        # too short, or nothing moves inside the gate
        return out
    if stop - start < settle + 3:                        # the bin was chosen at the end of the second that is left out
        raise NoFrames(f"{rec.path}: {stop - start} frames, too few after the first {SETTLE_S:g} s that is left out")
    lo, hi = cfg.bin_gate(*NOISE_M)
    channels = np.concatenate(list(channel_blocks(rec, hi + 1, start, stop)))[settle:]
    whole, moving = (np.abs(channels) ** 2).mean(axis=(0, 1)), slowtime.moving_power(channels)
    steps = (np.abs(np.diff(channels[:, :, lo:hi + 1], axis=0)) ** 2).mean(axis=(0, 1)) / 2      # per far bin
    noise = float(np.percentile(steps, NOISE_PERCENTILE))
    displacement = slowtime.site_signal(channels[:, :, b], cfg.wavelength_m)[3]
    first, last = heart_rate.body_bins(b, channels.shape[2])
    heart = heart_rate.estimate(channels[:, :, first:last], fs, cfg.wavelength_m, band=heart_rate.RESTING_BAND_HZ) \
        if len(channels) >= heart_rate.STFT_S * fs else None         # shorter than one of its windows: no rate
    hr = None if heart is None else heart.bpm
    out.update({"noise_bins": [lo, hi], "noise_dbfs": _db(noise / FULL_SCALE ** 2),
                "chest_dbfs": _db(whole[b] / FULL_SCALE ** 2), "snr_whole_db": _db(whole[b] / noise),
                "snr_moving_db": _db(moving[b] / noise), **heart_band(displacement, fs, pr),
                "displacement_pp_mm": float(np.ptp(displacement)), "hr_bpm": hr,
                "hr_minus_pr": None if hr is None or pr is None else hr - pr})
    return out


def window_gain() -> dict:
    """H5: what the ADC window alone puts into `new - old` of SNR (a) and (b). The noise per range
    bin falls with the length of the window (samples / sample rate) at equal noise density, the
    level of a reflector does not: 10 log10(window new / window old), from the two configurations,
    and the part of it that the FFT length makes (10 log10 of the ratio of the samples)."""
    old, new = old_config(), RadarConfig.from_file(CFG_LIT)
    old_us, new_us = (1e6 * c.num_samples / c.sample_rate_hz for c in (old, new))
    return {"old_window_us": old_us, "new_window_us": new_us, "expected_db": _db(new_us / old_us),
            "fft_length_db": _db(new.num_samples / old.num_samples)}


def calibrate(rec: Recording, distance_m: float, save: Path, start: int = 0, stop: int | None = None,
              lossy: bool = False) -> dict:
    """H6: the board calibration of `radarpipe calibrate` (calibration.estimate on the virtual
    channels without the first second, saved only for a strong single reflector) on a recording of
    the new cfg. The note of the saved file names the cfg; a file already at `save` is kept beside it.
    Nothing is saved from a `lossy` capture (capture_numbers): the numbers are reported, the file stays."""
    cfg = rec.config
    stop, settle = rec.num_frames if stop is None else stop, int(SETTLE_S * cfg.frame_rate_hz)
    if stop - start < settle + 3:
        raise NoFrames(f"{rec.path}: {max(stop - start, 0)} frames, too few after the first {SETTLE_S:g} s that is left out")
    channels = np.concatenate(list(channel_blocks(rec, cfg.num_range_bins, start, stop)))
    cal, seen = calibration.estimate(channels[settle:], cfg, distance_m)
    strong = seen["snr_db"] >= CAL_MIN_SNR_DB and seen["coherence"] >= CAL_MIN_COHERENCE
    name = cfg_name(cfg)
    out = {"recording": str(rec.path), "cfg": name, "calibration_config_sha256": config_sha256(cfg),      # of the commands
           "calibration_cfg_sha256": CFG_SHA256[CFG_LIT.name] if name == "new" else None,                # of the cfg file
           "laser_m": distance_m, "target_bin": seen["bin"], "measured_range_m": seen["measured_range_m"],
           "snr_db": seen["snr_db"], "coherence": seen["coherence"], "azimuth_before_deg": seen["azimuth_before_deg"],
           "elevation_before_deg": seen["elevation_before_deg"], "range_bias_m": cal.range_bias_m,
           "phase_deg": cal.phase_deg, "target_ok": bool(strong), "calibration_file": None,
           "calibration_sha256": None, "kept_previous": None}
    if strong and name == "new" and not lossy:
        save = Path(save)
        if save.exists():                                # it belongs to the profile used until now
            kept = save.with_name(f"{save.stem}.before_{datetime.now():%Y%m%d_%H%M%S}{save.suffix}")
            shutil.copy2(save, kept)
            out["kept_previous"] = str(kept)
        note = f"from {rec.path.name}, target assumed on boresight; cfg {CFG_LIT.name}, commands sha256 " \
               f"{out['calibration_config_sha256'][:12]}"
        calibration.Calibration(cal.range_bias_m, cal.phase_deg, note).save(save)
        out.update({"calibration_file": str(save), "calibration_sha256": sha256_file(save)})
    return out


def calibration_in_use(path: Path, results: Path) -> dict:
    """The calibration file the range reports use, and whether it is the one the newest H6 result
    that saved a file wrote for the new cfg (an H6 run that saved nothing left the file as it was).
    Any other file is taken as one of the old profile."""
    cal = calibration.active()
    out = {"file": None, "range_bias_m": cal.range_bias_m, "note": cal.note, "from_h6_of_new_cfg": False}
    if Path(path).exists() and not cal.identity:
        saved = newest_result("h6", results, lambda r: r.get("calibration_sha256")) or {}
        out.update({"file": str(path), "sha256": sha256_file(path),
                    "from_h6_of_new_cfg": saved.get("calibration_sha256") == sha256_file(path)})
    return out


def phase_calibration_file(path: Path | None, folder: Path, sha: str) -> tuple[Path, PhaseCalibration]:
    """The phase calibration (bp.phase_calibration, not calibration.json) that H7 and H8 use: the file
    `path`, else the newest file in `folder` that was measured with the radar configuration `sha`
    (files there that are no phase calibration are passed over). Refused when there is none."""
    if path is not None:
        try:
            return Path(path), PhaseCalibration.load(path)
        except (KeyError, TypeError, ValueError) as exc:         # JSON of another kind, for example calibration.json
            raise Refused(f"{path} is not a phase calibration file ({type(exc).__name__}: {exc})") from exc
    for found in sorted(Path(folder).glob("*.json"), key=lambda p: (p.stat().st_mtime, p.name), reverse=True):
        try:
            calib = PhaseCalibration.load(found)
        except (KeyError, TypeError, ValueError):
            continue
        if calib.cfg_sha256 == sha:
            return found, calib
    raise Refused(f"no phase calibration of the radar configuration {sha[:12]}... in {folder}: measure one with "
                  "`radarpipe bp calibrate --recording <reflector 1.00 m ahead>` or name a file with --phase-calib")


def reflector_offset_m(deg: float) -> float:
    """How far from the boresight a reflector REFLECTOR_M in front of the radar stands at `deg` off it:
    0.364 m at 20 deg, 0.176 m at 10 deg (plan A2)."""
    return phase_calibration.REFLECTOR_M * math.tan(math.radians(deg))


def reflector_prompt(axis: str, deg: float, side: str | None = None) -> str:
    """What the operator is told before an H7 capture: where the corner reflector goes. axis "az": `deg`
    to the `side` that counts as positive azimuth, at antenna height; axis "el": `deg` above the
    antenna centre, in the vertical plane through the boresight (azimuth 0)."""
    offset = f"{100 * reflector_offset_m(deg):.1f} cm"
    where = (f"{offset} to the {side} of the boresight (positive azimuth), at the height of the antenna centre"
             if axis == "az" else f"{offset} above the height of the antenna centre, in the vertical plane through the boresight")
    return (f"Corner reflector {phase_calibration.REFLECTOR_M:.2f} m in front of the radar (laser, along the boresight), {where}: "
            f"{deg:g} deg {'azimuth' if axis == 'az' else 'elevation'}. Room empty, reflector still. Press Enter ... ")


def _ask_side() -> str:
    """The side of the boresight that counts as positive azimuth. The array model has no left or
    right: the reflector of the +20 deg capture goes to the side the operator names, and the result
    file keeps it."""
    while True:
        typed = input("Which side of the boresight, seen from the radar looking out, shall count as positive azimuth? "
                      f"The azimuth reflector goes there ({' / '.join(H7_SIDES)}) ... ").strip().lower()
        if typed in H7_SIDES:
            return typed
        print("  " + " or ".join(H7_SIDES))


def h8_numbers(summary: dict | None) -> dict:
    """H8: the numbers of the plan from what prepare.prepare_session returned (None: it did not run to
    the end) and whether each holds. counts = summary["qc"]["h8"], how many of the pieces that can be
    decided pass each check. A check holds when all of them pass; the heart rate when H8_MIN_HR_SHARE of
    the pieces that have an Omron pulse do. None where nothing could be decided (no piece, no laser
    distance, no piece next to an Omron reading)."""
    none = {"ok": 0, "of": 0}
    counts = summary["qc"]["h8"] if summary else dict.fromkeys(("qc_pass", "chest_bin", "hr", "direction"), none)
    every = lambda share: None if not share["of"] else share["ok"] == share["of"]
    hr = counts["hr"]
    return {"counts": counts,
            "holds": {"prepare": summary is not None, "qc_pass": every(counts["qc_pass"]),
                      "chest_bin": every(counts["chest_bin"]),
                      "hr": None if not hr["of"] else hr["ok"] >= H8_MIN_HR_SHARE * hr["of"],
                      "direction": every(counts["direction"])}}


# ---------------------------------------------------------------------- the eight tests
def _stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _say_cfg(rec: Recording) -> None:
    """One line: which cfg a replayed recording was made with."""
    made = cfg_identity(rec.config)
    print(f"replay {rec.path}: recorded with {made['cfg']} (commands sha256 {made['config_sha256'][:12]}; {made['summary']})")


def _replayed(args) -> list[tuple[Recording, int, int]]:
    """The folders of --replay with the frames of --span, and a line that says which cfg each was made with."""
    out = [(rec, *_span(rec, args.span)) for rec in map(Recording.load, args.replay)]
    for rec, _, _ in out:
        _say_cfg(rec)
    return out


def _own_loss(rec: Recording, start: int, stop: int) -> dict:
    """capture_numbers() of a capture of H3 to H6, said in one line (and a second one when it is lossy)."""
    c = capture_numbers(rec, start, stop)
    known = "" if c["counted_per_frame"] else " (at least: only missing bytes were counted)" if "bytes_missing" in rec.meta \
        else " (the frames in the file: its meta.json holds no count of what was lost)"
    print(f"capture {rec.path.name}: frames {c['frames_ok']}/{c['frames_requested']} whole, lost {c['frames_lost']} = "
          f"{c['loss_percent']:.3f} %{known}; packets lost by DCA1000 sequence number {_text(c['packets_lost'])}; bytes missing "
          f"{c['bytes_missing']}" + ("" if (start, stop) == (0, rec.num_frames) else
                                    f" (the whole recording; analysed are its frames {start} to {stop - 1})"))
    if c["lossy"]:
        print(f"   LOSSY CAPTURE: more than {H2_MAX_LOSS_PERCENT} % of its frames lost (the H2 limit). The numbers below come "
              "from a damaged capture; no PASS from it.")
    return c


def _verdict(passed: bool | None, row: str, cfgs: list[str], captures: list[dict] = ()) -> tuple[bool | None, str]:
    """What a test may claim, and its report row. The criteria are those of the new cfg: with a
    recording of another one (cfgs: cfg_name of every recording the verdict rests on; only a replay
    has such) there are numbers only. A capture that lost more than the H2 limit gives no PASS.
    Both are marked at the head of the row."""
    lossy = [f"capture {k} lost {c['loss_percent']:.3f} % of its frames" for k, c in enumerate(captures, 1) if c["lossy"]]
    other = " and ".join({"old": OLD_CHIRP, "other": "other commands than the cfg file"}[name]
                         for name in sorted(set(cfgs) - {"new"}))
    if lossy:
        passed, row = (None if passed else passed), f"LOSSY CAPTURE ({'; '.join(lossy)}; limit {H2_MAX_LOSS_PERCENT} %): {row}"
    if other:
        print(f"recorded with {other}, not with {CFG_LIT.name}: numbers only, neither PASS nor FAIL of the new cfg")
        passed, row = None, f"NOT {CFG_LIT.name} (recorded with {other}), numbers only: {row}"
    return passed, row


def _record(args, config: RadarConfig, name: str) -> Recording:
    """--seconds of `config` into the recordings folder (H3 to H6: a capture that fails ends the test)."""
    return capture(config, int(args.seconds * config.frame_rate_hz), args.recordings / name, args.port, args.packet_delay)


def _ask_pr(prompt: str, previous: float | None, fixed: bool) -> float | None:
    """Wait for Enter; unless --pr fixed it, a number typed here is the Omron pulse rate from now on."""
    while True:
        typed = input(prompt).strip()
        if fixed or not typed:
            return previous
        try:
            return float(typed)
        except ValueError:
            print("  a number such as 72, or only Enter")


def _captures(args, test: str, count: int):
    """The runs of H1 / H2 one by one: (recording or None, {error, took_s, log}, frames asked for).
    The folders of --replay, or `count` captures with the new cfg; a capture that fails is a run."""
    if args.replay:
        yield from ((rec, {"error": None}, None) for rec, _, _ in _replayed(args))
        return
    guard(CFG_LIT)
    config, stamp = RadarConfig.from_file(CFG_LIT), _stamp()
    frames = int(args.seconds * config.frame_rate_hz)
    for k in range(1, count + 1):
        print(f"capture {k} of {count}: {args.seconds:g} s ...")
        yield (*_try_capture(config, frames, args.recordings / f"{test}_{stamp}_run{k}", args), frames)


def h1(args) -> dict:
    criterion = f"{H1_STARTS} starts in a row, every one delivers at least {100 * H1_MIN_SHARE:.0f} % of its frames whole"
    runs, cfgs = [], []
    for k, (rec, how, frames) in enumerate(_captures(args, "h1", args.starts), 1):
        r = {**(start_numbers(rec) if rec else {"recording": None, "delivered": False, "frames_ok": 0,
                                                "frames_requested": frames, "start_s": None}), **how}
        runs.append(r)
        cfgs += [cfg_name(rec.config)] if rec else []
        print(f"start {k}: {'frames' if r['delivered'] else 'TOO FEW FRAMES' if r['frames_ok'] else 'NO FRAMES'} "
              f"{r['frames_ok']}/{r['frames_requested']}, bring-up until sensorStart answered {_text(r['start_s'], '.2f')} s"
              + (f", error: {r['error']}" if r["error"] else ""))
        for line in r.get("log", []):
            print(f"         {line}")
    good, times = sum(r["delivered"] for r in runs), [r["start_s"] for r in runs if r["start_s"] is not None]
    row = (f"{good}/{len(runs)} starts delivered >= {100 * H1_MIN_SHARE:.0f} % of their frames (whole frames "
           + ", ".join(f"{r['frames_ok']}/{r['frames_requested']}" for r in runs) + ")"
           + (f"; start {min(times):.1f}-{max(times):.1f} s" if times else ""))
    errors = [r["error"] for r in runs if r["error"]]
    passed, row = _verdict(good == len(runs) >= H1_STARTS, "; ".join([row, *errors]), cfgs)
    return {"criterion": criterion, "passed": passed, "row": row, "starts": len(runs), "starts_with_frames": good,
            "runs": runs, "recordings": [r["recording"] for r in runs if r["recording"]]}


def h2(args) -> dict:
    long = not args.replay and args.seconds >= H2_LONG_S                # the long run: one capture of --seconds
    fps = RadarConfig.from_file(CFG_LIT).frame_rate_hz
    need_runs, need_frames = (1, int(args.seconds * fps)) if long else (H2_RUNS, int(H2_RUN_S * fps))     # from the cfg under test
    criterion, runs = f"{need_runs} run{'s' * (need_runs > 1)} of {need_frames} frames, each run loses <= {H2_MAX_LOSS_PERCENT} % of its frames", []
    rate = lambda v: "not recorded" if v is None else f"{v:.2f} MB/s"
    cfgs = []
    for k, (rec, how, frames) in enumerate(_captures(args, "h2long" if long else "h2", 1 if long else args.runs), 1):
        r = {**(loss_numbers(rec) if rec else {"recording": None, "frames_requested": frames, "frames_ok": 0,
                                               "frames_lost": frames, "loss_percent": 100.0}), **how}
        runs.append(r)
        if rec is None:
            print(f"run {k}: no capture, error: {r['error']}")
            continue
        cfgs.append(cfg_name(rec.config))
        print(f"run {k}: frames {r['frames_ok']}/{r['frames_requested']}, lost {r['frames_lost']} = {r['loss_percent']:.3f} %"
              + ("" if r["counted_per_frame"] else " (at least: only missing bytes were counted)")
              + ("" if r["frames_damaged"] is None else f" (damaged {r['frames_damaged']}, skipped {_text(r['frames_skipped'])})")
              + f"; packets {_text(r['packets'])}, lost by DCA1000 sequence number {_text(r['packets_lost'])}; "
                f"bytes missing {r['bytes_missing']}")
        print(f"       disk: took {rate(r['disk_mb_s'])} inside the write calls (needed {r['needed_mb_s']:.2f} MB/s; the file "
              f"grew at {rate(r['file_mb_s'])}), longest write {_text(r['longest_write_ms'])} ms")
        print(f"       RAM: this program at most {_text(r.get('process_ram_peak_mb'), '.0f')} MB; the PC had at least "
              f"{_text(r.get('pc_ram_free_min_mb'), '.0f')} of {_text(r.get('pc_ram_total_mb'), '.0f')} MB free")
        for m, minute in enumerate(r.get("per_minute") or [], 1):
            print(f"       minute {m:2d}: frames whole {minute['frames_ok']}, damaged {minute['frames_lossy']}, never came "
                  f"{minute['frames_skipped']} = {minute['loss_percent']:.3f} % lost; packets {minute['packets']}, lost by sequence "
                  f"number {minute['packets_lost']}; bytes missing {minute['bytes_missing']}")
    whole = len(runs) >= need_runs and all(r["frames_requested"] >= need_frames for r in runs)
    disk = [r for r in runs if r.get("disk_mb_s")]
    row = "; ".join(f"{r['frames_ok']}/{r['frames_requested']} ({r['loss_percent']:.3f} % lost, "
                    f"{_text(r.get('packets_lost'))} packets lost)" for r in runs)
    if disk:
        row += f"; disk {min(r['disk_mb_s'] for r in disk):.0f} MB/s (needed {disk[0]['needed_mb_s']:.2f})"
    passed, row = _verdict(whole and all(r["loss_percent"] <= H2_MAX_LOSS_PERCENT for r in runs), row, cfgs)
    if not whole:
        print(f"not the {need_runs} run{'s' * (need_runs > 1)} of {need_frames} frames of the spec: no PASS from these runs")
    if not passed:
        print("H2 not passed: do NOT record people with this set-up until H2 passes (spec section 5).")
    return {"criterion": criterion, "passed": passed, "row": row, "runs": runs,
            "recordings": [r["recording"] for r in runs if r["recording"]]}


def h3(args) -> dict:
    criterion = (f"peak bin = range_bin(laser distance) +-{H3_BIN_TOLERANCE}; fine range minus range bias within "
                 f"{H3_RANGE_TOLERANCE_M * 100:.0f} cm of the laser distance")
    if args.replay:
        rec, start, stop = _replayed(args)[0]
    else:
        guard(CFG_LIT)
        input(f"Reflector straight in front of the antenna at {args.distance:.3f} m (laser). Press Enter ... ")
        rec = _record(args, RadarConfig.from_file(CFG_LIT), f"h3_{_stamp()}")
        start, stop = 0, rec.num_frames
    own = _own_loss(rec, start, stop)
    r, cal = static_reflection(rec, args.distance, start, stop), calibration_in_use(args.calibration, args.results)
    cm = lambda m: f"{m * 100:.1f} cm"
    print(rec.config.summary())
    print(f"bins {r['ignored_bins'][0]}-{r['ignored_bins'][1]} ignored (TX leakage, nearer than {cm(r['searched_m'][0])}); "
          f"searched {cm(r['searched_m'][0])} to {cm(r['searched_m'][1])}")
    print(f"peak of the static reflection: bin {r['peak_bin']} ({cm(r['peak_bin_range_m'])}), {r['peak_dbfs']:.1f} dBFS; "
          f"expected bin {r['expected_bin']} +-{H3_BIN_TOLERANCE} ({r['laser_m']:.3f} m = bin {r['expected_bin_exact']:.2f} at "
          f"{cm(rec.config.range_resolution_m)} a bin): {'ok' if r['bin_ok'] else 'NOT ok'}")
    print(f"mirror bin {r['mirror_bin']} (N - peak bin: where the peak lies when I and Q are exchanged): "
          f"{_text(r['mirror_db_below_peak'], '.1f')} dB below the peak")
    for p in r["next_peaks"]:
        print(f"   next peak: bin {p['bin']} ({cm(p['range_m'])}), {p['db_below_peak']:.1f} dB below")
    print(f"range bias used: {r['range_bias_m'] * 100:+.1f} cm ({cal['file'] or 'no calibration file'}"
          + ("" if cal["from_h6_of_new_cfg"] or not cal["file"] else "; NOT the file that the newest H6 result with a saved "
             "calibration wrote: it is taken as one of the old profile") + ")")
    print(f"fine range {r['fine_range_m']:.4f} m, laser {r['laser_m']:.4f} m, difference "
          f"{r['fine_minus_laser_m'] * 100:+.2f} cm: {'ok' if r['range_ok'] else 'NOT ok'}")
    row = (f"peak bin {r['peak_bin']} (expected {r['expected_bin']}); laser {r['laser_m']:.3f} m, radar "
           f"{r['fine_range_m']:.3f} m ({r['fine_minus_laser_m'] * 100:+.1f} cm, range bias {r['range_bias_m'] * 100:+.1f} cm); "
           f"mirror bin {r['mirror_bin']} {_text(r['mirror_db_below_peak'], '.1f')} dB below the peak")
    passed, row = _verdict(r["bin_ok"] and r["range_ok"], row, [cfg_name(rec.config)], [own])
    return {"criterion": criterion, "passed": passed, "row": row, **r, "calibration": cal, "capture": own,
            "recordings": [r["recording"]]}


def h4(args) -> dict:
    criterion = (f"rxGain {H4_GAIN_CODES[0]} ({H4_GAIN_CODES[0] & 63} dB): no 16-bit word at or beyond +-{SATURATION_LEVEL} "
                 f"(the Recorder's clipping level; the limit codes are -{FULL_SCALE} and {FULL_SCALE - 1})")

    def levels(rec: Recording, start: int, stop: int) -> dict:
        own = _own_loss(rec, start, stop)                # first: an empty capture ends the test here
        return {**adc_levels(rec, start, stop), "cfg": cfg_name(rec.config), "capture": own}

    if args.replay:
        runs = [levels(rec, start, stop) for rec, start, stop in _replayed(args)]
    else:
        guard(CFG_LIT)
        base, stamp, runs = RadarConfig.from_file(CFG_LIT), _stamp(), []
        for code in H4_GAIN_CODES:
            config = base if code == rx_gain(base) else with_rx_gain(base, code)
            input(f"Person seated, chest {H4_DISTANCE_M:.2f} m from the antenna; rxGain {code} ({code & 63} dB). "
                  "Press Enter ... ")
            rec = _record(args, config, f"h4_{stamp}_rxgain{code}")
            runs.append(levels(rec, 0, rec.num_frames))
    for r in runs:
        print(f"rxGain {r['rx_gain_code']} ({r['rx_gain_db']} dB), {r['frames']} frames, {r['words']} words: "
              f"{r['clipped']} at or beyond +-{SATURATION_LEVEL}, {r['at_minus_32768']} at -{FULL_SCALE}, "
              f"{r['at_plus_32767']} at {FULL_SCALE - 1}")
        print("   peak per RX: " + ", ".join(f"RX{k} {_text(p, '.1f')} dBFS ({c})" for k, (p, c) in
                                             enumerate(zip(r["peak_dbfs"], r["peak_counts"]), 1)))
    judged = [r for r in runs if r["rx_gain_code"] == H4_GAIN_CODES[0]]
    top = lambda r: max((p for p in r["peak_dbfs"] if p is not None), default=float("nan"))
    row = "; ".join(f"{r['rx_gain_db']} dB: peak {top(r):.1f} dBFS, {r['clipped']} words clipped "
                    f"({r['at_minus_32768'] + r['at_plus_32767']} at the limit codes)" for r in runs)
    passed, row = _verdict(all(r["clipped"] == 0 for r in judged) if judged else None, row, [r["cfg"] for r in judged],
                           [r["capture"] for r in runs])
    return {"criterion": criterion, "passed": passed, "row": row, "runs": runs, "recordings": [r["recording"] for r in runs]}


def h5(args) -> dict:
    criterion = "none: old cfg against new cfg as measured numbers"

    def measured(rec: Recording, pr: float | None, start: int, stop: int) -> dict:
        own = _own_loss(rec, start, stop)                # first: an empty capture ends the test here
        return {**chest_numbers(rec, pr, start, stop), "capture": own}

    if args.replay:
        runs = [measured(rec, args.pr, start, stop) for rec, start, stop in _replayed(args)]
    else:
        guard(CFG_LIT)
        stamp, pr, runs = _stamp(), args.pr, []
        for k, (label, config, what) in enumerate([("old", old_config(), OLD_CHIRP),
                                                   ("new", RadarConfig.from_file(CFG_LIT), CFG_LIT.name)] * 2, 1):
            ask = "Press Enter" if args.pr else f"Omron pulse rate now (/min; Enter = {pr or 'none'})"
            pr = _ask_pr(f"Run {k} of 4, {label} cfg ({what}): same seat, chest 0.45 m, at rest. {ask} ... ",
                         pr, fixed=args.pr is not None)
            rec = _record(args, config, f"h5_{stamp}_run{k}_{label}")
            runs.append(measured(rec, pr, 0, rec.num_frames))
    print("SNR definition: " + SNR_DEFINITION)
    for k, r in enumerate(runs, 1):
        if r["bin"] is None:
            print(f"run {k} ({r['cfg']} cfg): no chest bin chosen inside {r['gate_m'][0]:.2f}-{r['gate_m'][1]:.2f} m")
            continue
        print(f"run {k} ({r['cfg']} cfg): chest bin {r['bin']} = {r['bin_range_m'] * 100:.1f} cm (held {r['bin_share']:.0%}, "
              f"{r['bin_changes']} changes, gate {r['gate_m'][0]:.2f}-{r['gate_m'][1]:.2f} m), fine range "
              f"{_text(r['fine_range_m'] and r['fine_range_m'] * 100, '.1f')} cm, inside {H5_SEAT_M[0]:.2f}-{H5_SEAT_M[1]:.2f} m "
              f"(bins {r['seat_bins'][0]}-{r['seat_bins'][1]}): {'yes' if r['in_seat'] else 'NO'}")
        db = lambda key: _text(r[key], ".1f")            # "--" where a level is zero: no ratio
        print(f"       SNR whole {db('snr_whole_db')} dB, moving {db('snr_moving_db')} dB (chest {db('chest_dbfs')} "
              f"dBFS, noise {db('noise_dbfs')} dBFS); heart band {db('heart_peak_db')} dB at {r['heart_peak_bpm']:.1f} "
              f"/min, at the Omron rate {db('heart_at_pr_db')} dB")
        print(f"       heart rate radar {_text(r['hr_bpm'], '.1f')} /min, Omron PR {_text(r['pr_bpm'], 'g')} /min, radar - Omron "
              f"{_text(r['hr_minus_pr'], '+.1f')} /min")
    keys = ("snr_whole_db", "snr_moving_db", "heart_peak_db", "heart_at_pr_db", "hr_minus_pr", "chest_dbfs", "noise_dbfs")
    mean = {label: {key: _mean([r.get(key) for r in runs if r["cfg"] == label]) for key in keys} for label in ("old", "new")}
    mean["new_minus_old"] = {key: None if None in (mean["old"][key], mean["new"][key]) else mean["new"][key] - mean["old"][key]
                             for key in keys}
    for label, values in mean.items():
        print(f"{label:>13}: " + ", ".join(f"{key} {_text(values[key], '+.1f')}" for key in keys))
    gain = window_gain()
    for key in keys[:2]:                                 # the same differences with the window gain taken out
        gain[f"{key}_new_minus_old_without"] = None if mean["new_minus_old"][key] is None else \
            mean["new_minus_old"][key] - gain["expected_db"]
    print(f"expected window gain {gain['expected_db']:+.2f} dB = 10 log10({gain['new_window_us']:.2f} us / "
          f"{gain['old_window_us']:.2f} us), the ADC windows of the new and the old cfg ({gain['fft_length_db']:.2f} dB of it from "
          "the FFT length): at equal noise density the noise floor of the new cfg lies that much lower. new - old without it: "
          f"snr_whole_db {_text(gain['snr_whole_db_new_minus_old_without'], '+.1f')}, snr_moving_db "
          f"{_text(gain['snr_moving_db_new_minus_old_without'], '+.1f')}")
    trio = lambda label: "/".join(_text(mean[label][key], ".1f") for key in keys[:3])
    level = lambda key: (f"old {_text(mean['old'][key], '.1f')}, new {_text(mean['new'][key], '.1f')} dBFS (new - old "
                         f"{_text(mean['new_minus_old'][key], '+.1f')} dB)")
    seated = [r for r in runs if r["bin"] is not None and r["in_seat"]]
    bins = ", ".join(r["cfg"] + " " + _text(r["bin"]) for r in runs)
    row = (f"SNR whole/moving/heart band: old {trio('old')} dB, new {trio('new')} dB, new - old {trio('new_minus_old')} dB; "
           f"chest level {level('chest_dbfs')}; noise floor {level('noise_dbfs')}; expected window gain "
           f"{gain['expected_db']:+.2f} dB ({gain['new_window_us']:.2f} us / {gain['old_window_us']:.2f} us); "
           f"HR - PR old {_text(mean['old']['hr_minus_pr'], '+.1f')}, new {_text(mean['new']['hr_minus_pr'], '+.1f')} /min; "
           f"chest bin {bins} ({len(seated)}/{len(runs)} inside {H5_SEAT_M[0]:.2f}-{H5_SEAT_M[1]:.2f} m)")
    passed, row = _verdict(None, row, [], [r["capture"] for r in runs])
    return {"criterion": criterion, "passed": passed, "row": row, "snr_definition": SNR_DEFINITION, "runs": runs,
            "mean": mean, "window_gain": gain, "recordings": [r["recording"] for r in runs]}


def h6(args) -> dict:
    criterion = (f"a calibration of the new cfg was saved (target >= {CAL_MIN_SNR_DB:.0f} dB above the median bin, "
                 f"plane-wave coherence >= {CAL_MIN_COHERENCE}, capture lost <= {H2_MAX_LOSS_PERCENT} % of its frames)")
    if args.replay:
        rec, start, stop = _replayed(args)[0]
    else:
        guard(CFG_LIT)
        input(f"ONE target on the boresight at {args.distance:.3f} m (laser), moving a few mm (corner reflector moved "
              "to and fro, or a person sitting still). Press Enter ... ")
        rec = _record(args, RadarConfig.from_file(CFG_LIT), f"h6_{_stamp()}")
        start, stop = 0, rec.num_frames
    own = _own_loss(rec, start, stop)
    r = calibrate(rec, args.distance, args.calibration, start, stop, own["lossy"])
    print(f"target: bin {r['target_bin']}, range {r['measured_range_m']:.4f} m (laser {r['laser_m']:.4f} m), "
          f"{r['snr_db']:.1f} dB above the median bin, plane-wave coherence {r['coherence']:.2f}")
    print(f"before calibration it read azimuth {r['azimuth_before_deg']:+.1f}, elevation {r['elevation_before_deg']:+.1f} deg")
    print(f"range bias {r['range_bias_m'] * 100:+.2f} cm (measured - laser)")
    print("phase per channel (tx-rx, deg): " + ", ".join(f"{k} {v:+.1f}" for k, v in r["phase_deg"].items()))
    if r["calibration_file"]:
        print(f"saved {r['calibration_file']} (sha256 {r['calibration_sha256']}) for cfg commands sha256 "
              f"{r['calibration_config_sha256']}" + (f"; the file that was there: {r['kept_previous']}" if r["kept_previous"] else ""))
    else:
        print("NOT saved: " + ("the target is too weak or not a single reflector" if not r["target_ok"] else
                               f"the recording was made with the {r['cfg']} cfg, not {CFG_LIT.name}" if r["cfg"] != "new" else
                               f"the capture lost more than {H2_MAX_LOSS_PERCENT} % of its frames; the file in use stays as it is"))
    row = (f"{Path(r['calibration_file']).name if r['calibration_file'] else 'not saved'}; range bias "
           f"{r['range_bias_m'] * 100:+.1f} cm; phases (deg) " + " ".join(f"{k}:{v:+.0f}" for k, v in r["phase_deg"].items()))
    passed, row = _verdict(r["calibration_file"] is not None, row, [], [own])
    return {"criterion": criterion, "passed": passed, "row": row, **r, "capture": own, "recordings": [r["recording"]]}


def h7(args) -> dict:
    deg, tol = phase_calibration.CHECK_DEG, phase_calibration.CHECK_TOL_DEG
    criterion = (f"a reflector {deg:g} deg to the side and one {deg:g} deg up: exactly one of the geometries that geometry_check "
                 "tries (the calibration's own, the 3 TX groups in 6 orders, both signs of x and of z) shows both peaks "
                 f"within {tol:g} deg of +{deg:g}")
    if args.span:
        raise Refused("h7 analyses whole recordings: --span does not apply")
    folder = ROOT / phase_calibration.CALIB_DIR
    if args.replay:
        recs = [rec for rec, _, _ in _replayed(args)]
        if len(recs) not in (2, 4):
            raise Refused("h7 --replay takes the folders of the azimuth capture and of the elevation capture, in this order, "
                          f"and after them the two {phase_calibration.DIRECT_DEG:g} deg ones or none: {len(recs)} given")
        path, calib = phase_calibration_file(args.phase_calib, folder, config_sha256(recs[0].config))
        side, owns = args.az_side, [_own_loss(rec, 0, rec.num_frames) for rec in recs]
    else:
        guard(CFG_LIT)
        config = RadarConfig.from_file(CFG_LIT)
        sha = config_sha256(config)
        path, calib = phase_calibration_file(args.phase_calib, folder, sha)
        try:
            calib.require(sha, config.chirps_per_loop * config.num_rx)
        except CalibrationMismatch as exc:               # before the operator moves the reflector
            raise Refused(str(exc)) from exc
        side, stamp, recs, owns = args.az_side or _ask_side(), _stamp(), [], []
        for key, axis, off_deg in H7_CAPTURES[:4 if args.direct else 2]:
            input(reflector_prompt(axis, off_deg, side))
            recs.append(_record(args, config, f"h7_{stamp}_{key}"))
            owns.append(_own_loss(recs[-1], 0, recs[-1].num_frames))      # first: an empty capture ends the test here
    before, direct = calib.geometry_table, [rec.path for rec in recs[2:]] or [None, None]
    check = phase_calibration.geometry_check(calib, recs[0].path, recs[1].path, az_direct=direct[0], el_direct=direct[1])
    describe = lambda t: f"slots {tuple(t['slots'])}, x {t['sign_x']:+d}, z {t['sign_z']:+d}"
    fits, cfg = [t for t in check["tried"] if t["fits"]], recs[0].config
    print(f"phase calibration {calib.calib_id} ({path}), radar configuration {calib.cfg_sha256[:12]}...; "
          f"geometry before the check: {before or 'not named'}; positive azimuth: reflector on the {side or 'unnamed'} side")
    captures = []
    for (key, _, off_deg), rec, own in zip(H7_CAPTURES, recs, owns):
        ahead = math.hypot(phase_calibration.REFLECTOR_M, reflector_offset_m(off_deg))
        captures.append({"capture": key, "deg": off_deg, "recording": str(rec.path), "bin": check.get(f"{key}_bin"),
                         "expected_range_m": ahead, "loss": own})
        if captures[-1]["bin"] is not None:
            print(f"{key} capture: reflector in bin {captures[-1]['bin']} = {captures[-1]['bin'] * cfg.range_resolution_m:.3f} m "
                  f"({phase_calibration.REFLECTOR_M:.2f} m ahead and {off_deg:g} deg off it is {ahead:.3f} m away)")
    print(f"reflector at +{deg:g} deg, a peak counts within {tol:g} deg of it. The geometry in the file and every geometry that fits:")
    for t in check["tried"]:
        if t["current"] or t["fits"]:
            print(f"   {'in the file' if t['current'] else 'other'}: {describe(t)}: azimuth peak {t['az_peak']:+d} deg, "
                  f"elevation peak {t['el_peak']:+d} deg" + ("  FITS" if t["fits"] else ""))
    print(f"{len(check['tried'])} geometries tried, {len(fits)} fit both captures: {check['which']}")
    agrees, direct_check = {}, check.get("direct", {})
    for axis, name in (("x", "azimuth"), ("z", "elevation")):
        if axis in direct_check:
            agrees[name] = direct_check[axis + "_agrees"]
            print(f"direct method ({direct_check['deg']:g} deg, {name}): positions relative to channel 0 {direct_check[axis]}, "
                  f"{'agree' if agrees[name] else 'DISAGREE'} with the geometry now in the calibration")
    outcome = ("the geometry of the calibration fits" if check["which"] == "current" else
               f"another geometry fits ({describe(check['chosen'])})" if check["which"] == "alternative" else
               f"{len(fits)} geometries fit both captures" if fits else "no geometry fits both captures")
    row = (f"azimuth peak {check['az_found']:+d} deg, elevation peak {check['el_found']:+d} deg (reflector at +{deg:g}, "
           f"tolerance {tol:g}): {outcome}; positive azimuth = reflector on the {side or 'unnamed'} side; {calib.calib_id}"
           + "".join(f"; direct method {name} {'agrees' if ok else 'DISAGREES'}" for name, ok in agrees.items()))
    cfgs = [cfg_name(rec.config) for rec in recs]
    passed, row = _verdict(check["passed"], row, cfgs, owns)
    stored = {"calibration_file": None, "calibration_sha256": None}
    if not args.write_geometry:
        print("the calibration file is unchanged (--write-geometry stores the geometry and its check in it)")
    elif any(own["lossy"] for own in owns) or set(cfgs) != {"new"}:
        print(f"NOT written: a capture lost more than {H2_MAX_LOSS_PERCENT} % of its frames or was not recorded with "
              f"{CFG_LIT.name}; the calibration file is unchanged")
    else:
        calib.notes.append(f"geometry check {datetime.now():%Y-%m-%d %H:%M}: {check['which']}; positive azimuth = reflector on "
                           f"the {side or 'unnamed'} side of the boresight, seen from the radar looking out")
        calib.save(path)
        stored = {"calibration_file": str(path), "calibration_sha256": sha256_file(path)}
        print(f"geometry {calib.geometry_table} and its check ({check['which']}) written into {path} "
              f"(sha256 {stored['calibration_sha256']})")
    return {"criterion": criterion, "passed": passed, "row": row,
            "phase_calibration": {"file": str(path), "calib_id": calib.calib_id, "cfg_sha256": calib.cfg_sha256,
                                  "geometry_table_before": before, "geometry_table": calib.geometry_table,
                                  "amp_warnings": calib.amp_warnings},
            "az_positive_side": side, "geometry_check": check, "captures": captures, **stored,
            "recordings": [str(rec.path) for rec in recs]}


def h8(args) -> dict:
    criterion = (f"prepare ran to the end; every piece qc_pass; chest bin within {prepare.CHEST_TOL_BINS} bin of the laser "
                 f"distance; radar heart rate within {prepare.HR_TOL_BPM:g} /min of the Omron pulse in >= "
                 f"{100 * H8_MIN_HR_SHARE:.0f} % of the pieces that have one; best direction within "
                 f"{prepare.DIRECTION_TOL_DEG} deg of (0, 0)")
    named = ([args.session] if args.session else []) + list(args.replay or [])
    if len(named) != 1 or args.span:
        raise Refused("h8 takes one session folder, --session <folder> (--replay <folder> is the same); --span does not apply")
    rec = Recording.load(named[0])
    _say_cfg(rec)
    path = calib = None
    if not args.no_calib:
        path, calib = phase_calibration_file(args.phase_calib, ROOT / phase_calibration.CALIB_DIR, config_sha256(rec.config))
    began, error, summary = time.perf_counter(), None, None
    try:
        summary = prepare.prepare_session(rec.path, path)
    except CalibrationMismatch:
        raise                                            # a calibration of another cfg says nothing about the session
    except Exception as exc:                             # prepare not running to the end is a result here, whatever stops it
        error = " / ".join(f"{type(exc).__name__}: {exc}".splitlines())
    took, done = time.perf_counter() - began, summary or {}
    numbers = h8_numbers(summary)
    counts, holds = numbers["counts"], numbers["holds"]
    said = {True: "ok", False: "NOT ok", None: "cannot be decided"}
    print(f"prepare ran to the end: {said[holds['prepare']]} ({took:.1f} s)" + (f": {error}" if error else ""))
    labels = {"qc_pass": "every piece qc_pass",
              "chest_bin": f"chest bin within {prepare.CHEST_TOL_BINS} bin of the laser distance ({_text(done.get('laser_m'), '.2f')} m)",
              "hr": f"radar heart rate within {prepare.HR_TOL_BPM:g} /min of the Omron pulse, >= {100 * H8_MIN_HR_SHARE:.0f} % "
                    "of the pieces that have one",
              "direction": f"best direction within {prepare.DIRECTION_TOL_DEG} deg of (0, 0)"}
    for key, label in labels.items():
        print(f"{label}: {counts[key]['ok']} of {counts[key]['of']}: {said[holds[key]]}")
    checked = bool(calib and (calib.geometry_check or {}).get("passed"))
    row = "; ".join(["prepare ran to the end" if summary else f"PREPARE DID NOT RUN TO THE END ({error})",
                     f"qc_pass {counts['qc_pass']['ok']}/{counts['qc_pass']['of']}",
                     f"chest bin {counts['chest_bin']['ok']}/{counts['chest_bin']['of']}",
                     f"heart rate {counts['hr']['ok']}/{counts['hr']['of']} ({100 * H8_MIN_HR_SHARE:.0f} % needed)",
                     f"direction {counts['direction']['ok']}/{counts['direction']['of']}",
                     f"calibration {calib.calib_id + ('' if checked else ' (geometry not checked)') if calib else 'none'}"])
    passed = False if any(v is False for v in holds.values()) else None if None in holds.values() else True
    if calib is None:                                    # nothing was steered right: the direction means nothing
        passed, row = (None if passed else passed), f"NO PHASE CALIBRATION (--no-calib), numbers only: {row}"
    passed, row = _verdict(passed, row, [cfg_name(rec.config)])
    return {"criterion": criterion, "passed": passed, "row": row, "session": str(rec.path),
            "prepare": {"ran_to_end": summary is not None, "error": error, "took_s": round(took, 1),
                        "out_dir": done.get("out_dir"), "pieces": len(done.get("segments", []))},
            "calibration": {"file": None if path is None else str(path), "calib_id": calib and calib.calib_id,
                            "geometry_checked": checked},
            "laser_m": done.get("laser_m"), "numbers": numbers, "qc": done.get("qc"), "recordings": [str(rec.path)]}


RUN = {"h1": h1, "h2": h2, "h3": h3, "h4": h4, "h5": h5, "h6": h6, "h7": h7, "h8": h8}


# ---------------------------------------------------------------------- results and the report table
def _db(ratio: float) -> float | None:
    """10 log10 of a power ratio; None where there is none (zero, nan)."""
    return float(10 * np.log10(ratio)) if np.isfinite(ratio) and ratio > 0 else None


def _mean(values: list) -> float | None:
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def _text(value, spec: str = "") -> str:
    return "--" if value is None else format(value, spec)


def _plain(value):
    """numpy numbers and arrays -> plain Python, nan / inf -> null: the files are strict JSON."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_plain(v) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return str(value) if isinstance(value, Path) else value


def save_result(test: str, mode: str, result: dict, results: Path) -> Path:
    """results/cfg_lit/<test>_<time>.json: test, time, cfg and its hashes, recordings, every number.
    The cfg at the head is the new one for a live run. For a replay it is the cfg the recordings
    were made with (nulls when they differ); `recorded_with` names it for every recording."""
    made = [cfg_identity(RadarConfig.from_file(Path(p) / CFG_FILE)) for p in result.get("recordings", [])]
    about = cfg_identity(RadarConfig.from_file(CFG_LIT))
    if mode == "replay" and made:
        about = made[0] if all(m == made[0] for m in made) else {**dict.fromkeys(about), "cfg": "several: see recorded_with"}
    full = {"test": test, "time": datetime.now().isoformat(timespec="seconds"), "mode": mode,
            "software": f"radarpipe {__version__}", **about, **result,
            "recorded_with": [{"recording": str(p), **m} for p, m in zip(result.get("recordings", []), made)]}
    results.mkdir(parents=True, exist_ok=True)
    path, n = results / f"{test}_{_stamp()}.json", 1
    while path.exists():
        n += 1
        path = results / f"{test}_{_stamp()}_{n}.json"
    path.write_text(json.dumps(_plain(full), indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def newest_result(test: str, results: Path, wanted=lambda r: True) -> dict | None:
    """The newest result of a test that `wanted` accepts. A file that is not a JSON object (empty or
    cut off: the program was killed while it wrote) is passed over."""
    for path in sorted(Path(results).glob(f"{test}_*.json"), key=lambda p: (p.stat().st_mtime, p.name), reverse=True):
        try:
            r = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            continue
        if isinstance(r, dict) and wanted(r):
            return r
    return None


def report(results: Path) -> str:
    """The head and the H rows of the report table of spec section 6, from the newest result of every test."""
    config = RadarConfig.from_file(CFG_LIT)
    lines = [f"cfg: configs/{CFG_LIT.name}  sha256={sha256_file(CFG_LIT)}", f"summary(): {config.summary()}",
             "| Test | Live/Replay | Kết quả (số) | Đạt? |", "|---|---|---|---|"]
    for test in ("h1", "h2", "h2long", *list(TESTS)[2:]):                 # h2long: H2 with --seconds 600, one capture
        r = newest_result(test, results, lambda r: {"mode", "row", "passed"} <= r.keys())
        if r is None:
            if test != "h2long":                         # the long run is an extra: no row before it was run
                lines.append(f"| {test.upper()} | not run | | |")
            continue
        verdict = {True: "PASS", False: "FAIL"}.get(r["passed"], "numbers only")
        row = " / ".join(str(r["row"]).replace("|", "/").splitlines())       # one cell: a '|' would open another column
        lines.append(f"| {test.upper()} | {r['mode']} | {row} | {verdict} |")
    return "\n".join(lines)


# ---------------------------------------------------------------------- entry point
def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cfg", choices=list(CFGS), default="base_line",
                        help="the cfg under test (before the test name): the baseline, the WaveBP configuration or v2 "
                             "(configs/IWR6843AOP_BP_RawADC_v2_candidate.cfg)")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--replay", type=Path, nargs="+",
                        help="analyse these recording folders, capture nothing (h7: azimuth, elevation, then optionally the "
                             "two 10 deg captures; h8: the one session folder, as --session)")
    common.add_argument("--span", type=float, nargs=2, metavar=("START_S", "STOP_S"),
                        help="with --replay: this stretch only (not h7 and h8, which read whole recordings)")
    common.add_argument("--results", type=Path, help=f"where the result JSON files go (default {RESULTS.name}/<cfg> in results/)")
    common.add_argument("--recordings", type=Path, help=f"where captures go (default {RECORDINGS.name}/<cfg> in recordings/)")
    common.add_argument("--calibration", type=Path, default=ROOT / calibration.DEFAULT_PATH,
                        help="board calibration: read by h3 and h5, written by h6")
    common.add_argument("--port", default="COM4", help="radar CLI port (CP2105 Enhanced)")
    common.add_argument("--packet-delay", type=int, default=25, help="us between UDP packets")
    sub = parser.add_subparsers(dest="test", required=True)
    for test, (seconds, what) in TESTS.items():
        p = sub.add_parser(test, parents=[common], help=what)
        if seconds:                                      # 0.0: the test captures nothing
            p.add_argument("--seconds", type=float, default=seconds, help="length of each capture")
    sub.choices["h1"].add_argument("--starts", type=int, default=H1_STARTS)
    sub.choices["h2"].add_argument("--runs", type=int, default=H2_RUNS)
    sub.choices["h3"].add_argument("--distance", type=float, default=0.45, help="laser distance antenna -> reflector (m)")
    sub.choices["h5"].add_argument("--pr", type=float, help="Omron pulse rate (/min) for every run; asked per run without it")
    sub.choices["h6"].add_argument("--distance", type=float, required=True, help="laser distance antenna -> target (m)")
    h7_args = sub.choices["h7"]
    h7_args.add_argument("--phase-calib", type=Path, help="phase calibration file (calibration/<id>.json); default: the newest "
                                                          "file in calibration/ made with this cfg")
    h7_args.add_argument("--az-side", choices=H7_SIDES, help="the side of the boresight that counts as positive azimuth, "
                                                             "seen from the radar looking out; asked before the captures without it")
    h7_args.add_argument("--direct", action="store_true", help="also capture the two 10 deg reflector positions of the direct "
                                                               "phase method (a cross-check that does not decide)")
    h7_args.add_argument("--write-geometry", action="store_true", help="write the geometry and its check into the calibration file")
    h8_args = sub.choices["h8"]
    h8_args.add_argument("--session", type=Path, help="the session folder made by `radarpipe recorder`")
    calib_choice = h8_args.add_mutually_exclusive_group()
    calib_choice.add_argument("--phase-calib", type=Path, help="phase calibration file (calibration/<id>.json); default: the "
                                                               "newest file in calibration/ made with the session's cfg")
    calib_choice.add_argument("--no-calib", action="store_true", help="prepare without a phase calibration: numbers only")
    sub.add_parser("report", parents=[common], help="print the report table from the newest results")
    args = parser.parse_args(argv)
    global CFG_LIT
    CFG_LIT = CFGS[args.cfg]                             # the results of the two configurations are kept apart
    args.results, args.recordings = args.results or RESULTS / args.cfg, args.recordings or RECORDINGS / args.cfg
    if args.test == "report":
        print(report(args.results))
        return 0
    if calibration.load_default(args.calibration) is None:
        calibration.use(None)
    replayed = bool(args.replay) or args.test in RECORDED
    try:
        result = RUN[args.test](args)
    except Refused as exc:
        print(f"REFUSED: {exc}")
        return 2
    # UDP / COM port, DCA1000Error, RadarCLIError, NoFrames; a missing folder; a calibration of another cfg than the recordings
    except (OSError, RuntimeError, CalibrationMismatch) as exc:
        print(f"NO RESULT: {type(exc).__name__}: {exc}" + ("" if replayed else "\nCheck the device with: python -m "
                                                           "radarpipe check"))
        return 2
    saved_as = "h2long" if args.test == "h2" and not replayed and args.seconds >= H2_LONG_S else args.test
    path = save_result(saved_as, "replay" if replayed else "live", result, args.results)
    verdict = {True: "PASS", False: "FAIL", None: "numbers only"}[result["passed"]]
    print(f"{args.test.upper()}: {verdict}   (criterion: {result['criterion']})")
    print(f"saved {path}")
    return 1 if result["passed"] is False else 0


if __name__ == "__main__":
    raise SystemExit(main())
