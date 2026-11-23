"""The folder the Data Recorder writes: an ordinary radarpipe recording plus a few tables.

    adc_data.bin     raw ADC; frame k starts at byte k * bytes_per_frame (a frame that never came is a hole of zeros)
    config_used.cfg  the commands sent to the radar
    config_file.cfg  the cfg file as it was given, byte for byte
    meta.json        what was received: frames, bytes missing, lost stretches, firmware, hashes
    metrics.csv      one row every 2 s: bytes missing so far, chest bin, range, SNR, heart-band signal
    screen.png       the window when the recording ended
    messages.txt     the messages of the window (radar start, why a recording stopped)
    frame_clock.csv  frame, pc_perf_s, missing_bytes: the PC clock at which the first packet of every frame arrived
                     (radarpipe.timebase; meta.json frame_clock holds the fit: PC time of frame 0, the frame period)
    h10/             with a Polar H10: its packets and the reference tables on the radar's time axis (radarpipe.h10.sync)
`radarpipe process`, `live --replay` and `Recording.load` read the folder as it is.
"""
from __future__ import annotations

import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import shutil
import time

from radarpipe import __version__
from radarpipe.config import RadarConfig
from radarpipe.io.recording import ADC_FILE, CFG_FILE, META_FILE
from radarpipe.timebase import FrameClockLog

CFG_COPY_FILE, METRICS_FILE, SCREEN_FILE, LOG_FILE = "config_file.cfg", "metrics.csv", "screen.png", "messages.txt"
FORBIDDEN = re.compile(r'[<>:"/\\|?*\x00-\x1f\s]+')
MAX_LISTED = 500


def folder_name(cfg_path: Path, note: str = "", person: str = "") -> str:
    """[person_]20261009_153012_HPF_test_A[_note]; person = the name of the one being recorded, typed in the window"""
    stem = FORBIDDEN.sub("_", f"{cfg_path.stem}_{note}".strip("_ ")) if note.strip() else FORBIDDEN.sub("_", cfg_path.stem)
    who = FORBIDDEN.sub("_", person.strip()).strip("_")
    return f"{who + '_' if who else ''}{datetime.now():%Y%m%d_%H%M%S}_{stem}"


class DataStore:
    """Used by recorder.engine.Engine: write_frame for every frame, close at the end."""

    def __init__(self, root: Path, cfg_path: Path, config: RadarConfig, note: str = "", limit_frames: int = 0, person: str = ""):
        self.limit = limit_frames                       # 0 = no limit; frames from this index on are not written
        self.config, self.cfg_path, self.note, self.person = config, Path(cfg_path), note, person.strip()
        self.path = Path(root) / folder_name(self.cfg_path, note, person)
        self.path.mkdir(parents=True)
        self.commands = config.capture_commands(0)
        (self.path / CFG_FILE).write_text("\n".join(self.commands) + "\n", encoding="utf-8")
        shutil.copyfile(cfg_path, self.path / CFG_COPY_FILE)
        self._adc = (self.path / ADC_FILE).open("wb", buffering=1 << 20)
        self.bpf, self.fps = config.bytes_per_frame, config.frame_rate_hz
        self.frames = self.lossy_frames = self.skipped_frames = self.missing_bytes = 0
        self.last_index = -1
        self.gaps: list[list[int]] = []                 # [first frame, frames] that never came
        self.lossy: list[list[int]] = []                # [first frame, frames, bytes] of damaged stretches
        self.first_time = self.last_time = None
        self._flushed = 0.0
        self.firmware = ""
        self.alignment: dict = {}                       # set by the window at the end: where the target was
        self.clock = FrameClockLog(self.path)           # frame_clock.csv
        self.h10: dict | None = None                    # set by the window when a Polar H10 is attached to this recording

    def write_frame(self, frame, pc_time: float) -> None:
        if self.limit and frame.index >= self.limit:
            return
        gap = frame.index - self.last_index - 1
        if gap < 0:
            raise OSError(f"frame index went back from {self.last_index} to {frame.index}")
        if gap:
            if len(self.gaps) < MAX_LISTED:
                self.gaps.append([self.last_index + 1, gap])
            self.skipped_frames += gap
            self._adc.seek(frame.index * self.bpf)
        self._adc.write(frame.data)
        self.clock.add(frame.index, getattr(frame, "arrival", 0.0), frame.missing)
        if frame.missing:
            self.missing_bytes += frame.missing
            self.lossy_frames += 1
            if self.lossy and self.lossy[-1][0] + self.lossy[-1][1] == frame.index:
                self.lossy[-1][1] += 1
                self.lossy[-1][2] += frame.missing
            elif len(self.lossy) < MAX_LISTED:
                self.lossy.append([frame.index, 1, frame.missing])
        self.frames += 1
        self.last_index = frame.index
        self.first_time = self.first_time or pc_time
        self.last_time = pc_time
        if pc_time - self._flushed >= 1.0:
            self._adc.flush()
            self._flushed = pc_time

    @property
    def lost_bytes(self) -> int:
        """Bytes that never arrived so far: damaged frames and frames that did not come at all."""
        return self.missing_bytes + self.skipped_frames * self.bpf

    def close(self) -> None:
        self._adc.close()
        total = self.last_index + 1
        sent = (self.last_time - self.first_time) * self.fps if self.first_time and self.last_time else 0.0
        meta = {"time": datetime.fromtimestamp(self.first_time or time.time()).isoformat(timespec="seconds"),
                "person": self.person, "note": self.note, "software": f"radarpipe {__version__} datarec", "firmware": self.firmware,
                "cfg_file": str(self.cfg_path), "file_sha256": hashlib.sha256(self.cfg_path.read_bytes()).hexdigest(),
                "config_sha256": hashlib.sha256(("\n".join(self.commands) + "\n").encode()).hexdigest(),
                "config_summary": self.config.summary(), "frames_complete": total, "frames_received": self.frames,
                "frames_damaged": self.lossy_frames, "frames_skipped": self.skipped_frames,
                "bytes_expected": total * self.bpf, "bytes_received": total * self.bpf - self.lost_bytes,
                "bytes_missing": self.lost_bytes, "loss_percent": round(100 * self.lost_bytes / max(total * self.bpf, 1), 4),
                "seconds": round(total / self.fps, 2), "frames_by_pc_clock": round(sent, 1),
                "damaged_stretches": self.lossy, "missing_stretches": self.gaps, "alignment": self.alignment,
                "frame_clock": self.clock.close(1.0 / self.fps),
                "h10": self.h10 or {"attached": False}}
        (self.path / META_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def write_metrics(self, rows: list[dict]) -> None:
        if rows:
            columns = list(dict.fromkeys(k for r in rows for k in r))
            with (self.path / METRICS_FILE).open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=columns)
                writer.writeheader()
                writer.writerows(rows)

    def discard(self) -> None:
        """A start that failed before any frame: remove the empty folder."""
        self._adc.close()
        self.clock.close()
        shutil.rmtree(self.path, ignore_errors=True)
