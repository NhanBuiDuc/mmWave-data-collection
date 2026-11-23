"""On-disk recording format and raw-ADC decoding.

A recording is a directory:
    adc_data.bin      raw DCA1000 LVDS stream (int16), same layout as mmWave Studio / readDCA1000
    config_used.cfg   exact commands sent to the radar -> RadarConfig (single source of truth)
    meta.json         capture statistics (packets, missing bytes, complete frames, firmware...)

Recordings made by the earlier sdk_explore/raw_adc_capture.py use the same three files and
load unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import json
from pathlib import Path

import numpy as np

from radarpipe.config import RadarConfig

ADC_FILE, CFG_FILE, META_FILE = "adc_data.bin", "config_used.cfg", "meta.json"


def decode_complex_2lane(raw: np.ndarray, iq_swap: bool) -> np.ndarray:
    """2-lane LVDS, complex samples: each group of 4 int16 [a0 a1 a2 a3] holds two samples.

    As in TI readDCA1000: sample0 = a0 + j*a2, sample1 = a1 + j*a3 (I first). With adcbufCfg
    SampleSwap = 1 the demo sends Q first, so I and Q are exchanged. Verified on hardware:
    the wrong order mirrors the range spectrum (energy moves to negative beat frequencies).
    """
    groups = raw.reshape(-1, 4).astype(np.float32)
    first = np.empty(groups.shape[0] * 2, dtype=np.float32)
    second = np.empty_like(first)
    first[0::2], first[1::2] = groups[:, 0], groups[:, 1]
    second[0::2], second[1::2] = groups[:, 2], groups[:, 3]
    real, imag = (second, first) if iq_swap else (first, second)
    return (real + 1j * imag).astype(np.complex64)


@dataclass
class Recording:
    path: Path
    config: RadarConfig
    meta: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> "Recording":
        path = Path(path)
        meta_file = path / META_FILE
        meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}
        return cls(path=path, config=RadarConfig.from_file(path / CFG_FILE), meta=meta)

    @classmethod
    def create(cls, root: Path, config: RadarConfig, commands: list[str], data: bytes,
               stats: dict, name: str | None = None) -> "Recording":
        path = Path(root) / (name or datetime.now().strftime("%Y%m%d_%H%M%S"))
        path.mkdir(parents=True)
        (path / ADC_FILE).write_bytes(data)
        (path / CFG_FILE).write_text("\n".join(commands) + "\n", encoding="utf-8")
        cfg = RadarConfig.from_commands(commands)
        meta = {**stats, "frames_complete": len(data) // cfg.bytes_per_frame,
                "bytes_received": len(data), "config_summary": cfg.summary()}
        (path / META_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return cls(path=path, config=cfg, meta=meta)

    @property
    def num_frames(self) -> int:
        size = (self.path / ADC_FILE).stat().st_size
        return size // self.config.bytes_per_frame

    def cube(self, frames: slice | None = None) -> np.ndarray:
        """ADC data as complex64 [frame, chirp, rx, sample]; chirps in firing order (see tx_per_chirp)."""
        cfg = self.config
        if not cfg.complex_output:
            raise NotImplementedError("only complex (adcCfg outputFmt 1) captures are supported")
        frames = frames or slice(0, self.num_frames)
        start, stop, _ = frames.indices(self.num_frames)
        samples_per_frame = cfg.bytes_per_frame // 2
        raw = np.fromfile(self.path / ADC_FILE, dtype="<i2", count=(stop - start) * samples_per_frame,
                          offset=start * cfg.bytes_per_frame)
        data = decode_complex_2lane(raw, iq_swap=cfg.sample_swap == 1)
        return data.reshape(stop - start, cfg.chirps_per_frame, cfg.num_rx, cfg.num_samples)

