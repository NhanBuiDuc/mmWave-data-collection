"""Public radar recordings with a contact reference, as a benchmark for the vital-sign code.

Zenodo 60 GHz vital-sign set (Parralejo et al., Scientific Data 2026; doi 10.5281/zenodo.16760683):
110 participants, TI IWR6843 (the radar family of this project), sitting and lying, at rest and
after exercise, about 50 s per record, with a chest-strap ECG. Per record the archive holds range
FFTs [frame, virtual channel, range bin] at 10 frames/s. The data are read straight from the
downloaded zip; nothing of it is redistributed with this package.

The range FFTs are stored as a zlib-compressed pickle. A pickle can run code when it is loaded,
so it is read with an unpickler that accepts numpy arrays and plain containers only.
"""
from __future__ import annotations

from dataclasses import dataclass
import io
import json
import pickle
import zipfile
import zlib
from pathlib import Path
from typing import Iterator

import numpy as np
from scipy import signal

_ALLOWED = {("numpy.core.numeric", "_frombuffer"), ("numpy._core.numeric", "_frombuffer"),
            ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
            ("numpy", "ndarray"), ("numpy", "dtype")}


class _ArraysOnly(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        if (module, name) not in _ALLOWED:
            raise pickle.UnpicklingError(f"refused {module}.{name}: only numpy arrays are expected in this file")
        return super().find_class(module, name)


def load_arrays(data: bytes):
    """Unpickle `data`, refusing everything that is not a numpy array or a plain container."""
    return _ArraysOnly(io.BytesIO(data)).load()


@dataclass
class VitalRecord:
    subject: str
    posture: str                 # Sitting | Lying
    state: str                   # Rest | Post-exercise
    channels: np.ndarray         # [frame, virtual channel, range bin] complex
    fs: float                    # frames per second
    wavelength_m: float
    range_bin_m: float
    ecg_mv: np.ndarray
    ecg_fs: float
    ecg_offset_s: float          # ECG start minus radar start


def _seconds(stamps: list[str]) -> np.ndarray:
    t = np.array([np.datetime64(s.strip().replace(" ", "T")) for s in stamps])
    return (t - t[0]) / np.timedelta64(1, "s"), t[0]


def zenodo_vitals(archive: Path, subjects: int | None = None, skip: int = 0) -> Iterator[VitalRecord]:
    """Records of `db_records.zip`, participant by participant: `subjects` of them after the
    first `skip`."""
    with zipfile.ZipFile(archive) as z:
        folders = sorted({n.rsplit("/", 1)[0] for n in z.namelist() if n.endswith("radar_rFFTs.zlib")})
        keep = sorted({f.split("/")[0] for f in folders})[skip:][:subjects]
        for folder in folders:
            subject, posture, state = folder.split("/")
            if subject not in keep:
                continue
            cfg = json.loads(z.read(f"{folder}/radar_chirpConfig.json"))
            radar_t, radar_start = _seconds(z.read(f"{folder}/radar_timestamps.csv").decode().split())
            ecg = [line.split(",") for line in z.read(f"{folder}/movesense_ecg.csv").decode().splitlines()[1:] if line]
            ecg_t, ecg_start = _seconds([row[0] for row in ecg])
            # the file holds [range FFTs [frame, channel, bin], range axis [bin]]
            frames = np.asarray(load_arrays(zlib.decompress(z.read(f"{folder}/radar_rFFTs.zlib")))[0])
            yield VitalRecord(subject, posture, state, frames.astype(np.complex64),
                              (len(radar_t) - 1) / radar_t[-1], cfg["LAMBDA"], cfg["R_BIN"],
                              np.array([float(row[1]) for row in ecg]), (len(ecg_t) - 1) / ecg_t[-1],
                              float((ecg_start - radar_start) / np.timedelta64(1, "s")))


def ecg_beats_s(ecg_mv: np.ndarray, fs: float) -> np.ndarray:
    """R-peak times (s) of a chest-strap ECG: 5-25 Hz band, peaks above half the typical R
    amplitude, at least 0.27 s apart (220 /min)."""
    sos = signal.butter(2, (5.0, 25.0), "bandpass", fs=fs, output="sos")
    x = signal.sosfiltfilt(sos, ecg_mv - np.median(ecg_mv))
    if abs(x.min()) > x.max():                                   # inverted lead
        x = -x
    peaks, _ = signal.find_peaks(x, height=0.5 * np.percentile(x, 99), distance=int(0.27 * fs))
    return peaks / fs


def heart_rate_bpm(beats_s: np.ndarray, start_s: float, stop_s: float) -> float:
    """Median heart rate from the R-R intervals inside [start, stop); NaN with fewer than 4 beats."""
    inside = beats_s[(beats_s >= start_s) & (beats_s < stop_s)]
    return float(60.0 / np.median(np.diff(inside))) if len(inside) >= 4 else float("nan")
