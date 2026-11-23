"""Loaders for public radar blood-pressure datasets, harmonised to our conventions.

Erlangen phase 1 (Schellenberger et al., Sci Data 2020, figshare 12186516, CC BY 4.0):
30 subjects, 24 GHz CW six-port radar I/Q at 2 kHz over the chest (supine, ~40 cm), Task Force
Monitor continuous BP waveform (`tfm_bp`) synchronised to the radar. Each .mat file is one
scenario (Resting, Valsalva, Apnea, TiltUp, TiltDown). We turn the radar into displacement (mm,
carrier independent) after ELLIPSE fitting (six-port I/Q imbalance, as the dataset paper does),
and resample radar and BP to 125 Hz for WaveBP. `PROCESSING` tags the cache: change it when the
processing changes, so stale .npz files are not reused (a model trained on them must be retrained).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from radarpipe.bp import signal as sig
from radarpipe.config import LIGHT_SPEED
from radarpipe.bp import wavebp_inputs as wavebp

ERLANGEN_CARRIER_HZ = 24.0e9
PROCESSING = "ellipse1"
FLAT_S = 0.5              # a CNAP recalibration holds the reading flat: reject windows containing one


@dataclass
class Record:
    subject: str
    scenario: str
    channels: np.ndarray      # [2, n] at 125 Hz (wavebp.radar_channels)
    abp: np.ndarray           # [n] mmHg at 125 Hz


def _load_mat(path: Path) -> dict:
    import scipy.io as sio
    try:
        m = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
        return {k: v for k, v in m.items() if not k.startswith("__")}
    except NotImplementedError:                       # MATLAB v7.3 = HDF5
        import h5py
        with h5py.File(path, "r") as f:
            return {k: np.array(f[k]).squeeze() for k in f.keys() if isinstance(f[k], h5py.Dataset)}


def _field(m: dict, *names):
    lower = {k.lower(): k for k in m}
    for n in names:
        if n.lower() in lower:
            return m[lower[n.lower()]]
    raise KeyError(f"none of {names} in {sorted(m)}")


def erlangen_record(path: Path) -> Record:
    m = _load_mat(path)
    fs_radar = float(_field(m, "fs_radar"))
    i, q = np.asarray(_field(m, "radar_i"), float), np.asarray(_field(m, "radar_q"), float)
    bp = np.asarray(_field(m, "tfm_bp"), float)
    fs_bp = float(_field(m, "fs_bp")) if any(k.lower() == "fs_bp" for k in m) else fs_radar * len(bp) / len(i)
    w, _, _ = sig.ellipse_to_circle(i + 1j * q)
    disp = sig.displacement_mm(w, LIGHT_SPEED / ERLANGEN_CARRIER_HZ)
    disp = sig.resample(disp, fs_radar, 500.0)                      # cheaper filtering below
    channels = wavebp.radar_channels(disp - disp.mean(), 500.0)
    abp = sig.resample(bp, fs_bp, wavebp.FS)
    n = min(channels.shape[1], len(abp))
    parts = path.stem.split("_")
    subject = next((p for p in parts if p.upper().startswith("GDN")), path.parent.name)
    scenario = next((p for p in parts if p.lower() in {"resting", "valsalva", "apnea", "tiltup", "tiltdown"}),
                    path.stem)
    return Record(subject, scenario, channels[:, :n].astype(np.float32), abp[:n].astype(np.float32))


def erlangen(root: Path, cache: Path | None = None, log=print) -> list[Record]:
    """All records under `root` (extracted zips); processed arrays cached as .npz."""
    cache = Path(cache or Path(root) / "processed")
    cache.mkdir(parents=True, exist_ok=True)
    out = []
    for path in sorted(Path(root).rglob("*.mat")):
        target = cache / f"{path.parent.name}_{path.stem}_{PROCESSING}.npz"
        if not target.exists():
            try:
                r = erlangen_record(path)
            except Exception as exc:                                  # keep going, report
                log(f"  skip {path.name}: {exc!r}")
                continue
            np.savez_compressed(target, subject=r.subject, scenario=r.scenario, channels=r.channels, abp=r.abp)
            log(f"  {path.parent.name}/{path.name}: {r.channels.shape[1] / wavebp.FS / 60:.1f} min")
        d = np.load(target)
        out.append(Record(str(d["subject"]), str(d["scenario"]), d["channels"], d["abp"]))
    return out


def valid_window(abp: np.ndarray) -> bool:
    """Reject reference artefacts: missing samples (NaN, e.g. GDN0003 Resting), out-of-range
    pressure, flat CNAP recalibration segments. NaN must be tested explicitly: every comparison
    with NaN is False, so the range checks alone would let it through."""
    if not np.all(np.isfinite(abp)) or abp.min() < 30 or abp.max() > 230 or np.ptp(abp) < 15:
        return False
    flat = np.r_[False, np.abs(np.diff(abp)) < 1e-3, False].astype(int)
    edges = np.flatnonzero(np.diff(flat))
    if len(edges) and np.max(edges[1::2] - edges[::2]) >= FLAT_S * wavebp.FS:
        return False
    sbp, dbp = wavebp.beat_values(abp)
    return len(sbp) >= 4 and len(dbp) >= 4


# ------------------------------------------------------------------ Zenodo vital-signs dataset
def read_xlsx(path: Path, sheet: int = 1) -> list[dict[str, str | None]]:
    """Rows of one worksheet as {header: text}, standard library only (an .xlsx is a zip of XML;
    no openpyxl dependency for one small table)."""
    import re
    import xml.etree.ElementTree as ET
    import zipfile
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    with zipfile.ZipFile(path) as z:
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            shared = ["".join(t.text or "" for t in si.iter(f"{ns}t"))
                      for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall(f"{ns}si")]
        rows = []
        for row in ET.fromstring(z.read(f"xl/worksheets/sheet{sheet}.xml")).iter(f"{ns}row"):
            cells = {}
            for c in row.findall(f"{ns}c"):
                v = c.find(f"{ns}v")
                text = None if v is None else shared[int(v.text)] if c.get("t") == "s" else v.text
                cells[re.match(r"[A-Z]+", c.get("r")).group()] = text
            rows.append(cells)
    header = rows[0]
    return [{header[col]: value for col, value in r.items() if header.get(col)} for r in rows[1:]]


def zenodo_participants(path: Path) -> list[dict]:
    """ParticipantsInfo.xlsx of Zenodo record 16760684 (Parralejo et al., Sci Data 2026, CC BY 4.0):
    110 people, 22-76 y, one cuff reading before the radar tests. Rows with a missing value are
    dropped. Keys: id, age, male, height_cm, weight_kg, bmi, sbp, dbp, hr_bpm, healthy."""
    out = []
    for r in read_xlsx(path):
        try:
            p = {"id": r["PARTICIPANT ID"], "age": float(r["AGE"]), "male": float(r["GENDER"] == "Male"),
                 "height_cm": float(r["HEIGHT (cm)"]), "weight_kg": float(r["WEIGHT (kg)"]),
                 "sbp": float(r["SYSTOLIC PRESSURE"]), "dbp": float(r["DIASTOLIC PRESSURE"]),
                 "hr_bpm": float(r["HEART RATE"]), "healthy": r.get("HEALTHY") == "YES"}
        except (KeyError, TypeError, ValueError):
            continue
        p["bmi"] = p["weight_kg"] / (p["height_cm"] / 100) ** 2
        out.append(p)
    return out
