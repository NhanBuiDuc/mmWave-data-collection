"""Phase calibration of the virtual channels and the check of the array geometry (implementation
plan A2), for wavebp_sbpdbp.

Adding the 12 channels in phase (steering, BeamDA) needs their fixed phase differences removed.
They are measured once per radar configuration on a corner reflector 1.00 m straight ahead
(`measure`): the coefficient of channel v is exp(j * (angle(r_0) - angle(r_v))) with r_v the time
mean at the reflector's range bin. Only the phase is corrected; amplitudes are reported, and a
channel more than 3 dB away from channel 0 is named, not changed. The coefficients contain every
fixed phase of the board, the inverted RX antennas too: nothing else may be applied on top.

The file is JSON in calibration/<calib_id>.json (keys as the plan's example, plus geometry_table,
created, source and amp_warnings) and names the radar configuration it was measured with
(cfg_sha256); `require` refuses another one. It is not `radarpipe.calibration` (calibration.json:
range bias and the residual phases of the direction display), which stays as it is.

`geometry_check` then tells which array geometry is true: a reflector 20 deg to the side and one
20 deg up must appear there after steering; the six ways of giving the three TX groups to the three
chirp slots and both signs of each axis are tried, and the one that fits both measurements is kept
in the file. `direct_positions` is the plan's cross-check with a reflector at 10 deg.

None of this has been run on the radar yet: the reflector recordings do not exist. The tests use
plane waves made in the test.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import hashlib
from itertools import permutations
import json
import os
from pathlib import Path

import numpy as np

from radarpipe.bp.geometry import positions, steer, steering_vector
from radarpipe.bp.wavebp_inputs import chest_bin, range_profiles_chunked
from radarpipe.io.recording import Recording

CALIB_DIR = Path("calibration")          # in the working directory (trial_v1), made when the first file is saved
REFLECTOR_M = 1.00                       # [OURS] plan A2: the reflector is 1.00 m straight ahead
SEARCH_M = (0.9, 1.1)                    # [OURS] plan A2: its bin is the strongest one in 0.9-1.1 m
CHECK_SEARCH_M = (0.9, 1.2)              # [OURS] off the axis it is up to 1 m / cos(20 deg) away
AMP_LIMIT_DB = 3.0                       # [OURS] plan A2 / H6: a channel further from channel 0 is reported
CHECK_DEG, CHECK_TOL_DEG = 20.0, 5.0     # [OURS] plan A2 / H7: reflector at +20 deg, peak within 5 deg of it
SCAN_DEG = np.arange(-60, 61)            # [OURS] plan A2: the peak is searched on a 1-degree grid
DIRECT_DEG = 10.0                        # [OURS] plan A2 step 4: at 10 deg the phase of |x| = 3 stays below pi


class CalibrationMismatch(ValueError):
    """The calibration does not belong to the radar configuration (or the channels) it is asked for."""


def config_sha256(config) -> str:
    """The name of a radar configuration: sha256 of the command lines as the Recorder stores them
    in meta.json ("\\n".join(config.capture_commands(0)) + "\\n"; the frame count and comment lines
    are not part of it)."""
    return hashlib.sha256(("\n".join(config.capture_commands(0)) + "\n").encode("utf-8")).hexdigest()


def calibration_coefficients(prof: np.ndarray, ref_bin: int) -> tuple[np.ndarray, np.ndarray]:
    """prof [frame, ch, bin] of a reflector straight ahead -> (unit-magnitude coefficients [ch] with
    channel 0 as the reference, amplitudes [ch] in dB relative to channel 0)."""
    r = prof[:, :, ref_bin].mean(axis=0)
    return np.exp(1j * (np.angle(r[0]) - np.angle(r))), 20 * np.log10(np.abs(r) / np.abs(r[0]))


def apply_calibration(prof: np.ndarray, coef: np.ndarray) -> np.ndarray:
    """prof [frame, ch, bin] with every channel multiplied by its coefficient (the type of prof is kept)."""
    return prof * np.asarray(coef).astype(prof.dtype, copy=False)[None, :, None]


@dataclass(eq=False)
class PhaseCalibration:
    """One calibration file. `geometry` is {"x": [...], "z": [...]} in lambda/2 per channel (None:
    use a table of `geometry.positions`); `geometry_check` is the report of `geometry_check`."""
    calib_id: str
    cfg_sha256: str
    distance_m: float
    ref_bin: int
    phase_coef: np.ndarray               # complex [n]
    amp_db: np.ndarray                   # float [n], relative to channel 0
    geometry: dict | None = None
    geometry_check: dict | None = None
    geometry_table: str = ""             # where `geometry` comes from: a table name, or the table and what the check changed
    created: str = ""
    source: str = ""                     # the recording it was measured on
    notes: list = field(default_factory=list)

    @property
    def amp_warnings(self) -> list[int]:
        """Channels whose amplitude is more than AMP_LIMIT_DB away from channel 0."""
        return [int(v) for v in np.flatnonzero(np.abs(self.amp_db) > AMP_LIMIT_DB)]

    def positions(self) -> np.ndarray | None:
        """(x, z) [n, 2] of the stored geometry, None when the file has none."""
        return None if not self.geometry else np.column_stack([self.geometry["x"], self.geometry["z"]]).astype(float)

    def require(self, cfg_sha256: str, channels: int | None = None) -> None:
        """Raise CalibrationMismatch unless the calibration was measured with this radar
        configuration (and, when given, has this number of channels)."""
        if self.cfg_sha256 != cfg_sha256:
            raise CalibrationMismatch(f"calibration {self.calib_id} is for radar configuration {self.cfg_sha256[:12]}..., "
                                      f"the data were recorded with {cfg_sha256[:12]}...: measure a new one")
        if channels is not None and len(self.phase_coef) != channels:
            raise CalibrationMismatch(f"calibration {self.calib_id} has {len(self.phase_coef)} channels, "
                                      f"the data {channels}")

    def save(self, path: Path) -> Path:
        """Write the file (its folder is made when missing); the old file is replaced in one step."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps({
            "calib_id": self.calib_id, "cfg_sha256": self.cfg_sha256, "distance_m": self.distance_m,
            "ref_bin": int(self.ref_bin), "phase_coef": [[float(c.real), float(c.imag)] for c in self.phase_coef],
            "amp_db": [float(a) for a in self.amp_db], "amp_warnings": self.amp_warnings,
            "geometry": self.geometry, "geometry_table": self.geometry_table, "geometry_check": self.geometry_check,
            "created": self.created, "source": self.source, "notes": self.notes}, indent=2)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
        return path

    @classmethod
    def load(cls, path: Path) -> "PhaseCalibration":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        coef = np.array([complex(re, im) for re, im in d["phase_coef"]])
        if not np.all(np.abs(coef) > 0):
            raise ValueError(f"{path}: a phase coefficient is zero")
        return cls(calib_id=str(d["calib_id"]), cfg_sha256=str(d["cfg_sha256"]), distance_m=float(d["distance_m"]),
                   ref_bin=int(d["ref_bin"]), phase_coef=coef / np.abs(coef),            # the phase only
                   amp_db=np.array(d["amp_db"], float), geometry=d.get("geometry"), geometry_check=d.get("geometry_check"),
                   geometry_table=d.get("geometry_table", ""), created=d.get("created", ""), source=d.get("source", ""),
                   notes=list(d.get("notes", [])))


def next_path(folder: Path = CALIB_DIR, when: datetime | None = None) -> Path:
    """calib_<YYYYMMDD>_<n>.json in `folder` with the first n that is free; the stem is the calib_id."""
    day = (when or datetime.now()).strftime("%Y%m%d")
    n = 1
    while (Path(folder) / f"calib_{day}_{n}.json").exists():
        n += 1
    return Path(folder) / f"calib_{day}_{n}.json"


# ---------------------------------------------------------------------- measuring
def reflector_profiles(recording: Recording, search_m: tuple[float, float]) -> tuple[np.ndarray, int]:
    """(range profiles [frame, ch, bin] of a whole recording up to the far end of `search_m`, the
    reflector's bin = the bin with the highest mean total power in `search_m`)."""
    cfg = recording.config
    gate = cfg.bin_gate(*search_m)
    prof = range_profiles_chunked(lambda a, b: recording.cube(slice(a, b)), cfg, 0, recording.num_frames, gate[1] + 1)
    if not len(prof):
        raise ValueError(f"{recording.path} holds no frame")
    return prof, chest_bin(prof, gate)


def measure(recording_dir: Path, distance_m: float = REFLECTOR_M, search_m: tuple[float, float] = SEARCH_M,
            calib_id: str | None = None, table: str = "angle") -> PhaseCalibration:
    """A calibration from a recording (`radarpipe record`: config_used.cfg, adc_data.bin) of a
    corner reflector `distance_m` straight ahead, about 10 s, the room empty. The geometry written
    is the table `table`, unchecked until `geometry_check` has run."""
    rec = Recording.load(recording_dir)
    cfg = rec.config
    prof, ref_bin = reflector_profiles(rec, search_m)
    coef, amp_db = calibration_coefficients(prof, ref_bin)
    pos = positions(cfg.tx_order, cfg.rx_channels, table)
    now = datetime.now()
    notes = [f"{rec.meta['bytes_missing']} bytes of the recording were lost"] if rec.meta.get("bytes_missing") else []
    return PhaseCalibration(
        calib_id=calib_id or now.strftime("calib_%Y%m%d_%H%M%S"), cfg_sha256=config_sha256(cfg),
        distance_m=float(distance_m), ref_bin=ref_bin, phase_coef=coef, amp_db=amp_db,
        geometry={"x": pos[:, 0].tolist(), "z": pos[:, 1].tolist()}, geometry_table=table,
        created=now.isoformat(timespec="seconds"), source=str(recording_dir), notes=notes)


def reflector_response(calib: PhaseCalibration, recording_dir: Path,
                       search_m: tuple[float, float] = CHECK_SEARCH_M) -> tuple[np.ndarray, int, Recording]:
    """(calibrated time-mean response [ch] at the reflector's bin, that bin, the recording) of a
    recording of the reflector somewhere else; CalibrationMismatch when it was made with another
    radar configuration."""
    rec = Recording.load(recording_dir)
    prof, bin_ = reflector_profiles(rec, search_m)
    calib.require(config_sha256(rec.config), prof.shape[1])
    return prof[:, :, bin_].mean(axis=0) * calib.phase_coef, bin_, rec


# ---------------------------------------------------------------------- the geometry
def candidate_geometries(pos: np.ndarray, n_tx: int) -> list[dict]:
    """Every geometry the check tries: the TX groups of `pos` (n_tx blocks of equal size, one per
    chirp slot) given to the slots in each order, with each sign of x and of z. "slots" (g0, g1,
    ...) means slot s holds the block that group g_s has in `pos`; the first entry is `pos` itself."""
    blocks = np.split(np.arange(len(pos)), n_tx)
    return [{"slots": order, "sign_x": sx, "sign_z": sz,
             "pos": pos[np.concatenate([blocks[g] for g in order])] * (sx, sz) + 0.0}       # + 0.0: no minus zero
            for order in permutations(range(n_tx)) for sx in (1, -1) for sz in (1, -1)]


def scan_peak(response: np.ndarray, pos: np.ndarray, axis: str) -> int:
    """Angle (deg, on SCAN_DEG) at which steering `response` [ch] along one axis ("az" with
    elevation 0, "el" with azimuth 0) gives the largest magnitude."""
    gain = [abs(steer(response, steering_vector(pos, *((a, 0) if axis == "az" else (0, a))))) for a in SCAN_DEG]
    return int(SCAN_DEG[int(np.argmax(gain))])


def check_geometry(pos: np.ndarray, n_tx: int, az_response: np.ndarray | None = None,
                   el_response: np.ndarray | None = None, true_deg: float = CHECK_DEG,
                   tol_deg: float = CHECK_TOL_DEG) -> dict:
    """Which of `candidate_geometries(pos, n_tx)` shows a reflector `true_deg` to the side
    (`az_response`: calibrated response [ch] at its bin) and one `true_deg` up (`el_response`) where
    they are, within `tol_deg`. The report lists every candidate with its peaks. "passed" needs both
    measurements and exactly one candidate that fits them: "which" says whether that is the geometry
    as given ("current") or another one ("alternative"); otherwise "none", "ambiguous" (several
    fit) or "incomplete" (a measurement is missing). "geometry" is the fitting one when passed."""
    measured = [(axis, r) for axis, r in (("az", az_response), ("el", el_response)) if r is not None]
    if not measured:
        raise ValueError("the geometry check needs the azimuth recording, the elevation recording or both")
    tried = []
    for i, cand in enumerate(candidate_geometries(pos, n_tx)):
        peaks = {axis: scan_peak(r, cand["pos"], axis) for axis, r in measured}
        tried.append({"slots": list(cand["slots"]), "sign_x": cand["sign_x"], "sign_z": cand["sign_z"],
                      "az_peak": peaks.get("az"), "el_peak": peaks.get("el"), "current": i == 0,
                      "fits": all(abs(p - true_deg) <= tol_deg for p in peaks.values()), "pos": cand["pos"]})
    fits = [t for t in tried if t["fits"]]
    if len(measured) < 2:
        which = "incomplete"
    else:
        which = "none" if not fits else "ambiguous" if len(fits) > 1 else "current" if fits[0]["current"] else "alternative"
    passed = which in ("current", "alternative")
    shown = fits[0] if passed else tried[0]
    report = {"az_true": None if az_response is None else true_deg, "az_found": shown["az_peak"],
              "el_true": None if el_response is None else true_deg, "el_found": shown["el_peak"],
              "tol_deg": tol_deg, "passed": passed, "which": which,
              "chosen": {k: shown[k] for k in ("slots", "sign_x", "sign_z")} if passed else None,
              "geometry": {"x": shown["pos"][:, 0].tolist(), "z": shown["pos"][:, 1].tolist()} if passed else None,
              "tried": [{k: v for k, v in t.items() if k != "pos"} for t in tried]}
    return report


def direct_positions(response: np.ndarray, true_deg: float = DIRECT_DEG) -> np.ndarray:
    """Plan A2 step 4: positions along one axis, relative to channel 0, straight from the phases of
    the calibrated response [ch] of a reflector `true_deg` off that axis:
    x_v - x_0 = -angle(r_v * conj(r_0)) / (pi * sin(true_deg)), float [ch] (round it: positions are
    whole lambda/2). Dividing by channel 0 removes the phase all channels share, which changes when
    the reflector is moved; 10 deg keeps the phase of a distance of 3 below pi."""
    return -np.angle(response * np.conj(response[0])) / (np.pi * np.sin(np.deg2rad(true_deg)))


def _direct_report(calib: PhaseCalibration, recordings: dict, pos: np.ndarray, deg: float) -> dict:
    """The cross-check of `geometry_check`: positions by `direct_positions` beside those of `pos`."""
    out = {"deg": deg}
    for axis, column in (("x", 0), ("z", 1)):
        if recordings.get(axis) is None:
            continue
        found = direct_positions(reflector_response(calib, recordings[axis])[0], deg)
        out[axis] = [int(v) for v in np.rint(found)]
        out[f"{axis}_raw"] = [round(float(v), 2) for v in found]
        out[f"{axis}_agrees"] = out[axis] == [int(v) for v in pos[:, column] - pos[0, column]]
    return out


def geometry_check(calib: PhaseCalibration, az_recording: Path | None = None, el_recording: Path | None = None,
                   true_deg: float = CHECK_DEG, tol_deg: float = CHECK_TOL_DEG, az_direct: Path | None = None,
                   el_direct: Path | None = None, direct_deg: float = DIRECT_DEG) -> dict:
    """Plan A2 steps 1-3 on recordings of the reflector `true_deg` to the side (`az_recording`,
    elevation 0) and `true_deg` up (`el_recording`, azimuth 0), about 1 m away: `check_geometry` on
    their calibrated responses, starting from the geometry in `calib`. The report (also the bins
    and the recordings) is stored in `calib.geometry_check`; when the check passes with another
    geometry than the current one, `calib.geometry` and `calib.geometry_table` are replaced by it.
    Nothing is written to disk: save the calibration afterwards. `az_direct` / `el_direct`
    (reflector at `direct_deg`) add the cross-check of step 4 as report["direct"]."""
    found = {axis: reflector_response(calib, path) for axis, path in (("az", az_recording), ("el", el_recording))
             if path is not None}
    if not found:
        raise ValueError("the geometry check needs the azimuth recording, the elevation recording or both")
    cfg = next(iter(found.values()))[2].config
    table = calib.geometry_table or "angle"
    pos = calib.positions()
    if pos is None:
        pos = positions(cfg.tx_order, cfg.rx_channels, table)
    report = check_geometry(pos, len(cfg.tx_order), *(found[a][0] if a in found else None for a in ("az", "el")),
                            true_deg=true_deg, tol_deg=tol_deg)
    report.update({f"{axis}_bin": int(found[axis][1]) for axis in found})
    report.update({f"{axis}_recording": str(path) for axis, path in (("az", az_recording), ("el", el_recording)) if path})
    if report["which"] == "alternative":
        chosen = report["chosen"]
        calib.geometry = report["geometry"]
        calib.geometry_table = (f"{table}/slots={','.join(map(str, chosen['slots']))}"
                                f"/x={chosen['sign_x']:+d}/z={chosen['sign_z']:+d}")
        pos = calib.positions()
    elif calib.geometry is None and report["passed"]:
        calib.geometry, calib.geometry_table = report["geometry"], table
    if az_direct is not None or el_direct is not None:
        report["direct"] = _direct_report(calib, {"x": az_direct, "z": el_direct}, pos, direct_deg)
    calib.geometry_check = report
    return report
