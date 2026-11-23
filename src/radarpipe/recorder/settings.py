"""What a session may be recorded with: the Recorder's settings file and the phase calibration.

recorder_settings.json (option --settings of `radarpipe recorder`, read at F5 before any device
is touched):

    {"allowed_config_sha256": {"<64 hex>": "<what it is>", ...},    required, at least one
     "phase_calibration_dir": "calibration",                         optional
     "live_qc_throttle_s": 0.5}                                      optional

A session is recorded only with a radar configuration whose config_sha256 (`store.config_sha256`)
is a key of the list: sessions of different configurations cannot be trained on together, so a
cfg nobody decided on must not slip into a recording campaign (implementation plan A1, section 12).
The Recorder fails closed: a missing or unreadable file, or one without the list, stops the start
(`SettingsError`). Reviewing a recorded session needs no settings.

The phase calibration (`radarpipe.bp.phase_calibration`, made by `radarpipe bp calibrate`) is not
used while recording; the session only names in meta.json the one that belongs to it:
`choose_calibration`. A calibration of another radar configuration is never named.

No Qt here. The calibration module is imported when a calibration is looked for, not before.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re

from radarpipe.recorder.qc import THROTTLE_S

DEFAULT_FILE = Path("recorder_settings.json")       # in the working directory (trial_v1), like configs/
ALLOWED_KEY, CALIB_DIR_KEY, THROTTLE_KEY = "allowed_config_sha256", "phase_calibration_dir", "live_qc_throttle_s"
SHA256 = re.compile(r"[0-9a-f]{64}")


class SettingsError(ValueError):
    """The settings file cannot be used; the message says why."""


@dataclass(frozen=True)
class Settings:
    """The content of a settings file. `path` None: no settings file is in force (`load`)."""
    path: Path | None
    allowed: dict                          # config_sha256 -> what that configuration is
    calib_dir: Path | None = None          # where phase calibrations are looked for; None: the calibration module's folder
    qc_throttle_s: float = THROTTLE_S      # pause of the live QC after every chunk it reads

    def allows(self, sha: str) -> bool:
        """Whether a session may be recorded with the radar configuration of this config_sha256."""
        return self.path is None or sha in self.allowed


def _read(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except OSError as exc:
        raise SettingsError(exc.strerror or str(exc)) from None
    except ValueError as exc:
        raise SettingsError(f"not JSON ({exc})") from None
    if not isinstance(data, dict):
        raise SettingsError("not a JSON object")
    return data


def load(path: Path | None) -> Settings:
    """The settings of a file; SettingsError when it is missing, unreadable or lists no radar
    configuration. `path` None is a program that has no settings file (the quick test of
    train_RF-BP, which refuses a radar configuration by its model): the defaults, and `allows`
    refuses nothing."""
    if path is None:
        return Settings(None, {})
    data = _read(Path(path))
    allowed = data.get(ALLOWED_KEY)
    if not isinstance(allowed, dict) or not allowed:
        raise SettingsError(f'"{ALLOWED_KEY}" must be a list {{"<config_sha256>": "<what it is>"}} with at least one entry')
    wrong = [key for key in allowed if not SHA256.fullmatch(str(key))]
    if wrong:
        raise SettingsError(f'"{ALLOWED_KEY}": {wrong[0]!r} is not a sha256 (64 hex digits, lower case)')
    folder, throttle = data.get(CALIB_DIR_KEY), data.get(THROTTLE_KEY, THROTTLE_S)
    if folder is not None and not isinstance(folder, str):
        raise SettingsError(f'"{CALIB_DIR_KEY}" must be a folder name')
    if isinstance(throttle, bool) or not isinstance(throttle, (int, float)) or not 0 <= throttle <= 60:
        raise SettingsError(f'"{THROTTLE_KEY}" must be a number of seconds from 0 to 60')
    return Settings(Path(path), {str(key): str(value) for key, value in allowed.items()},
                    Path(folder) if folder else None, float(throttle))


def _newest(folder: Path, sha: str):
    """(path, calibration) of the newest readable calibration file of `folder` that was measured
    with the radar configuration `sha`, or None. Newest by the time written in the file
    (`created`), then by the file's own time; a file that cannot be read is passed over."""
    from radarpipe.bp.phase_calibration import PhaseCalibration
    found = []
    for path in sorted(Path(folder).glob("*.json")):
        try:
            calib = PhaseCalibration.load(path)
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if calib.cfg_sha256 == sha:
            found.append(((str(calib.created or ""), path.stat().st_mtime), path, calib))
    return max(found, key=lambda entry: entry[0])[1:] if found else None


def choose_calibration(sha: str, given: Path | None = None, folder: Path | None = None) -> tuple:
    """(calib_file, calib_id, folder searched) for meta.json of a session with the radar
    configuration `sha`. `given` (option --phase-calib) must be a calibration of that configuration:
    ValueError when it is of another one or cannot be read. Without it: the newest fitting file of
    `folder` (default: the calibration module's folder), or (None, None, folder) when there is none."""
    from radarpipe.bp.phase_calibration import CALIB_DIR, PhaseCalibration
    folder = Path(folder) if folder else CALIB_DIR
    if given is None:
        path, calib = _newest(folder, sha) or (None, None)
    else:
        try:
            path, calib = Path(given), PhaseCalibration.load(given)
            calib.require(sha)
        except OSError as exc:
            raise ValueError(exc.strerror or str(exc)) from None
        except (KeyError, TypeError) as exc:
            raise ValueError(f"not a phase-calibration file ({exc!r})") from None
    return (None, None, folder) if calib is None else (path.as_posix(), calib.calib_id, folder)
