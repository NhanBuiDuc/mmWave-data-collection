"""Integrity of the files the software's output depends on: BP models and calibration.

Risk control for "a wrong, corrupted or swapped model silently produces blood-pressure values"
(hazard H-07) and the Data Integrity principle of TFDA's cybersecurity guidance: every model
released for use is registered in `models/manifest.json` with its SHA-256 digest; at start the
file is hashed again and

    verified    digest matches the manifest       -> used
    unlisted    not in the manifest               -> used, but every output is marked UNVERIFIED
    modified    listed with a different digest    -> refused

    radarpipe model-register models/wavebp_erlangen.pt --note "3-fold, Erlangen phase 1"
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

MANIFEST = Path("models/manifest.json")
VERIFIED, UNLISTED, MODIFIED = "verified", "unlisted", "modified"


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        while block := f.read(chunk):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class Verdict:
    status: str            # verified | unlisted | modified
    sha256: str
    note: str = ""

    @property
    def usable(self) -> bool:
        return self.status != MODIFIED

    def describe(self, name: str) -> str:
        return {VERIFIED: f"{name}: integrity verified (sha256 {self.sha256[:12]})",
                UNLISTED: f"{name}: NOT in the model manifest, output is UNVERIFIED (sha256 {self.sha256[:12]})",
                MODIFIED: f"{name}: file differs from the registered one (sha256 {self.sha256[:12]}): refused"}[self.status]


def _load(manifest: Path) -> dict:
    return json.loads(Path(manifest).read_text(encoding="utf-8")) if Path(manifest).exists() else {}


def register(path: Path, note: str = "", manifest: Path = MANIFEST) -> Verdict:
    """Record the file's digest as the released version (overwrites an earlier entry)."""
    entries = _load(manifest)
    digest = sha256_file(path)
    entries[Path(path).name] = {"sha256": digest, "note": note, "bytes": Path(path).stat().st_size,
                                "registered": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    Path(manifest).parent.mkdir(parents=True, exist_ok=True)
    Path(manifest).write_text(json.dumps(entries, indent=2, sort_keys=True), encoding="utf-8")
    return Verdict(VERIFIED, digest, note)


def verify(path: Path, manifest: Path = MANIFEST) -> Verdict:
    digest = sha256_file(path)
    entry = _load(manifest).get(Path(path).name)
    if entry is None:
        return Verdict(UNLISTED, digest)
    return Verdict(VERIFIED if entry["sha256"] == digest else MODIFIED, digest, entry.get("note", ""))
