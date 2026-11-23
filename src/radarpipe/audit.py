"""Tamper-evident audit log of what the software measured and decided.

One JSON object per line. Every record carries the SHA-256 of the previous record (`prev`), so a
record that is edited, removed or inserted later breaks the chain (`verify` finds the first bad
line). This is the audit log the TFDA cybersecurity guidance asks for under Data Integrity
(non-repudiation), and the evidence trail a clinical investigation needs: which software version
and model produced which value, from which recording, and whether the value was marked valid.

No personal data is written: a session is identified by its start time and an optional
operator-supplied subject code, never by a name.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import threading

GENESIS = "0" * 64


def _digest(line: str) -> str:
    return hashlib.sha256(line.encode("utf-8")).hexdigest()


class AuditLog:
    """Append-only log. Thread-safe: the live engine and the CLI write to the same file."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._prev = GENESIS
        if self.path.exists():
            lines = self.path.read_text(encoding="utf-8").splitlines()
            if lines:
                self._prev = _digest(lines[-1])

    def write(self, event: str, **fields) -> dict:
        record = {"time": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "event": event,
                  **fields, "prev": None}
        with self._lock:
            record["prev"] = self._prev
            line = json.dumps(record, sort_keys=True, default=str)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
            self._prev = _digest(line)
        return record


def default_path(root: Path = Path("logs")) -> Path:
    return Path(root) / f"audit-{datetime.now().strftime('%Y%m%d')}.jsonl"


def verify(path: Path) -> tuple[bool, int, str]:
    """(intact, records checked, message). The chain breaks at the first altered / missing line."""
    prev, count = GENESIS, 0
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            return False, count, f"line {number}: not valid JSON"
        if record.get("prev") != prev:
            return False, count, f"line {number}: chain broken (a record before it was changed, removed or inserted)"
        prev, count = _digest(line), count + 1
    return True, count, f"{count} records, chain intact"
