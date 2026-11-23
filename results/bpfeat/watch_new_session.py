"""Watch recordings/5min for a new session (not in labelled.py, no frozen prediction yet). When one has finished
recording (steps.csv present, adc_data.bin size unchanged over two polls), freeze its blind predictions with
run_blind_next.py (never reads its BP) and exit, printing the folder, so scoring can follow. Polls every 5 min.
python results/bpfeat/watch_new_session.py"""
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from labelled import PREREG, sessions  # noqa: E402

ROOT, POLL = Path("recordings/5min"), 300


def candidates() -> list[Path]:
    known = {p.name for p in sessions()}
    return [p for p in sorted(ROOT.iterdir()) if p.is_dir() and p.name not in known
            and not (PREREG / f"predictions_{p.name}.csv").exists() and (p / "adc_data.bin").exists()]


def main():
    sizes = {}
    while True:
        for p in candidates():
            n = (p / "adc_data.bin").stat().st_size
            if (p / "steps.csv").exists() and sizes.get(p) == n and n > 0:
                print("new session", p, flush=True)
                r = subprocess.run([sys.executable, "-X", "utf8", "results/bpfeat/run_blind_next.py", str(p)])
                print("frozen" if r.returncode == 0 else "run_blind_next FAILED", p, flush=True)
                return r.returncode
            sizes[p] = n
        time.sleep(POLL)


if __name__ == "__main__":
    sys.exit(main())
