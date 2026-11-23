"""The labelled sessions: the only recordings with real Omron readings (every other BP table was filled in by hand and is
never read). The 15 sessions of the 14 subjects up to 05/11, in the order the scripts have always used, then each new
session once its blind test is scored: `python results/bpfeat/labelled.py add <folder>` refuses a session whose
frozen predictions were not scored (run_blind_next.py, then run_prereg_windkessel.py score), so no new subject reaches a
training set before its blind test. Then `python results/bpfeat/run_refresh_all.py` recomputes everything."""
import json
import sys
from pathlib import Path

BASE = [Path("recordings/sessions/20261005_Manh_lan1")] + [Path("recordings/5min") / n for n in (
    "20261102_Jeff_lan1", "20261103_phuoc_thien_lan1", "20261103_Farchan_lan1", "20261103_Leon_lan1", "20261103_Tin_lan1",
    "20261103_YingLi_lan1", "20261104_Ha_lan1", "20261104_Phuc_lan1", "20261104_Minh_lan1", "20261105_Phat_lan1",
    "20261105_Manh_lan1", "20261105_SamChen_lan1", "20261105_ChengChun_lan1", "20261105_Bao_lan1")]
EXTRA = Path("results/bpfeat/labelled_extra.json")
PREREG = Path("results/bpfeat/36_prereg_windkessel")


def sessions() -> list[Path]:
    extra = json.loads(EXTRA.read_text(encoding="utf-8")) if EXTRA.exists() else []
    return BASE + [Path(p) for p in extra]


def add(folder: Path) -> None:
    if not (PREREG / f"scored_{folder.name}.csv").exists():
        raise SystemExit(f"{folder.name}: no scored blind test in {PREREG} - run run_blind_next.py and score it first")
    if folder.name in {p.name for p in sessions()}:
        print(folder.name, "already labelled")
        return
    extra = json.loads(EXTRA.read_text(encoding="utf-8")) if EXTRA.exists() else []
    EXTRA.write_text(json.dumps(extra + [folder.as_posix()], indent=2), encoding="utf-8")
    print("added", folder.name, "->", len(sessions()), "labelled sessions")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "add":
        add(Path(sys.argv[2]))
    else:
        print("\n".join(p.as_posix() for p in sessions()))
