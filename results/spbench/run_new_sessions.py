"""Heart-rate check of new recordings (no BP read): the recorder's live code replayed (run_live_replay.replay, chains
E0 / SP1 / SP4) against the Polar H10, the weak-heartbeat share of the radar step (bpfeat run_round14_gate.weak_share)
and the 1-Hz line artefact check on 60-s windows (dsp.artefacts.line_artefacts).
Usage: run_new_sessions.py <folder> [<folder> ...] -> results/spbench/new_sessions_<first folder name>.csv"""
import torch  # noqa: F401  (before numpy on this PC)
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parents[1] / "bpfeat"))
import run_live_replay as LR  # noqa: E402
from run_round14_gate import weak_share  # noqa: E402

from radarpipe.dsp import artefacts, slowtime  # noqa: E402
from radarpipe.spbench import adc, est  # noqa: E402


def lines(folder: Path) -> float:
    rec = adc.recording(folder)
    fs = rec.config.frame_rate_hz
    n = int(min(rec.num_frames, 600 * fs))
    c = adc.range_variants(folder, names=("D0",), frames=n)["D0"]
    flags = []
    for s in range(0, n - int(60 * fs) + 1, int(30 * fs)):
        x = c["rF"][s:s + int(60 * fs)].astype(np.complex128)
        disp = slowtime.site_signal(x[:, :, est.chest_bin(x, c["r"], "motion")], c["lam"])[3]
        flags.append(artefacts.line_artefacts(disp, fs)[0] >= artefacts.MIN_LINES)
    return float(np.mean(flags))


def main():
    folders = [Path(a) for a in sys.argv[1:]]
    rows = []
    for f in folders:
        row = {"recording": f.name, "weak_share": weak_share(f), "line_share": lines(f)}
        for chain in ("E0", "SP1", "SP4"):
            D = LR.replay(f, chain)
            row |= {f"{chain}_mae": float(D.abs_err.mean()), f"{chain}_bias": float((D.shown - D.h10).median()),
                    f"{chain}_within5": float((D.abs_err <= 5).mean()), "h10_mean": float(D.h10.mean())}
        rows.append(row)
        print(row, flush=True)
    T = pd.DataFrame(rows)
    T.to_csv(Path("results/spbench") / f"new_sessions_{folders[0].name}.csv", index=False)
    pd.set_option("display.width", 250)
    print(T.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
