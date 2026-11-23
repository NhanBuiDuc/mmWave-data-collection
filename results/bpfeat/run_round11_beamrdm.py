"""Feature round 11: the rdm4 block (best40's main window feature) in the angle domain (bpstudy.variants.beam_rdm4,
63 beams + the board's array geometry), against the antenna rdm4, leave one subject out over the 7 labelled subjects,
whole-session features. Fixed methods of the earlier rounds with rdm4 swapped for rdm4best / rdm4beams."""
import torch  # noqa: F401  (before numpy on this PC)
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from radarpipe.bpfeat import bench
from radarpipe.bpstudy import data, variants
from radarpipe.spbench import adc
from radarpipe.spbench.bench2 import beam_weights

STUDY = Path("results/bpstudy/study7")
OUT = Path("results/bpfeat/16_beam_rdm4")


def blocks():
    path = OUT / "beam_rdm4.npz"
    if path.exists():
        z = np.load(path)
        return {k: z[k] for k in z.files}
    P = json.loads((STUDY / "protocol.json").read_text(encoding="utf-8"))
    acc: dict = {}
    for f in P["sessions"]:
        f = Path(f)
        for k, a in variants.beam_rdm4(data.cube(f), beam_weights(adc.recording(f).config, "grid63")).items():
            acc.setdefault(k, []).append(a)
        print(f.name, flush=True)
    out = {k: np.concatenate(v) for k, v in acc.items()}
    np.savez(OUT / "beam_rdm4_tmp.npz", **out)
    os.replace(OUT / "beam_rdm4_tmp.npz", path)
    return out


def loso(R, f, t):
    per = {}
    for s in sorted(R.subject.unique()):
        tr, te = R[R.subject != s], R[R.subject == s]
        per[s] = float(np.mean(np.abs(f(tr, te, t) - te[t].to_numpy(float))))
    return float(np.mean(list(per.values()))), per


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    R, cols = bench.reading_table(STUDY, None, None, extra=blocks())
    F = bench.free_candidates(cols)
    rows = []
    for name in F:
        if not any(f"[{b}]" in name for b in ("rdm4", "rdm4best", "rdm4beams")) and not name.startswith(("median (", "mean (")):
            continue
        for t in ("sbp", "dbp"):
            m, per = loso(R, F[name], t)
            rows.append({"candidate": name, "target": t, "loso_mae": m, **{f"s_{s}": v for s, v in per.items()}})
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "loso7.csv", index=False)
    P = T.pivot_table(index="candidate", columns="target", values="loso_mae")
    pd.set_option("display.width", 200)
    for b in ("rdm4", "rdm4best", "rdm4beams"):
        print(f"\n--- block {b}")
        print(P[P.index.str.contains(rf"\[{b}\]", regex=True)].sort_values("dbp").head(8).round(2).to_string())
    print("\n--- baselines")
    print(P[P.index.str.startswith(("median (", "mean ("))].round(2).to_string())


if __name__ == "__main__":
    main()
