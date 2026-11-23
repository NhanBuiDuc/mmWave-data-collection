"""Two subjects valid, the rest train (asked 04/11): every pair of the 10 labelled subjects (45 splits) is held out,
every method is fit on the other 8 and scored on the pair. Valid MAE of a split = mean of the two subjects' own MAE
(each subject counts once, whatever its number of readings); a method's score = mean over the 45 splits.

Methods: the whole calibration-free family (bench.free_candidates, whole-session blocks + rdm4best / rdm4beams + bf
beamshape near each reading), the heart-rate lines (run_round5_hr.hr_ts), and every one of them also with the
quality gate (run_round14_gate.gated: weak training subjects out of the fit, a weak valid subject gets the median).
Reading many methods' valid scores and keeping the best is a selection on these same splits: the best score is
optimistic, the honest number is a nested one (choose on the 8 training subjects only, apply to the pair).
-> results/bpfeat/22_l2o/"""
import torch  # noqa: F401  (before numpy on this PC)
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import run_prereg_new3 as N  # noqa: E402
from run_round5_hr import hr_ts  # noqa: E402
from run_round14_gate import gated  # noqa: E402

from radarpipe.bpfeat import bench  # noqa: E402
from radarpipe.recorder import process as P  # noqa: E402

OUT = Path("results/bpfeat/22_l2o")


def family(cols, weak):
    F = {n: f for n, f in bench.free_candidates(cols).items() if not n.startswith("forest")}   # forests: slow, never good
    F |= {"hr TS": hr_ts(), "hr TS gated": hr_ts(gated=True), "hr TS gated shrink 0.5": hr_ts(gated=True, shrink=0.5)}
    med = F["median (subjects)"]
    G = {f"{n} +gate": gated(f, weak, med) for n, f in F.items() if not n.startswith(("median (", "mean ("))}
    return F | G


def per_subject(f, tr, te, t):
    return {s: float(np.mean(np.abs(f(tr, g, t) - g[t].to_numpy(float)))) for s, g in te.groupby("subject")}


def l2o(R, C, subjects):
    rows = []
    for pair in itertools.combinations(subjects, 2):
        tr, va = R[~R.subject.isin(pair)], R[R.subject.isin(pair)]
        for n, f in C.items():
            for t in ("sbp", "dbp"):
                try:
                    e = per_subject(f, tr, va, t)
                except (ValueError, np.linalg.LinAlgError):
                    continue
                rows.append({"valid": "+".join(pair), "method": n, "target": t, "valid_mae": float(np.mean(list(e.values()))),
                             **{f"e_{s}": v for s, v in e.items()}})
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    R, cols = N.table()
    W = N.weak_shares()
    weak = {s for s, v in W.items() if v > P.WEAK_SHARE}
    subjects = sorted(R.subject.unique())
    print("subjects", subjects, "weak", weak, flush=True)
    C = family(cols, weak)
    print(len(C), "methods x 45 splits", flush=True)
    T = l2o(R, C, subjects)
    T.to_csv(OUT / "splits.csv", index=False)
    S = T.groupby(["target", "method"]).agg(valid_mae=("valid_mae", "mean"), sd=("valid_mae", "std"),
                                             within5=("valid_mae", lambda v: float((v <= 5).mean())), splits=("valid_mae", "size"))
    S = S[S.splits == 45].reset_index()
    S.to_csv(OUT / "summary.csv", index=False)
    pd.set_option("display.width", 220)
    for t in ("sbp", "dbp"):
        G = S[S.target == t].sort_values("valid_mae")
        med = G[G.method == "median (subjects)"].valid_mae.iloc[0]
        print(f"\n=== {t.upper()}: median (no radar) {med:.2f}; {int((G.valid_mae < med).sum())} of {len(G)} methods below it")
        print(G.head(15).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
