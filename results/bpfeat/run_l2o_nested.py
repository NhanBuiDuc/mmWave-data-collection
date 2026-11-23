"""Honest number for run_l2o.py (two valid subjects, eight train): for every valid pair the method is CHOSEN on the
eight training subjects only (their own leave-one-subject-out over the run_l2o family), then applied to the pair.
Rules: 'min' (lowest inner MAE) and '1se' (the no-radar median unless the 'min' method beats it by more than one
standard error of the inner per-subject differences).
Every inner fold trains on 7 subjects; all 120 seven-subject sets are fit once and cached.
-> results/bpfeat/22_l2o/nested.csv"""
import torch  # noqa: F401  (before numpy on this PC)
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import run_l2o as L  # noqa: E402
import run_prereg_new3 as N  # noqa: E402

from radarpipe.recorder import process as P  # noqa: E402

OUT = Path("results/bpfeat/22_l2o")


def seven_sets(R, C, subjects):
    path = OUT / "seven.csv"
    if path.exists():
        return pd.read_csv(path)
    rows = []
    for k, S in enumerate(itertools.combinations(subjects, 7)):
        tr, te = R[R.subject.isin(S)], R[~R.subject.isin(S)]
        for n, f in C.items():
            for t in ("sbp", "dbp"):
                try:
                    e = L.per_subject(f, tr, te, t)
                except (ValueError, np.linalg.LinAlgError):
                    continue
                rows += [{"train": "+".join(S), "method": n, "target": t, "subject": s, "mae": v} for s, v in e.items()]
        if k % 10 == 0:
            print("seven-subject sets", k + 1, "/ 120", flush=True)
    T = pd.DataFrame(rows)
    T.to_csv(path, index=False)
    return T


def main():
    R, cols = N.table()
    W = N.weak_shares()
    weak = {s for s, v in W.items() if v > P.WEAK_SHARE}
    subjects = sorted(R.subject.unique())
    C = L.family(cols, weak)
    T = seven_sets(R, C, subjects)
    look = T.set_index(["target", "train", "subject", "method"]).mae.sort_index()
    outer = pd.read_csv(OUT / "splits.csv")
    rows = []
    for pair in itertools.combinations(subjects, 2):
        eight = [s for s in subjects if s not in pair]
        for t in ("sbp", "dbp"):
            inner = {}
            for s in eight:
                key = "+".join(x for x in eight if x != s)
                inner[s] = look.loc[(t, key, s)]
            M = pd.DataFrame(inner)                                          # [method, held-out subject]
            M = M.dropna()
            score = M.mean(axis=1)
            best = score.idxmin()
            d = M.loc[best] - M.loc["median (subjects)"]
            one_se = best if d.mean() + d.std(ddof=1) / np.sqrt(len(d)) < 0 else "median (subjects)"
            O = outer[(outer.valid == "+".join(pair)) & (outer.target == t)].set_index("method").valid_mae
            for rule, m in (("min", best), ("1se", one_se)):
                rows.append({"valid": "+".join(pair), "target": t, "rule": rule, "chosen": m, "inner_mae": float(score[m]),
                             "valid_mae": float(O[m]), "median_valid_mae": float(O["median (subjects)"])})
    D = pd.DataFrame(rows)
    D.to_csv(OUT / "nested.csv", index=False)
    pd.set_option("display.width", 200)
    print(D.groupby(["target", "rule"])[["inner_mae", "valid_mae", "median_valid_mae"]].mean().round(3).to_string())
    print((D.valid_mae - D.median_valid_mae).groupby([D.target, D.rule]).agg(["mean", lambda v: int((v < 0).sum()),
                                                                              lambda v: int((v > 0).sum())]).round(3))
    print(D.groupby(["target", "rule"]).chosen.agg(lambda v: v.value_counts().head(3).to_dict()).to_string())


if __name__ == "__main__":
    main()
