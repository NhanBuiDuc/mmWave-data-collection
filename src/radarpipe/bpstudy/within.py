"""Within-subject check (a different question from the cross-subject study, reported apart): on the training subject
only, leave one measured reading out, fit on the other anchors, predict the left-out anchor window. It asks whether
the radar follows BP changes inside one person (what a person-calibrated system relies on); it says nothing about a
person the model has not seen. Baseline: the mean of the other readings. Ridge, alpha fixed 10, as in PLAN.md.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from radarpipe.bpstudy.experiments import SETS, _prep, blocks, ridge_fit
from radarpipe.bpstudy.train import TARGETS


def loo(study: Path) -> pd.DataFrame:
    M = pd.read_csv(study / "manifest.csv")
    train = (M.split == "train").to_numpy()
    A = M[train & M.label_type.str.startswith("measured")].sort_values("radar_center")
    B = blocks(study, train)
    rows, Y = A.row.to_numpy(), A[list(TARGETS)].to_numpy(float)
    out = []
    base = np.mean([np.abs(np.delete(Y, i, 0).mean(0) - Y[i]) for i in range(len(Y))], 0)
    out.append({"model": "baseline: mean of the other readings", "mae_sbp": base[0], "mae_dbp": base[1]})
    for name, parts in SETS.items():
        F = np.concatenate([B[b].reshape(len(M), -1) for b in parts], 1)
        for qn in (False, True):
            err = []
            for i in range(len(rows)):
                keep = np.delete(np.arange(len(rows)), i)
                fit = np.zeros(len(M), bool)
                fit[rows[keep]] = True
                Z = _prep(F, fit, qn)
                err.append(np.abs(ridge_fit(Z[rows[keep]], Y[keep], 10.0)(Z[rows[i]:rows[i] + 1])[0] - Y[i]))
            e = np.mean(err, 0)
            out.append({"model": f"ridge_{name}{'_qn' if qn else ''}", "mae_sbp": e[0], "mae_dbp": e[1]})
    return pd.DataFrame(out)
