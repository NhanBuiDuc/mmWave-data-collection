"""The 'hr5 population slope' method of run_prereg_phat.py (written 05/11 before Phat's BP was read: training median +
beta (HR - training median HR), beta from WHO-CARDIAC 8541 people, SBP 0.27, DBP 0.09 mmHg/bpm; no fitted slope) on the
14 subjects, with the pre-registered radar HR (SP5, hr_sp5) and the later SCG-band HR (hr_bpm). LOSO, with and without
SamChen, permutation p (HR shuffled between subjects, 2000). -> 33_search14/hr_popslope.csv"""
import torch  # noqa: F401  (before numpy on this PC)
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import run_radar_search14 as rs  # noqa: E402

BETA = {"sbp": 0.27, "dbp": 0.09}


def loso(R, Y, hr: pd.Series, t: str, beta: float) -> pd.Series:
    out = {}
    for s in Y.index:
        tr = Y.index.drop(s)
        out[s] = float(np.mean(np.abs(Y.loc[tr, t].median() + beta * (hr[s] - hr[tr].median()) - R[R.subject == s][t])))
    return pd.Series(out)


def main():
    R, X = rs.data()
    subjects = sorted(R.subject.unique())
    Y = R.groupby("subject")[["sbp", "dbp"]].mean().loc[subjects]
    rng = np.random.default_rng(0)
    rows = []
    for f in ("hr_sp5", "hr_bpm"):
        hr = X.loc[subjects, f]
        for t in ("sbp", "dbp"):
            e, m = loso(R, Y, hr, t, BETA[t]), loso(R, Y, hr, t, 0.0)
            null = np.array([loso(R, Y, pd.Series(hr.to_numpy()[rng.permutation(len(hr))], index=subjects), t, BETA[t]).mean()
                             for _ in range(2000)])
            rows.append({"hr": f, "target": t, "mae": e.mean(), "median_mae": m.mean(), "mae_ns": e.drop("SamChen").mean(),
                         "median_mae_ns": m.drop("SamChen").mean(), "p": float((null <= e.mean()).mean()),
                         "samchen_gain": m["SamChen"] - e["SamChen"]})
    D = pd.DataFrame(rows)
    D.to_csv(rs.OUT / "hr_popslope.csv", index=False)
    print(D.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
