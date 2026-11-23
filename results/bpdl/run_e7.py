"""E7 (ERLANGEN_PLAN.md 2e, written before computing it): DBP = mean of the L34 prediction (W-map-hr on the
25_cardiac_timing Td, hr_sp5) and the E6b one (W-map-hr on Td from the ICG-taught LVET network, beat-set RR / HR).
1000 label permutations (person p scored on the readings of to[p]; features fixed; both models refitted).
-> results/bpdl/erlangen/e7.csv"""
import torch  # noqa: F401  (before numpy on this PC)
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import common as C  # noqa: E402
import run_radar_search14 as rs  # noqa: E402

OUT = Path("results/bpdl/erlangen")
N_PERM = 1000


def dbp(R, td, hr) -> pd.Series:
    Y = R.groupby("subject")[["sbp", "dbp"]].mean()
    return pd.Series({s: float(C.wmap_hr_values(Y.drop(s), td, hr, td[s], hr[s])[1]) for s in Y.index})


def mae(R, P: pd.Series) -> pd.Series:
    return pd.Series({s: float(np.mean(np.abs(P[s] - g.dbp))) for s, g in R.groupby("subject")})


def main():
    R0, X = rs.data()
    R0 = R0[["subject", "sbp", "dbp"]]
    persons = sorted(R0.subject.unique())
    t34, h34 = X.loc[persons, "td_ms"], X.loc[persons, "hr_sp5"]
    W = pd.read_csv(OUT / "e6_windows.csv")
    L = W[W.labelled]
    t6, h6 = L.groupby("person").td_net.median(), 60e3 / L.groupby("person").rr_ms.median()
    assert sorted(t6.index) == persons

    def run(R):
        return mae(R, dbp(R, t34, h34)), mae(R, dbp(R, t6, h6)), mae(R, (dbp(R, t34, h34) + dbp(R, t6, h6)) / 2)
    e34, e6, e7 = run(R0)
    g = np.random.default_rng(0)
    null = []
    for _ in range(N_PERM):
        to = dict(zip(persons, g.permutation(persons)))
        Rp = pd.concat([R0[R0.subject == to[p]].assign(subject=p) for p in persons], ignore_index=True)
        null.append(run(Rp)[2].mean())
    null = np.array(null)
    B = C.score(R0, C.median_baseline(R0)).dbp
    D = pd.DataFrame([{"dbp": e7.mean(), "dbp_wo_samchen": e7.drop("SamChen").mean(),
                       "p_dbp": (1 + (null <= e7.mean()).sum()) / (1 + N_PERM), "dbp_l34": e34.mean(), "dbp_e6b": e6.mean(),
                       "base_dbp": B.mean(), "wins_vs_base": int((e7 < B).sum()), "wins_vs_l34": int((e7 < e34).sum()),
                       "r_pred_l34_e6b": dbp(R0, t34, h34).corr(dbp(R0, t6, h6))}])
    D.to_csv(OUT / "e7.csv", index=False)
    print(D.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
