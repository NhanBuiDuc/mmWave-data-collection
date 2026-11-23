"""E5 (ERLANGEN_PLAN.md 2c, written before computing it): SBP = mean of E2 ((L29 + L37) / 2, run_e2.py) and the
Erlangen-pretrained CNN fine-tuned on our people (E4b-T1); DBP = L34. p over the 20 label permutations of E4b-T1
(run_erlangen_dl.py perm T1: person p scored on the readings of to[p]); E2 is recomputed on the same permuted labels.
-> results/bpdl/erlangen/e5.csv"""
import torch  # noqa: F401  (before numpy on this PC)
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import common as C  # noqa: E402
import run_radar_search14 as rs  # noqa: E402

OUT = Path("results/bpdl/erlangen")


def e2_sbp(R: pd.DataFrame, td: pd.Series, hr: pd.Series) -> pd.Series:
    Y = R.groupby("subject")[["sbp", "dbp"]].mean()
    out = {}
    for s in Y.index:
        Yt = Y.drop(s)
        _, Db = C.wmap_hr_values(Yt, td, hr, td[s], hr[s])
        S37 = Db + float((Yt.sbp - Yt.dbp).median())
        S29 = Yt.sbp.median() + 0.27 * (hr[s] - hr[Yt.index].median())
        out[s] = (S37 + S29) / 2
    return pd.Series(out)


def mae(R: pd.DataFrame, S: pd.Series) -> pd.Series:
    return pd.Series({s: float(np.mean(np.abs(S[s] - g.sbp))) for s, g in R.groupby("subject")})


def main():
    R0, X = rs.data()
    R0 = R0[["subject", "sbp", "dbp"]]
    persons = sorted(R0.subject.unique())
    assert persons == sorted(C.label_table().subject.unique())
    td, hr = X.loc[persons, "td_ms"], X.loc[persons, "hr_sp5"]
    T1 = pd.read_csv(OUT / "e4b_T1.csv", index_col=0).sbp
    E2 = e2_sbp(R0, td, hr)
    real = {"e2": mae(R0, E2), "t1": mae(R0, T1), "e5": mae(R0, (E2 + T1) / 2)}
    null = []
    for k in range(20):
        g = np.random.default_rng(1000 + k)
        to = dict(zip(persons, g.permutation(persons)))
        R = pd.concat([R0[R0.subject == to[p]].assign(subject=p) for p in persons], ignore_index=True)
        Tk = pd.read_csv(OUT / f"perm_pred_T1_{k}.csv", index_col=0).sbp
        null.append(mae(R, (e2_sbp(R, td, hr) + Tk) / 2).mean())
    null = np.array(null)
    D = pd.DataFrame([{"sbp": real["e5"].mean(), "sbp_wo_samchen": real["e5"].drop("SamChen").mean(),
                       "p_sbp": float((null <= real["e5"].mean()).mean()), "n_perm": len(null),
                       "sbp_e2": real["e2"].mean(), "sbp_t1": real["t1"].mean(),
                       "wins_vs_e2": int((real["e5"] < real["e2"]).sum())}])
    D.to_csv(OUT / "e5.csv", index=False)
    print(D.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
