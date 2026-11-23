"""P1 (PLAN.md, written before scoring): Windkessel with the time constant scaled by the heart period, tau = c x RR
(Bikia et al., Sci Rep 2024: tau = 0.7 T MAP / PP), so DBP / SBP = exp(-(Td / RR) / c) depends on the diastolic
fraction only. c = median over the training subjects of -Td / (RR ln(DBP / SBP)); everything else as W-map-hr
(run_windkessel_hr.py: MAP = training median + 0.15 (HR - training median HR), HR = hr_sp5) and its SBP = DBP + the
training median pulse pressure (L37). Same features as L34: td_ms, lvet_ms (RR = Td + LVET) of 25_cardiac_timing.
LOSO over the labelled subjects; permutation p with (Td, LVET, HR) shuffled together between subjects (1000).
-> results/bpdl/tau_rr.csv"""
import torch  # noqa: F401  (before numpy on this PC)
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "bpfeat"))
import run_radar_search14 as rs  # noqa: E402

BETA_MAP = (0.27 + 2 * 0.09) / 3


def predict(Y, td, rr, hr, s, model):
    tr = Y.index
    if model.endswith("tau"):
        tau = float(np.median(-td[tr] / np.log(Y.dbp / Y.sbp)))
        r = float(np.exp(-td[s] / tau))
    else:
        c = float(np.median(-(td[tr] / rr[tr]) / np.log(Y.dbp / Y.sbp)))
        r = float(np.exp(-(td[s] / rr[s]) / c))
    m = float(((Y.sbp + 2 * Y.dbp) / 3).median())
    if model.startswith("W-map-hr"):
        m += BETA_MAP * (hr[s] - float(hr[tr].median()))
    S = 3 * m / (1 + 2 * r)
    return S, r * S, r * S + float((Y.sbp - Y.dbp).median())


def loso(R, Y, td, rr, hr, model):
    rows = []
    for s in Y.index:
        S, D, Spp = predict(Y.drop(s), td, rr, hr, s, model)
        t = R[R.subject == s]
        rows.append({"subject": s, "sbp": np.mean(np.abs(S - t.sbp)), "dbp": np.mean(np.abs(D - t.dbp)),
                     "sbp_pp": np.mean(np.abs(Spp - t.sbp))})
    return pd.DataFrame(rows).set_index("subject")


def main():
    R, X = rs.data()
    subj = sorted(R.subject.unique())
    Y = R.groupby("subject")[["sbp", "dbp"]].mean().loc[subj]
    td, hr = X.loc[subj, "td_ms"], X.loc[subj, "hr_sp5"]
    rr = td + X.loc[subj, "lvet_ms"]
    base = pd.DataFrame({s: Y.drop(s).median() for s in subj}).T
    B = pd.DataFrame({"sbp": [np.mean(np.abs(base.loc[s, "sbp"] - R[R.subject == s].sbp)) for s in subj],
                      "dbp": [np.mean(np.abs(base.loc[s, "dbp"] - R[R.subject == s].dbp)) for s in subj]}, index=subj)
    rng = np.random.default_rng(0)
    out = []
    for model in ("W-map-hr crr", "W-map crr", "W-map-hr tau", "W-map tau"):
        E = loso(R, Y, td, rr, hr, model)
        null = []
        for _ in range(1000):
            k = rng.permutation(len(subj))
            sh = lambda v: pd.Series(v.to_numpy()[k], index=subj)
            null.append(loso(R, Y, sh(td), sh(rr), sh(hr), model).mean())
        null = pd.DataFrame(null)
        for t in ("sbp", "dbp", "sbp_pp"):
            b = B[t[:3]]
            out.append({"model": model, "target": t, "mae": E[t].mean(), "base": b.mean(), "wins": int((E[t] < b).sum()),
                        "mae_wo_samchen": E[t].drop("SamChen").mean(), "base_wo_samchen": b.drop("SamChen").mean(),
                        "p": float((null[t] <= E[t].mean()).mean())})
    D = pd.DataFrame(out)
    Path("results/bpdl").mkdir(parents=True, exist_ok=True)
    D.to_csv("results/bpdl/tau_rr.csv", index=False)
    pd.set_option("display.width", 200)
    print(D.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
