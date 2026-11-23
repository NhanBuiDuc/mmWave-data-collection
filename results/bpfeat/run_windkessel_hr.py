"""Windkessel split + population HR level (written before it was scored, 05/11 evening). W-map (run_windkessel.py)
keeps the mean pressure at the training median and only splits it by r = exp(-Td / tau), so its SBP moves the wrong
way for a fast heart (short Td -> high r -> lower SBP). Here the mean pressure also follows the heart rate with the
WHO-CARDIAC population slopes (no fitted slope): beta_MAP = (0.27 + 2 x 0.09) / 3 = 0.15 mmHg/bpm.
    MAP = median MAP of the training subjects + 0.15 (HR - median training HR)
    SBP = 3 MAP / (1 + 2 r),  DBP = r SBP,  tau fitted per fold as in run_windkessel.py (one parameter)
Primary: HR = hr_sp5 (the pre-registered chain), Td = td_ms. Variant: HR = hr_bpm (SCG band). LOSO over 14, with and
without SamChen; permutation p with (Td, HR) shuffled together between subjects (1000). Added after (32), picked after
scoring: 'hr_sp5 + gate' = the median for a subject whose radar timing is not reliable (run_cardiac_timing flag:
Farchan, phuoc_thien). Added 05/11 night (REPORT (45)): 'hr_sp5 + PP' = SBP as this DBP + the training median pulse
pressure (500 permutations). -> 33_search14/windkessel_hr.csv"""
import torch  # noqa: F401  (before numpy on this PC)
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import run_radar_search14 as rs  # noqa: E402

BETA_MAP = (0.27 + 2 * 0.09) / 3


def predict(Y: pd.DataFrame, td: pd.Series, hr: pd.Series, s: str) -> tuple[float, float]:
    tr = Y.index
    tau = float(np.median(-td[tr] / np.log(Y.dbp / Y.sbp)))
    r = float(np.exp(-td[s] / tau))
    m = float(((Y.sbp + 2 * Y.dbp) / 3).median()) + BETA_MAP * (hr[s] - float(hr[tr].median()))
    S = 3 * m / (1 + 2 * r)
    return S, r * S


def loso(R, Y, td, hr, gate: pd.Series | None = None) -> pd.DataFrame:
    rows = []
    for s in Y.index:
        p = predict(Y.drop(s), td, hr, s)
        if gate is not None and not gate[s]:                               # radar timing unreliable: the median
            p = (float(Y.drop(s).sbp.median()), float(Y.drop(s).dbp.median()))
        t = R[R.subject == s]
        rows.append({"subject": s, "sbp": float(np.mean(np.abs(p[0] - t.sbp))), "dbp": float(np.mean(np.abs(p[1] - t.dbp)))})
    return pd.DataFrame(rows).set_index("subject")


def main():
    R, X = rs.data()
    subjects = sorted(R.subject.unique())
    Y = R.groupby("subject")[["sbp", "dbp"]].mean().loc[subjects]
    td = X.loc[subjects, "td_ms"]
    rng = np.random.default_rng(0)
    out = []
    for f in ("hr_sp5", "hr_bpm"):
        hr = X.loc[subjects, f]
        E = loso(R, Y, td, hr)
        null = []
        for _ in range(1000):
            k = rng.permutation(len(subjects))
            N = loso(R, Y, pd.Series(td.to_numpy()[k], index=subjects), pd.Series(hr.to_numpy()[k], index=subjects))
            null.append(N.mean())
        null = pd.DataFrame(null)
        for t in ("sbp", "dbp"):
            out.append({"hr": f, "target": t, "mae": E[t].mean(), "mae_ns": E[t].drop("SamChen").mean(),
                        "p": float((null[t] <= E[t].mean()).mean()), "samchen": E.loc["SamChen", t]})
    hr = X.loc[subjects, "hr_sp5"]                                         # added 05/11 night: SBP = this DBP + the
    pp = lambda Y, t, h, s: predict(Y, t, h, s)[1] + float((Y.sbp - Y.dbp).median())   # training median pulse pressure
    sb = lambda t, h: pd.Series({s: float(np.mean(np.abs(pp(Y.drop(s), t, h, s) - R[R.subject == s].sbp))) for s in subjects})
    E = sb(td, hr)
    null = np.array([sb(pd.Series(td.to_numpy()[k], index=subjects), pd.Series(hr.to_numpy()[k], index=subjects)).mean()
                     for k in (rng.permutation(len(subjects)) for _ in range(500))])
    out.append({"hr": "hr_sp5 + PP", "target": "sbp", "mae": E.mean(), "mae_ns": E.drop("SamChen").mean(),
                "p": float((null <= E.mean()).mean()), "samchen": E["SamChen"]})
    rel = pd.read_csv(Path("results/bpfeat/25_cardiac_timing/cardiac_timing.csv")).groupby("subject").reliable.any()
    E = loso(R, Y, td, X.loc[subjects, "hr_sp5"], rel)                     # added after (32), picked after scoring
    for t in ("sbp", "dbp"):
        out.append({"hr": "hr_sp5 + gate", "target": t, "mae": E[t].mean(), "mae_ns": E[t].drop("SamChen").mean(),
                    "p": np.nan, "samchen": E.loc["SamChen", t]})
    D = pd.DataFrame(out)
    D.to_csv(rs.OUT / "windkessel_hr.csv", index=False)
    print("median: SBP 7.69 / DBP 7.24 (w/o SamChen 5.39 / 4.95)")
    print(D.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
