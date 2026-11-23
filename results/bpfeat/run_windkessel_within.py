"""Does the Windkessel mechanism hold WITHIN a session? Cuff reading 1 is taken before the radar step, the last reading
after it; the radar diastolic time of the second half of the step minus the first half (refined marks,
25_cardiac_timing_refined, ok windows) against the change of DBP / SBP between the readings (Windkessel: longer Td ->
lower ratio). Then the one-cuff-reading use: reading 2 from reading 1, SBP minus the median drop of the other sessions
(as run_one_point.py), DBP either the same way or as the Windkessel ratio r1 exp(-dTd / tau) x the predicted SBP
(tau = the between-subject fit, 1.13 s). Written 05/11 night, after the locked methods; not a locked method itself.
-> results/bpfeat/44_windkessel_within/within.csv"""
import torch  # noqa: F401  (before numpy on this PC)
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
import run_radar_search14 as rs  # noqa: E402

from radarpipe.bpstudy.manifest import readings  # noqa: E402
from radarpipe.recorder.store import load_session  # noqa: E402

OUT = Path("results/bpfeat/44_windkessel_within")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    W = pd.read_csv("results/bpfeat/25_cardiac_timing_refined/windows.csv")
    W = W[W.ok]
    rows = []
    for s, g in W.groupby("session"):
        if s == "20261005_Manh_lan1" or len(g) < 4:                        # old radar config, 1 ok window
            continue
        R = readings(load_session(rs.folder(s)))
        R = R[R.sbp.notna()].sort_values("reading_id")
        if len(R) < 2:
            continue
        h = g.t0_s <= g.t0_s.median()
        a, b = R.iloc[0], R.iloc[-1]
        rows.append({"session": s, "dTd": g[~h].td_ms.median() - g[h].td_ms.median(),
                     "dRR": g[~h].rr_ms.median() - g[h].rr_ms.median(), "s1": a.sbp, "d1": a.dbp, "s2": b.sbp, "d2": b.dbp})
    D = pd.DataFrame(rows)
    D["dratio"] = D.d2 / D.s2 - D.d1 / D.s1
    for x in ("dTd", "dRR"):
        r, p = stats.spearmanr(D[x], D.dratio)
        print(f"{x} vs change of DBP/SBP: rho {r:+.2f} p {p:.2f} (n {len(D)})")
    tau = 1129.2                                                           # 36_prereg_windkessel/fit.json
    err = []
    for i, q in D.iterrows():
        o = D.drop(i)
        s2 = q.s1 + np.median(o.s2 - o.s1)
        err.append({"session": q.session, "sbp": abs(s2 - q.s2), "dbp_drop": abs(q.d1 + np.median(o.d2 - o.d1) - q.d2),
                    "dbp_windkessel": abs((q.d1 / q.s1) * np.exp(-q.dTd / tau) * s2 - q.d2)})
    E = pd.DataFrame(err)
    D.merge(E, on="session").to_csv(OUT / "within.csv", index=False)
    print(E.drop(columns="session").mean().round(2).to_dict())


if __name__ == "__main__":
    main()
