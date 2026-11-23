"""E2 (PLAN.md round 3, written before scoring): SBP = mean of hr-pop (L29: training median + 0.27 (HR - training
median HR), HR = hr_sp5) and W-map-hr + median PP (L37); DBP = W-map-hr (L34). LOSO; permutation p with (Td, HR)
shuffled together between subjects (1000). -> results/bpdl/e2.csv"""
import torch  # noqa: F401  (before numpy on this PC)
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import common as C  # noqa: E402
import run_radar_search14 as rs  # noqa: E402


def main():
    R, X = rs.data()
    subj = sorted(R.subject.unique())
    Y = R.groupby("subject")[["sbp", "dbp"]].mean().loc[subj]

    def mae(td, hr):
        e = []
        for s in subj:
            Yt = Y.drop(s)
            _, Db = C.wmap_hr_values(Yt, td, hr, td[s], hr[s])
            S37 = Db + float((Yt.sbp - Yt.dbp).median())
            S29 = Yt.sbp.median() + 0.27 * (hr[s] - hr.drop(s).median())
            t = R[R.subject == s]
            e.append((np.mean(np.abs((S37 + S29) / 2 - t.sbp)), np.mean(np.abs(S29 - t.sbp)), np.mean(np.abs(S37 - t.sbp))))
        return np.array(e)
    td, hr = X.loc[subj, "td_ms"], X.loc[subj, "hr_sp5"]
    E = mae(td, hr)
    rng = np.random.default_rng(0)
    null = np.array([mae(pd.Series(td.to_numpy()[q], index=subj), pd.Series(hr.to_numpy()[q], index=subj))[:, 0].mean()
                     for q in (rng.permutation(len(subj)) for _ in range(1000))])
    ns = [i for i, s in enumerate(subj) if s != "SamChen"]
    D = pd.DataFrame([{"sbp": E[:, 0].mean(), "sbp_wo_samchen": E[ns, 0].mean(), "p_sbp": float((null <= E[:, 0].mean()).mean()),
                       "sbp_l29": E[:, 1].mean(), "sbp_l37": E[:, 2].mean()}])
    D.to_csv("results/bpdl/e2.csv", index=False)
    print(D.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
