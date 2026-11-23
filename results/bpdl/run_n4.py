"""N4 (PLAN.md round 2, written before scoring): the 200-Hz cardiac timing chain of L34 with beat SQI selection
(run_cardiac_timing.py --sqi). Accepted WITHOUT blood pressure if the median |LVET half 1 - half 2| over the labelled
sessions is lower than the original chain's; only then W-map-hr (DBP) and W-map-hr + median PP (SBP) with its Td and
hr_sp5 (as L34 / L37), permutation p with (Td, HR) shuffled together between subjects (1000). -> results/bpdl/n4.csv"""
import torch  # noqa: F401  (before numpy on this PC)
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import common as C  # noqa: E402
import run_radar_search14 as rs  # noqa: E402

ORIG, SQI = Path("results/bpfeat/25_cardiac_timing"), Path("results/bpfeat/25_cardiac_timing_sqi")


def main():
    rows = []
    for name, d in (("original", ORIG), ("sqi", SQI)):
        S = pd.read_csv(d / "cardiac_timing.csv")
        h = (S.lvet_half1_ms - S.lvet_half2_ms).abs()
        rows.append({"chain": name, "sessions": int(h.notna().sum()), "half_diff_med_ms": float(h.median()),
                     "reliable": int(S.reliable.sum()), "n_ok": int(S.n_ok.sum())})
    Rl = pd.DataFrame(rows).set_index("chain")
    print(Rl.round(2).to_string())
    accepted = Rl.loc["sqi", "half_diff_med_ms"] < Rl.loc["original", "half_diff_med_ms"]
    out = Rl.reset_index().assign(accepted=accepted)
    if accepted:
        rs.CT = SQI / "cardiac_timing.csv"
        R, X = rs.data()
        subj = sorted(R.subject.unique())
        Y = R.groupby("subject")[["sbp", "dbp"]].mean().loc[subj]
        td0, hr0 = X.loc[subj, "td_ms"], X.loc[subj, "hr_sp5"]

        def mae(td, hr):
            e = []
            for s in subj:
                _, Db = C.wmap_hr_values(Y.drop(s), td, hr, td[s], hr[s])
                t = R[R.subject == s]
                e.append((np.mean(np.abs(Db + float((Y.drop(s).sbp - Y.drop(s).dbp).median()) - t.sbp)),
                          np.mean(np.abs(Db - t.dbp))))
            return np.array(e)
        E = mae(td0, hr0)
        rng = np.random.default_rng(0)
        null = np.array([mae(pd.Series(td0.to_numpy()[q], index=subj), pd.Series(hr0.to_numpy()[q], index=subj)).mean(0)
                         for q in (rng.permutation(len(subj)) for _ in range(1000))])
        ns = [i for i, s in enumerate(subj) if s != "SamChen"]
        out = out.assign(sbp=E[:, 0].mean(), dbp=E[:, 1].mean(), sbp_wo_samchen=E[ns, 0].mean(),
                         dbp_wo_samchen=E[ns, 1].mean(), p_sbp=float((null[:, 0] <= E[:, 0].mean()).mean()),
                         p_dbp=float((null[:, 1] <= E[:, 1].mean()).mean()))
    out.to_csv("results/bpdl/n4.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
