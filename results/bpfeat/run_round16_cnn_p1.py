"""BP round 16: DBP per Omron reading from two different gated radar models, and their mean (fixed, no selection):
    CNN  mean prediction of the gated best40 CNN members A, A_swa, A_logf (3 seeds each) at the reading's measured
         anchor window (results/bpstudy/loso7g, one anchor per reading)
    P1   median + ridge on the residuals of rdm4best, gated (run_round14_gate.py)
Leave one subject out over the 7 labelled subjects; the weak subject (Farchan) gets the median in every member."""
import torch  # noqa: F401  (before numpy on this PC)
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from radarpipe.bpfeat import bench
from radarpipe.recorder.process import WEAK_SHARE

sys.path.insert(0, str(Path(__file__).parent))
from run_round12_ens import table  # noqa: E402
from run_round14_gate import gated  # noqa: E402

OUT = Path("results/bpfeat/19_quality_gate")
FOLD = {"Manh": "manh", "Jeff": "jeff", "phuoc_thien": "thien", "Leon": "leon", "Tin": "tin", "YingLi": "yingli"}


def cnn_predictions(fold: str) -> pd.DataFrame:
    P = []
    for arm in ("A", "A_swa", "A_logf"):
        for d in sorted(Path(f"results/bpstudy/loso7g/runs_{fold}").glob(f"*_{arm}_seed*")):
            if d.name.split("_", 2)[2].rsplit("_seed", 1)[0] != arm:
                continue
            q = pd.read_csv(d / "predictions.csv")
            q = q[(q.split == "test") & q.label_type.str.startswith("measured", na=False)]
            P.append(q[["session_id", "reading_id", "p_dbp"]])
    return pd.concat(P).groupby(["session_id", "reading_id"]).p_dbp.mean().reset_index()


def main():
    W = pd.read_csv(OUT / "weak_share.csv").iloc[0]
    weak = {s for s, v in W.items() if v > WEAK_SHARE}
    R, cols = table()
    F = bench.free_candidates(cols)
    med = F["median (subjects)"]
    p1 = gated(F["median + 1 ridge resid[rdm4best] a=1000"], weak, med)
    rows = []
    for s in sorted(R.subject.unique()):
        tr, te = R[R.subject != s], R[R.subject == s].copy()
        te["median"] = med(tr, te, "dbp")
        te["P1"] = p1(tr, te, "dbp")
        if s in weak:
            te["CNN"] = te["median"]
        else:
            c = cnn_predictions(FOLD[s]).rename(columns={"p_dbp": "CNN"})
            te = te.merge(c, left_on=["session", "reading_id"], right_on=["session_id", "reading_id"], how="left")
        te["mean(CNN, P1)"] = 0.5 * (te["CNN"] + te["P1"])
        rows.append(te[["subject", "reading_id", "dbp", "median", "P1", "CNN", "mean(CNN, P1)"]])
    D = pd.concat(rows)
    D.to_csv(OUT / "cnn_p1_dbp.csv", index=False)
    rng = np.random.default_rng(0)
    per = {m: D.assign(e=(D[m] - D.dbp).abs()).groupby("subject").e.mean() for m in ("median", "P1", "CNN", "mean(CNN, P1)")}
    for m, v in per.items():
        d = (v - per["median"]).to_numpy()
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(20000)]
        print(f"{m:14s} DBP {v.mean():.2f}  vs median {d.mean():+.2f} [{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}]"
              f"  per subject {v.round(2).to_dict()}")
    r = D[["P1", "CNN"]].sub(D.dbp, axis=0)
    print("correlation of the P1 and CNN errors:", round(float(r.corr().iloc[0, 1]), 2))


if __name__ == "__main__":
    main()
