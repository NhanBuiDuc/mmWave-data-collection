"""BP round 15: is the radar quality gate (round 14) a general gain or specific to one method? Every radar member of
the stable calibration-free family (bench.free_candidates, alpha 100 / 1000, the robust and pp-route members, nearest
subject; whole-session blocks incl. rdm4best, + the beamshape bf block near each reading) ungated vs gated, leave one
subject out over the 7 labelled subjects. Weak sessions from 19_quality_gate/weak_share.csv (share > WEAK_SHARE)."""
import torch  # noqa: F401  (before numpy on this PC)
import re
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
FAMILY = r"a=(100|1000)$|^nearest|^pp route\[|^median \+"


def loso(R, f, t):
    return float(np.mean([np.mean(np.abs(f(R[R.subject != s], R[R.subject == s], t) - R[R.subject == s][t].to_numpy(float)))
                          for s in sorted(R.subject.unique())]))


def main():
    W = pd.read_csv(OUT / "weak_share.csv").iloc[0]
    weak = {s for s, v in W.items() if v > WEAK_SHARE}
    R, cols = table()
    F = bench.free_candidates(cols)
    med = F["median (subjects)"]
    rows = []
    for n, f in F.items():
        if "[" not in n or not re.search(FAMILY, n):
            continue
        for t in ("sbp", "dbp"):
            rows.append({"method": n, "target": t, "ungated": loso(R, f, t), "gated": loso(R, gated(f, weak, med), t)})
    T = pd.DataFrame(rows)
    T["gain"] = T.ungated - T.gated
    T.to_csv(OUT / "family_gate.csv", index=False)
    base = {t: loso(R, med, t) for t in ("sbp", "dbp")}
    pd.set_option("display.width", 200)
    for t in ("sbp", "dbp"):
        X = T[T.target == t]
        print(f"\n{t.upper()}: {len(X)} radar members; median {base[t]:.2f}")
        print(f"  gate helps in {int((X.gain > 1e-9).sum())}, hurts in {int((X.gain < -1e-9).sum())}; median gain {X.gain.median():+.2f}")
        print(f"  beating the median: ungated {int((X.ungated < base[t]).sum())}, gated {int((X.gated < base[t]).sum())}")
        print(X.sort_values("gated").head(8).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
