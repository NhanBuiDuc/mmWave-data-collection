"""Exploratory, 11 labelled subjects (after Phat's blind test): does ANY session-level radar feature rank the
subjects' mean SBP / DBP beyond chance? Every column of the bench blocks (whole-session means), bf beamshape and the
session heart rates; Spearman per feature, family-wise p from the max |rho| over all features under 5000 permutations
of the subjects' BP. A feature found here is a hypothesis for the next subject, not a result.
-> results/bpfeat/26_feature_scan/"""
import torch  # noqa: F401  (before numpy on this PC)
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
import run_prereg_phat as PH  # noqa: E402

OUT = Path("results/bpfeat/26_feature_scan")
PERM = 5000


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    R, cols = PH.table()
    feats = [c for k, v in cols.items() for c in v] + ["hrq_bpm", "hrq_conf", "hrq_iqr", "hr5_bpm"]
    S = R.groupby("subject")[feats + ["sbp", "dbp"]].mean()
    X = S[feats].rank().to_numpy(float)
    ok = np.isfinite(X).all(0) & (np.nanstd(X, 0) > 0)
    X, names = X[:, ok], [f for f, k in zip(feats, ok) if k]
    Xc = (X - X.mean(0)) / X.std(0)
    rng = np.random.default_rng(0)
    rows = []
    for t in ("sbp", "dbp"):
        y = S[t].rank().to_numpy(float)
        rho = Xc.T @ ((y - y.mean()) / y.std()) / len(y)
        null = np.array([np.abs(Xc.T @ ((p - p.mean()) / p.std()) / len(p)).max() for p in (rng.permutation(y) for _ in range(PERM))])
        for n, r in zip(names, rho):
            rows.append({"target": t, "feature": n, "block": n.rsplit("_", 1)[0], "rho": r, "p_single": stats.spearmanr(S[n], S[t])[1],
                         "p_family": float((null >= abs(r)).mean())})
        print(f"{t}: {len(names)} features, max |rho| {np.abs(rho).max():.2f}; null max |rho| 95th pct {np.quantile(null, 0.95):.2f}")
    D = pd.DataFrame(rows).sort_values(["target", "p_family", "p_single"])
    D.to_csv(OUT / "scan.csv", index=False)
    pd.set_option("display.width", 200)
    for t in ("sbp", "dbp"):
        print(D[D.target == t].head(12).round(3).to_string(index=False))
    print(S[["sbp", "dbp", "hr5_bpm", "hrq_bpm"]].round(1).sort_values("sbp").to_string())


if __name__ == "__main__":
    main()
