"""Do the radar pulse-arrival features (run_pulse_map.py) carry BP? Two stages, in this order:
  1. stability, no BP read: Spearman between the first- and second-half values across the 15 sessions; a feature goes
     on only if rho >= 0.6 (rule written before stage 2 ran)
  2. BP, the 14 subjects (Manh's two sessions averaged): Spearman with subject-mean SBP / DBP (+ permutation p, and the
     family-wise p over the stable features), LOSO line[f] (Theil-Sen, as run_radar_search14) against the median, with
     and without SamChen, and the nested choice over the run_radar_search14 family plus these lines.
-> results/bpfeat/34_pulse_map/bp.csv, stability.csv"""
import torch  # noqa: F401  (before numpy on this PC)
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
import run_radar_search14 as rs  # noqa: E402

PM = Path("results/bpfeat/34_pulse_map")
FEATS = ["pat_med_ms", "pat_p90_ms", "pat_spread_ms", "pat_slope", "rel_share"]
RHO_MIN = 0.6


def gate_and_test(S: pd.DataFrame, FEATS: list[str], OUT: Path):
    """S: one row per session with FEATS and FEATS + '_h1' / '_h2'; writes OUT / stability.csv, bp.csv."""
    B = pd.read_csv(rs.BODY)[["session", "subject"]]
    S = S.merge(B, on="session")
    stab = []
    for f in FEATS:
        ok = S[[f + "_h1", f + "_h2"]].dropna()
        rho = stats.spearmanr(ok[f + "_h1"], ok[f + "_h2"])[0] if len(ok) > 3 else np.nan
        stab.append({"feature": f, "sessions": len(ok), "rho_halves": rho, "stable": rho >= RHO_MIN})
    stab = pd.DataFrame(stab)
    stab.to_csv(OUT / "stability.csv", index=False)
    print(stab.round(2).to_string(index=False))
    print(S[["session"] + FEATS].round(1).to_string(index=False))
    keep = list(stab[stab.stable].feature)
    if not keep:
        print("no stable feature: stage 2 not run")
        return

    R, X = rs.data()
    subjects = sorted(R.subject.unique())
    P = S.groupby("subject")[keep].mean()
    P = P.fillna(P.median())                                               # a session without the feature: the median
    clash = {f: f + "_new" for f in keep if f in X.columns}                # same name as a run_radar_search14 feature
    P, keep = P.rename(columns=clash), [clash.get(f, f) for f in keep]
    X = X.join(P).loc[subjects]
    Y = R.groupby("subject")[["sbp", "dbp"]].mean().loc[subjects]
    rng = np.random.default_rng(0)
    rows = []
    for t in ("sbp", "dbp"):
        rho =np.array([stats.spearmanr(X[f], Y[t], nan_policy="omit")[0] for f in keep])
        null = np.array([np.nanmax(np.abs([stats.spearmanr(X[f], p, nan_policy="omit")[0] for f in keep]))
                         for p in (rng.permutation(Y[t].to_numpy()) for _ in range(2000))])
        for f, r in zip(keep, rho):
            single = np.array([abs(stats.spearmanr(X[f], p, nan_policy="omit")[0]) for p in (rng.permutation(Y[t].to_numpy()) for _ in range(2000))])
            rows.append({"target": t, "feature": f, "rho": r, "p_single": float((single >= abs(r)).mean()),
                         "p_family": float((null >= abs(r)).mean())})
    C =pd.DataFrame(rows)
    print(C.round(3).to_string(index=False))

    rs.FEATS = rs.FEATS + keep
    methods = rs.METHODS | {f"line[{f}]": rs.line(f) for f in keep}
    rs.METHODS = methods
    L = rs.evaluate(R, X, [(s,) for s in subjects], methods)
    summ = L.groupby(["method", "target"]).mae.mean().unstack()
    summ = summ.join(L[L.valid != "SamChen"].groupby(["method", "target"]).mae.mean().unstack(), rsuffix=" w/o SamChen")
    print(summ.loc[["median"] + [f"line[{f}]" for f in keep]].round(2).to_string())
    nested = []
    for s in subjects:
        rest = R[R.subject != s]
        inner = rs.evaluate(rest, X, [(q,) for q in subjects if q != s], methods)
        Yr = rest.groupby("subject")[["sbp", "dbp"]].mean()
        for t in ("sbp", "dbp"):
            best = inner[inner.target == t].groupby("method").mae.mean().idxmin()
            nested.append({"subject": s, "target": t, "chosen": best,
                           "mae": float(np.mean(np.abs(methods[best](Yr, X, s, t) - R[R.subject == s][t])))})
    N = pd.DataFrame(nested)
    print("nested:", N.groupby("target").mae.mean().round(2).to_dict(), "w/o SamChen:",
          N[N.subject != "SamChen"].groupby("target").mae.mean().round(2).to_dict())
    print(N.groupby("target").chosen.agg(lambda v: v.value_counts().to_dict()).to_string())
    pd.concat([C.assign(kind="corr"), summ.reset_index().assign(kind="loso"),
               N.assign(kind="nested")]).to_csv(OUT / "bp.csv", index=False)
    print(X[keep].join(Y).round(1).to_string())


def main():
    gate_and_test(pd.read_csv(PM / "sessions.csv"), FEATS, PM)


if __name__ == "__main__":
    main()
