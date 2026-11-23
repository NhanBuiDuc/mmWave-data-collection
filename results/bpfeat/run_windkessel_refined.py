"""The locked Windkessel DBP models (W-map, W-map-hr) and the SBP population slope with the radar timing measured on the
per-beat refined marks (run_cardiac_timing.py --refine; adopted on the H10 alone, run_beat_refine.py), against the
same models on the original marks. Order (set before the BP step): first the H10 check of the refined timing (AO
jitter, beat-interval error, AC jitter, share of ok windows), then the half-to-half stability of Td, then LOSO BP.
-> results/bpfeat/25_cardiac_timing_refined/compare.csv"""
import torch  # noqa: F401  (before numpy on this PC)
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
import run_radar_search14 as rs  # noqa: E402
import run_windkessel as wk  # noqa: E402
import run_windkessel_hr as wh  # noqa: E402

ORIG, REF = Path("results/bpfeat/25_cardiac_timing"), Path("results/bpfeat/25_cardiac_timing_refined")


def h10_check():
    rows = []
    for name, d in (("original", ORIG), ("refined", REF)):
        W = pd.read_csv(d / "windows.csv")
        rows.append({"marks": name, "ok_share": W.ok.mean(), "jit_ao_ms": W.jit_ao_ms.median(),
                     "ibi_mae_ms": W.ibi_mae_ms.median(), "jit_ac_hf_ms": W.jit_ac_hf_ms.median(),
                     "lvet_split_ms": (W.lvet_odd_hf - W.lvet_even_hf).abs().median()})
    print(pd.DataFrame(rows).round(2).to_string(index=False))
    for name, d in (("original", ORIG), ("refined", REF)):
        W = pd.read_csv(d / "windows.csv")
        k = W[W.ok]
        h = k.groupby("session").apply(lambda g: pd.Series({"h1": g[g.t0_s <= g.t0_s.median()].td_ms.median(),
                                                            "h2": g[g.t0_s > g.t0_s.median()].td_ms.median()})).dropna()
        print(name, "Td halves rho", round(stats.spearmanr(h.h1, h.h2)[0], 3), "n", len(h),
              "median |h1 - h2| ms", round(float((h.h1 - h.h2).abs().median()), 1))


def bp(ct: Path) -> dict:
    rs.CT = ct / "cardiac_timing.csv"
    R, X = rs.data()
    subjects = sorted(R.subject.unique())
    Y = R.groupby("subject")[["sbp", "dbp"]].mean().loc[subjects]
    td, hr = X.loc[subjects, "td_ms"], X.loc[subjects, "hr_sp5"]
    out = {}
    for m in ("W-map", "W-map-hr"):
        e = pd.Series({s: float(np.mean(np.abs((wk.predict(Y.drop(s), td, s, "W-map") if m == "W-map" else
                                                  wh.predict(Y.drop(s), td, hr, s))[1] - R[R.subject == s].dbp)))
                       for s in subjects})
        out[m] = (e.mean(), e.drop("SamChen").mean())
    return out


def main():
    h10_check()
    rows = []
    for name, d in (("original", ORIG), ("refined", REF)):
        for m, (a, b) in bp(d).items():
            rows.append({"marks": name, "model": m, "dbp": a, "dbp_ns": b})
    D = pd.DataFrame(rows)
    D.to_csv(REF / "compare.csv", index=False)
    print(D.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
