"""Blind test of the SCG-band heart rate (run_cardiac_timing.py: beats on the 18-35 Hz envelope of the radar
acceleration, radar only; per session hr_bpm and diastolic time td_ms) as a BP predictor, on SamChen and ChengChun,
fixed BEFORE their BP was read (05/11): the 11 earlier subjects of study11 (their labels only; study11 holds no 05/11
session except Phat) fit, the two are predicted once. A subject's value = its reliable sessions' mean (all sessions
when none is reliable).
    hrscg TS            Theil-Sen of subject-mean BP on hr_bpm
    hrscg TS shrink 0.5 the slope halved
    td TS               Theil-Sen on td_ms (Windkessel: diastolic time)
    median              the median of the 11
Step 'predict' (default) writes predictions only; 'score' reads the two subjects' BP. -> results/bpfeat/31_prereg_hrscg/"""
import torch  # noqa: F401  (before numpy on this PC)
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import run_prereg_phat as PH  # noqa: E402
from run_round5_hr import theil_sen  # noqa: E402

from radarpipe.bpstudy.manifest import readings  # noqa: E402
from radarpipe.recorder.store import load_session  # noqa: E402

OUT = Path("results/bpfeat/31_prereg_hrscg")
CT = Path("results/bpfeat/25_cardiac_timing/cardiac_timing.csv")
TESTS = {"SamChen": Path("recordings/5min/20261105_SamChen_lan1"), "ChengChun": Path("recordings/5min/20261105_ChengChun_lan1")}


def subject_values() -> pd.DataFrame:
    C = pd.read_csv(CT)
    C = C[C.reliable].groupby("subject")[["hr_bpm", "td_ms"]].mean().combine_first(C.groupby("subject")[["hr_bpm", "td_ms"]].mean())
    return C


def line(S, x, y, shrink=1.0):
    _, b = theil_sen(S[x].to_numpy(float), S[y].to_numpy(float))
    b *= shrink
    return float(np.median(S[y] - b * S[x])), b


def predict():
    OUT.mkdir(parents=True, exist_ok=True)
    R, _ = PH.table()                                                      # study11: 11 subjects, no SamChen / ChengChun
    assert not set(TESTS) & set(R.subject)
    C = subject_values()
    S = R.groupby("subject")[["sbp", "dbp"]].mean().join(C)
    rows = []
    for t in ("sbp", "dbp"):
        fits = {"hrscg TS": ("hr_bpm", 1.0), "hrscg TS shrink 0.5": ("hr_bpm", 0.5), "td TS": ("td_ms", 1.0)}
        for n, (x, k) in fits.items():
            a, b = line(S, x, t, k)
            for s in TESTS:
                rows.append({"test": s, "target": t, "method": n, "x": float(C.loc[s, x]), "slope": b, "pred": a + b * float(C.loc[s, x])})
        for s in TESTS:
            rows.append({"test": s, "target": t, "method": "median", "x": np.nan, "slope": 0.0, "pred": float(S[t].median())})
    P = pd.DataFrame(rows)
    P.to_csv(OUT / "predictions.csv", index=False)
    print(P.round(2).to_string(index=False))


def score():
    P = pd.read_csv(OUT / "predictions.csv")
    rows = []
    for s, f in TESTS.items():
        Rd = readings(load_session(f))
        for _, p in P[P.test == s].iterrows():
            for _, q in Rd.iterrows():
                rows.append({**p.to_dict(), "reading_id": int(q.reading_id), "true": q[p.target], "abs_err": abs(p.pred - q[p.target])})
    D = pd.DataFrame(rows)
    D.to_csv(OUT / "scored.csv", index=False)
    print(D.round(1).to_string(index=False))
    print(D.groupby(["target", "method", "test"]).abs_err.mean().unstack().assign(pooled=lambda d: d.mean(1)).round(2).to_string())


if __name__ == "__main__":
    score() if len(sys.argv) > 1 and sys.argv[1] == "score" else predict()
