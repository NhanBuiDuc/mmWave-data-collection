"""Blind test on Bao (recordings/5min/20261105_Bao_lan1, 14th labelled subject) with the SCG-band heart-rate methods of
run_prereg_hrscg.py (hrscg TS, hrscg TS shrink 0.5, td TS, median), fit on the 13 earlier subjects (all their labelled
sessions; labels straight from the sessions' Omron readings). Step 'predict' (default) never reads Bao's BP; 'score'
does. -> results/bpfeat/32_prereg_bao/"""
import torch  # noqa: F401  (before numpy on this PC)
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import run_prereg_hrscg as HS  # noqa: E402

from radarpipe.bpstudy.manifest import readings  # noqa: E402
from radarpipe.recorder.store import load_session  # noqa: E402

OUT = Path("results/bpfeat/32_prereg_bao")
BAO = Path("recordings/5min/20261105_Bao_lan1")
TRAIN = [Path(p.replace("\\", "/")) for p in json.loads(Path("results/bpstudy/study13/protocol.json").read_text(encoding="utf-8"))["sessions"]]


def labels() -> pd.DataFrame:
    R = pd.concat([readings(load_session(f)) for f in TRAIN], ignore_index=True)
    R = R[R.sbp.notna()].rename(columns={"subject_id": "subject"})
    return R.groupby("subject")[["sbp", "dbp"]].mean()


def predict():
    OUT.mkdir(parents=True, exist_ok=True)
    assert BAO not in TRAIN
    C = HS.subject_values()
    S = labels().join(C)
    rows = []
    for t in ("sbp", "dbp"):
        for n, (x, k) in {"hrscg TS": ("hr_bpm", 1.0), "hrscg TS shrink 0.5": ("hr_bpm", 0.5), "td TS": ("td_ms", 1.0)}.items():
            a, b = HS.line(S.dropna(subset=[x]), x, t, k)
            rows.append({"test": "Bao", "target": t, "method": n, "x": float(C.loc["Bao", x]), "slope": b, "pred": a + b * float(C.loc["Bao", x])})
        rows.append({"test": "Bao", "target": t, "method": "median", "x": np.nan, "slope": 0.0, "pred": float(S[t].median())})
    P = pd.DataFrame(rows)
    P.to_csv(OUT / "predictions.csv", index=False)
    print("training subjects:", len(S), sorted(S.index))
    print(P.round(2).to_string(index=False))


def score():
    P = pd.read_csv(OUT / "predictions.csv")
    Rd = readings(load_session(BAO))
    D = pd.DataFrame([{**p.to_dict(), "reading_id": int(q.reading_id), "true": q[p.target], "abs_err": abs(p.pred - q[p.target])}
                      for _, p in P.iterrows() for _, q in Rd.iterrows()])
    D.to_csv(OUT / "scored.csv", index=False)
    print(D.round(1).to_string(index=False))
    print(D.groupby(["target", "method"]).abs_err.mean().unstack(0).round(2).to_string())


if __name__ == "__main__":
    score() if len(sys.argv) > 1 and sys.argv[1] == "score" else predict()
