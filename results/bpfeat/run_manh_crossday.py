"""Cross-day one-point calibration (the product case): Manh's session of 05/10 (recordings/sessions/20261005_Manh_lan1,
7 readings) calibrates, his session of 05/11 (recordings/5min/20261105_Manh_lan1, 2 readings) is predicted. Step
'predict' (default) writes the predictions WITHOUT reading the 05/11 BP; step 'score' compares. Methods, fixed before:
    old reading 1          the first reading of 05/10 (a single cuff reading)
    old mean / old last    mean of the 7 readings / the last one
    old mean +- d/2        + reading-order offset: d = median (reading 1 - reading 2) of the 10 other two-reading subjects
    old mean + HR prior    + beta * (SP5 session rate 05/11 - 05/10), beta WHO-CARDIAC 0.27 (SBP) / 0.09 (DBP)
-> results/bpfeat/28_manh_crossday/"""
import torch  # noqa: F401  (before numpy on this PC)
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import run_prereg_phat as PH  # noqa: E402

from radarpipe.bpfeat.session_hr import session_hr  # noqa: E402
from radarpipe.bpstudy.manifest import readings  # noqa: E402
from radarpipe.recorder.store import load_session  # noqa: E402

OUT = Path("results/bpfeat/28_manh_crossday")
OLD, NEW = Path("recordings/sessions/20261005_Manh_lan1"), Path("recordings/5min/20261105_Manh_lan1")
BETA = {"sbp": 0.27, "dbp": 0.09}


def predict():
    OUT.mkdir(parents=True, exist_ok=True)
    old = readings(load_session(OLD)).sort_values("cuff_start_time")
    R, _ = PH.table()                                                      # study11: the 11 subjects, no 05/11 Manh
    two = R[R.subject != "Manh"].groupby("subject").filter(lambda g: len(g) == 2).sort_values(["subject", "reading_id"])
    new_ids = readings(load_session(NEW)).sort_values("cuff_start_time").reading_id.tolist()   # ids and times only
    h_old, h_new = session_hr(OLD, "SP5")["bpm"], session_hr(NEW, "SP5")["bpm"]
    rows = []
    for t in ("sbp", "dbp"):
        d = float(np.median(two.groupby("subject")[t].agg(lambda v: v.iloc[0] - v.iloc[1])))
        base = {"old reading 1": old[t].iloc[0], "old mean": old[t].mean(), "old last": old[t].iloc[-1]}
        for k, rid in enumerate(new_ids):
            p = dict(base)
            p["old mean +- d/2"] = old[t].mean() + (d / 2 if k == 0 else -d / 2)
            p["old mean + HR prior"] = old[t].mean() + BETA[t] * (h_new - h_old)
            rows += [{"target": t, "method": m, "reading_id": int(rid), "pred": float(v)} for m, v in p.items()]
    P = pd.DataFrame(rows)
    P.to_csv(OUT / "predictions.csv", index=False)
    (OUT / "inputs.json").write_text(json.dumps({"sp5_old": h_old, "sp5_new": h_new}, indent=2), encoding="utf-8")
    print("SP5 session rate 05/10", h_old, "05/11", h_new)
    print(P.pivot_table(index=["target", "method"], columns="reading_id", values="pred").round(1).to_string())


def score():
    P = pd.read_csv(OUT / "predictions.csv")
    new = readings(load_session(NEW)).set_index("reading_id")
    P["true"] = [new.loc[r, t] for r, t in zip(P.reading_id, P.target)]
    P["abs_err"] = (P.pred - P["true"]).abs()
    P.to_csv(OUT / "scored.csv", index=False)
    print(P.round(1).to_string(index=False))
    print(P.groupby(["target", "method"]).abs_err.mean().unstack(0).round(2).to_string())


if __name__ == "__main__":
    score() if len(sys.argv) > 1 and sys.argv[1] == "score" else predict()
