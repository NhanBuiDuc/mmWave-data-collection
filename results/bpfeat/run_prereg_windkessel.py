"""Pre-registered blind test of the Windkessel DBP model (run_windkessel.py, REPORT (27)) on the NEXT labelled subject.
Frozen on 2026-11-05 after the 14 subjects, before any new subject exists:
    DBP  W-map[td_ms]: r = exp(-Td / tau), MAP kept, DBP = r x 3 MAP / (1 + 2 r); tau, MAP fitted on the 14 subjects
         (written to 36_prereg_windkessel/fit.json by 'fit'); Td = run_cardiac_timing.py td_ms of the new session
    SBP  median of the 14 subjects (W-map's SBP is worse in LOSO: 10.9 vs 7.7; kept as a record only)
    SBP  hr5 population slope (added 05/11 evening, REPORT (31), still before any new subject): median SBP + 0.27 x
         (SP5 HR - median SP5 HR of the 14), HR = run_body_feats.py hr_sp5 of the new session (WHO-CARDIAC slope)
    DBP  W-map-hr[td_ms, SP5] (added 05/11 evening, REPORT (32), still before any new subject): as W-map but the mean
         pressure follows HR: MAP + 0.15 x (SP5 HR - median SP5 HR of the 14) (WHO slopes), DBP = r x 3 MAP' / (1 + 2 r)
    SBP  W-map-hr DBP + median pulse pressure of the 14 (added 05/11 night, REPORT (45), before any new subject)
    baselines: median SBP / DBP of the 14 subjects
Steps: 'fit' (no new data), 'predict <session folder>' (or run_blind_next.py <folder>, which measures the session's
Td and SP5 HR first; never reads its BP), 'score <session folder>'. -> results/bpfeat/36_prereg_windkessel/"""
import torch  # noqa: F401  (before numpy on this PC)
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import run_radar_search14 as rs  # noqa: E402

from radarpipe.bpstudy.manifest import readings  # noqa: E402
from radarpipe.recorder.store import load_session  # noqa: E402

OUT = Path("results/bpfeat/36_prereg_windkessel")
CT = Path("results/bpfeat/25_cardiac_timing/cardiac_timing.csv")
BODY = Path("results/bpfeat/30_body/body_feats.csv")


def fit():
    OUT.mkdir(parents=True, exist_ok=True)
    R, X = rs.data()
    Y = R.groupby("subject")[["sbp", "dbp"]].mean()
    td = X.loc[Y.index, "td_ms"]
    F = {"subjects": sorted(Y.index), "tau_ms": float(np.median(-td / np.log(Y.dbp / Y.sbp))),
         "map": float(((Y.sbp + 2 * Y.dbp) / 3).median()), "sbp_median": float(Y.sbp.median()),
         "dbp_median": float(Y.dbp.median()), "hr_sp5_median": float(X.loc[Y.index, "hr_sp5"].median()),
         "beta_sbp": 0.27, "beta_dbp": 0.09, "pp_median": float((Y.sbp - Y.dbp).median()),
         "script_sha1": hashlib.sha1(Path(__file__).read_bytes()).hexdigest()[:8]}
    (OUT / "fit.json").write_text(json.dumps(F, indent=2), encoding="utf-8")
    print(F)


def predict(folder: Path):
    F = json.loads((OUT / "fit.json").read_text(encoding="utf-8"))
    C = pd.read_csv(CT)
    NEW = OUT / "new_features.csv"                                         # written by run_blind_next.py
    if folder.name not in set(C.session) and NEW.exists():
        C = pd.read_csv(NEW)
    row = C[C.session == folder.name]
    assert len(row) == 1, f"run run_blind_next.py {folder} (or run_cardiac_timing.py) first"
    subject = str(row.subject.iloc[0])
    assert subject not in F["subjects"], f"{subject} is a training subject"
    td = float(row.td_ms.iloc[0])
    b = pd.read_csv(BODY)
    if folder.name not in set(b.session) and NEW.exists():
        b = pd.read_csv(NEW)
    b = b[b.session == folder.name]
    assert len(b) == 1, f"run run_body_feats.py {folder.name} first"
    hr = float(b.hr_sp5.iloc[0])
    r = float(np.exp(-td / F["tau_ms"]))
    s_wk = 3 * F["map"] / (1 + 2 * r)
    P = pd.DataFrame([
        {"test": subject, "target": "dbp", "method": "W-map[td_ms]", "td_ms": td, "pred": r * s_wk},
        {"test": subject, "target": "sbp", "method": "W-map[td_ms] (record only)", "td_ms": td, "pred": s_wk},
        {"test": subject, "target": "dbp", "method": "W-map-hr[td_ms, SP5]", "td_ms": td,
         "pred": r * 3 * (F["map"] + (F["beta_sbp"] + 2 * F["beta_dbp"]) / 3 * (hr - F["hr_sp5_median"])) / (1 + 2 * r)},
        {"test": subject, "target": "sbp", "method": "W-map-hr DBP + median PP", "td_ms": td,
         "pred": r * 3 * (F["map"] + (F["beta_sbp"] + 2 * F["beta_dbp"]) / 3 * (hr - F["hr_sp5_median"])) / (1 + 2 * r)
                 + F["pp_median"]},
        {"test": subject, "target": "sbp", "method": "hr5 population slope", "td_ms": np.nan,
         "pred": F["sbp_median"] + F["beta_sbp"] * (hr - F["hr_sp5_median"])},
        {"test": subject, "target": "sbp", "method": "median", "td_ms": np.nan, "pred": F["sbp_median"]},
        {"test": subject, "target": "dbp", "method": "median", "td_ms": np.nan, "pred": F["dbp_median"]}])
    f = OUT / f"predictions_{folder.name}.csv"
    P["pred"] = P.pred.fillna(P.target.map({"sbp": F["sbp_median"], "dbp": F["dbp_median"]}))   # no usable radar
                                                                       # beat / HR: the median (set before any new subject)
    P.to_csv(f, index=False)
    print(P.round(1).to_string(index=False))
    print("frozen", f, hashlib.sha1(f.read_bytes()).hexdigest()[:8], "reliable td:", bool(row.reliable.iloc[0]))


def score(folder: Path):
    P = pd.read_csv(OUT / f"predictions_{folder.name}.csv")
    R = readings(load_session(folder))
    R = R[R.sbp.notna()]
    rows = [{**p, "reading_id": r.reading_id, "true": float(r[p["target"]]), "abs_err": abs(p["pred"] - float(r[p["target"]]))}
            for p in P.to_dict("records") for _, r in R.iterrows()]
    S = pd.DataFrame(rows)
    S.to_csv(OUT / f"scored_{folder.name}.csv", index=False)
    print(S.groupby(["target", "method"]).abs_err.mean().round(2).to_string())


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "fit"
    {"fit": lambda: fit(), "predict": lambda: predict(Path(sys.argv[2])), "score": lambda: score(Path(sys.argv[2]))}[step]()
