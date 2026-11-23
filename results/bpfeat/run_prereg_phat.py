"""Blind test on the 11th labelled subject (Phat, recordings/5min/20261105_Phat_lan1). Fit on the 10 earlier subjects
(results/bpstudy/study11: train 10, test Phat), apply once. Methods fixed before Phat's BP was read:
    PREREG_next.md     SBP hr TS gated; DBP P1[rdm4], nearest subject[bf beamshape] k=1, P1[rdm4best] + quality gate
    REPORT.md (17)     hr5 TS, hr5 TS + gate, blend hr5 TS + P1[rdm4best] + gate (SP5 session heart rate), SBP and DBP
    addendum (survey)  hr5 TS shrink 0.5, hr5 population slope (WHO-CARDIAC); SBP = predicted DBP + median pulse pressure
    all against the median of the training subjects.
Step 'predict' (default) writes the predictions WITHOUT reading Phat's BP; step 'score' compares them with the Omron
readings, then leave one subject out over all 11 for the same fixed methods.
-> results/bpfeat/24_prereg_phat/"""
import torch  # noqa: F401  (before numpy on this PC)
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import run_prereg_new3 as N  # noqa: E402
from run_hr5_bp import hr_line  # noqa: E402
from run_round14_gate import gated, weak_share  # noqa: E402

from radarpipe.bpfeat import experiments as E, features as F  # noqa: E402
from radarpipe.bpfeat.session_hr import session_hr  # noqa: E402
from radarpipe.bpstudy import data, variants  # noqa: E402
from radarpipe.recorder import process as P  # noqa: E402
from radarpipe.recorder.store import load_session  # noqa: E402
from radarpipe.spbench import adc  # noqa: E402
from radarpipe.spbench.bench2 import beam_weights  # noqa: E402

PREV = N.OUT                                   # 21_prereg_new3: the first 10 sessions, same order as study11
N.STUDY = Path("results/bpstudy/study11")
N.OUT = OUT = Path("results/bpfeat/24_prereg_phat")
PHAT = Path("recordings/5min/20261105_Phat_lan1")
N.SESSIONS = N.SESSIONS + ((PHAT, "phat"),)


def beam_blocks() -> dict:
    path = OUT / "beam_rdm4.npz"
    if path.exists():
        z = np.load(path)
        return {k: z[k] for k in z.files}
    z = np.load(PREV / "beam_rdm4.npz")
    new = variants.beam_rdm4(data.cube(PHAT), beam_weights(adc.recording(PHAT).config, "grid63"))
    out = {k: np.concatenate([z[k], new[k]]) for k in z.files}
    n = len(pd.read_csv(N.STUDY / "manifest.csv"))
    assert all(len(v) == n for v in out.values()), (n, {k: len(v) for k, v in out.items()})
    np.savez(OUT / "beam_rdm4_tmp.npz", **out)
    os.replace(OUT / "beam_rdm4_tmp.npz", path)
    return out


def beamshape() -> pd.DataFrame:
    path = OUT / "features_beamshape11.csv"
    if path.exists():
        return pd.read_csv(path)
    old = pd.read_csv(PREV / "features_beamshape10.csv")
    chain = json.loads((E.OUT / "05_features" / "feature_dictionary.json").read_text(encoding="utf-8"))["chain"]
    c = data.cube(PHAT)
    ch = {**chain, "mf": "beamshape", "beams": beam_weights(adc.recording(PHAT).config, "grid35")}
    fs, lam, r = float(c["fs"]), float(c["lam"]), c["rBins"]
    rows = []
    for t0, x, miss in E.windows(c):
        try:
            feat, _ = F.window_features(x, r, lam, fs, miss, ch)
        except (ValueError, np.linalg.LinAlgError):
            feat = dict.fromkeys(F.NAMES, np.nan)
        rows.append({"person": "phat", "session": PHAT.name, "t0": t0, "centre_s": t0 + E.WIN_S / 2, **feat})
    D = pd.concat([old[old.session != PHAT.name], pd.DataFrame(rows)], ignore_index=True)
    D.to_csv(path.with_suffix(".tmp"), index=False)
    os.replace(path.with_suffix(".tmp"), path)
    return D


def weak_shares() -> dict:
    path = OUT / "weak_share.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    W = json.loads((PREV / "weak_share.json").read_text(encoding="utf-8"))
    W[load_session(PHAT).info.get("subject", PHAT.name)] = weak_share(PHAT)
    path.write_text(json.dumps(W, indent=2), encoding="utf-8")
    return W


N.beam_blocks, N.beamshape, N.weak_shares = beam_blocks, beamshape, weak_shares
_table, _methods = N.table, N.methods


def table():
    R, cols = _table()
    folder = {f.name: f for f in N.sessions()}
    R["hr5_bpm"] = R.session.map(lambda s: session_hr(folder[s], "SP5")["bpm"])
    return R, cols


def methods(cols, weak):
    M = _methods(cols, weak)
    med, p1g = M["dbp"]["median (subjects)"], M["dbp"]["P1[rdm4best] + quality gate"]
    h5 = hr_line("hr5_bpm")
    blend = lambda tr, te, t: 0.5 * (h5(tr, te, t) + p1g(tr, te, t))
    new = {"hr5 TS": h5, "hr5 TS + gate": gated(h5, weak, med), "blend hr5 TS + P1[rdm4best] gate": blend,
           # addendum (05/11, survey, before Phat's BP was read): the slope shrunk by half, and the population slope
           # of WHO-CARDIAC (8,541 adults: SBP 0.27, DBP 0.09 mmHg per beat/min) around the training medians
           "hr5 TS shrink 0.5": hr_line("hr5_bpm", shrink=0.5), "hr5 population slope": hr_prior("hr5_bpm")}

    def plus_pp(dbp):                          # SBP = predicted DBP + median pulse pressure of the training subjects
        def f(tr, te, t):
            S = tr.groupby("subject")[["sbp", "dbp"]].mean()
            return dbp(tr, te, "dbp") + float((S.sbp - S.dbp).median())
        return f
    sbp_pp = {"DBP[P1[rdm4best] gate] + median PP": plus_pp(p1g), "DBP[blend] + median PP": plus_pp(blend)}
    return {"sbp": M["sbp"] | new | sbp_pp, "dbp": M["dbp"] | new}


def hr_prior(col, slope={"sbp": 0.27, "dbp": 0.09}):
    def f(tr, te, t):
        S = tr.groupby("subject").agg(x=(col, "first"), y=(t, "mean"))
        return float(S.y.median()) + slope[t] * (te[col].to_numpy(float) - float(S.x.median()))
    return f


N.table, N.methods = table, methods


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    N.score() if len(sys.argv) > 1 and sys.argv[1] == "score" else N.predict()
