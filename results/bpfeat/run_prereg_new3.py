"""Blind test of PREREG_next.md on the 8th-10th labelled subjects (Ha, Phuc, Minh, recordings/5min/20261104_*).
Fit on the 7 earlier subjects only (results/bpstudy/study10: train 7, test 3), apply once:
    SBP  hr TS gated (run_round5_hr.hr_ts(gated=True), session radar heart rate bpfeat.session_hr)
    DBP  P1 = median + 1 ridge resid[rdm4] a=1000 (whole-session features)
         addendum 1: nearest subject[bf beamshape] k=1 (bf near each reading, run_round10_val.table)
         addendum 2: P1[rdm4best] + quality gate (run_round14_gate: weak share > WEAK_SHARE)
    both against the median of the training subjects.
Step 'predict' (default) writes the predictions WITHOUT reading the new subjects' BP; step 'score' compares them with
the Omron readings, then leave one subject out over all 10 for the same fixed methods.
-> results/bpfeat/21_prereg_new3/"""
import torch  # noqa: F401  (before numpy on this PC)
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from run_round5_hr import hr_ts  # noqa: E402
from run_round14_gate import gated, weak_share  # noqa: E402

from radarpipe.bpfeat import bench, experiments as E, features as F  # noqa: E402
from radarpipe.bpfeat.session_hr import session_hr  # noqa: E402
from radarpipe.bpstudy import data, variants  # noqa: E402
from radarpipe.bpstudy.manifest import readings  # noqa: E402
from radarpipe.recorder import process as P  # noqa: E402
from radarpipe.recorder.store import load_session  # noqa: E402
from radarpipe.spbench import adc  # noqa: E402
from radarpipe.spbench.bench2 import beam_weights  # noqa: E402

STUDY = Path("results/bpstudy/study10")
OUT = Path("results/bpfeat/21_prereg_new3")
NEW = ((Path("recordings/5min/20261104_Ha_lan1"), "ha"), (Path("recordings/5min/20261104_Phuc_lan1"), "phuc"),
       (Path("recordings/5min/20261104_Minh_lan1"), "minh"))
SESSIONS = tuple(E.LABELLED) + NEW


def sessions() -> list[Path]:
    return [Path(f) for f in json.loads((STUDY / "protocol.json").read_text(encoding="utf-8"))["sessions"]]


def tests() -> list[str]:
    split = json.loads((STUDY / "protocol.json").read_text(encoding="utf-8"))["split"]
    return sorted(s for s, v in split.items() if v == "test")


def beam_blocks() -> dict:
    path = OUT / "beam_rdm4.npz"
    if path.exists():
        z = np.load(path)
        return {k: z[k] for k in z.files}
    acc: dict = {}
    for f in sessions():
        for k, a in variants.beam_rdm4(data.cube(f), beam_weights(adc.recording(f).config, "grid63")).items():
            acc.setdefault(k, []).append(a)
        print("beam rdm4", f.name, flush=True)
    out = {k: np.concatenate(v) for k, v in acc.items()}
    np.savez(OUT / "beam_rdm4_tmp.npz", **out)
    os.replace(OUT / "beam_rdm4_tmp.npz", path)
    return out


def beamshape() -> pd.DataFrame:
    """features_beamshape.csv of round 10 (the earlier sessions) + the new sessions with the same chain."""
    path = OUT / "features_beamshape10.csv"
    if path.exists():
        return pd.read_csv(path)
    old = pd.read_csv("results/bpfeat/13_round7_mf/features_beamshape.csv")
    chain = json.loads((E.OUT / "05_features" / "feature_dictionary.json").read_text(encoding="utf-8"))["chain"]
    rows = []
    for f, person in NEW:
        c = data.cube(f)
        ch = {**chain, "mf": "beamshape", "beams": beam_weights(adc.recording(f).config, "grid35")}
        fs, lam, r = float(c["fs"]), float(c["lam"]), c["rBins"]
        for t0, x, miss in E.windows(c):
            try:
                feat, _ = F.window_features(x, r, lam, fs, miss, ch)
            except (ValueError, np.linalg.LinAlgError):
                feat = dict.fromkeys(F.NAMES, np.nan)
            rows.append({"person": person, "session": f.name, "t0": t0, "centre_s": t0 + E.WIN_S / 2, **feat})
        print("beamshape", f.name, flush=True)
    D = pd.concat([old[~old.session.isin([f.name for f, _ in NEW])], pd.DataFrame(rows)], ignore_index=True)
    D.to_csv(path.with_suffix(".tmp"), index=False)
    os.replace(path.with_suffix(".tmp"), path)
    return D


def weak_shares() -> dict:
    path = OUT / "weak_share.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    W = pd.read_csv("results/bpfeat/19_quality_gate/weak_share.csv").iloc[0].to_dict()
    for f, _ in NEW:
        W[load_session(f).info.get("subject", f.name)] = weak_share(f)
    path.write_text(json.dumps(W, indent=2), encoding="utf-8")
    return W


def table():
    R, cols = bench.reading_table(STUDY, None, None, extra=beam_blocks())
    Rd = pd.concat([readings(load_session(f)).assign(person=p) for f, p in SESSIONS], ignore_index=True)
    Rd["pp"] = Rd.sbp - Rd.dbp
    RF = E.reading_features(beamshape(), Rd)
    Rn, coln = bench.reading_table(STUDY, RF, 45.0)
    R = R.merge(Rn[["session", "reading_id"] + coln["bf"]], on=["session", "reading_id"], how="left")
    cols["bf"] = coln["bf"]
    folder = {f.name: f for f in sessions()}
    H = {s: session_hr(folder[s]) for s in R.session.unique()}
    for k, src in (("hrq_bpm", "bpm"), ("hrq_conf", "confidence"), ("hrq_iqr", "bpm_iqr")):
        R[k] = R.session.map(lambda s: H[s][src])
    return R, cols


def methods(cols, weak):
    Fc = bench.free_candidates(cols)
    med = Fc["median (subjects)"]
    return {"sbp": {"median (subjects)": med, "hr TS gated": hr_ts(gated=True)},
            "dbp": {"median (subjects)": med, "P1 median + 1 ridge resid[rdm4] a=1000": Fc["median + 1 ridge resid[rdm4] a=1000"],
                    "nearest subject[bf beamshape] k=1": Fc["nearest subject[bf] k=1"],
                    "P1[rdm4best] + quality gate": gated(Fc["median + 1 ridge resid[rdm4best] a=1000"], weak, med)}}


def predict():
    OUT.mkdir(parents=True, exist_ok=True)
    R, cols = table()
    W = weak_shares()
    weak = {s for s, v in W.items() if v > P.WEAK_SHARE}
    T = tests()
    train = R[~R.subject.isin(T)]
    rows = []
    for t, C in methods(cols, weak).items():
        for n, f in C.items():
            for s in T:
                te = R[R.subject == s].sort_values("reading_id")
                for rid, p in zip(te.reading_id, f(train, te, t)):
                    rows.append({"test": s, "target": t, "method": n, "reading_id": int(rid), "pred": float(p)})
    Pd = pd.DataFrame(rows)
    Pd.to_csv(OUT / "predictions.csv", index=False)
    print("weak share:", {k: round(v, 2) for k, v in W.items()}, "-> weak:", weak)
    print("session radar HR of the tests:", R[R.subject.isin(T)].groupby("subject")[["hrq_bpm", "hrq_conf", "hrq_iqr"]].first().round(2).to_dict("index"))
    print(Pd.pivot_table(index=["target", "method"], columns=["test", "reading_id"], values="pred").round(1).to_string())


def score():
    R, cols = table()
    Pd = pd.read_csv(OUT / "predictions.csv")
    truth = R.set_index(["subject", "reading_id"])
    Pd["true"] = [truth.loc[(s, r), t] for s, r, t in zip(Pd.test, Pd.reading_id, Pd.target)]
    Pd["abs_err"] = (Pd.pred - Pd["true"]).abs()
    Pd.to_csv(OUT / "scored.csv", index=False)
    pd.set_option("display.width", 250)
    print(Pd.round(1).to_string(index=False))
    S = Pd.groupby(["target", "method", "test"]).abs_err.mean().unstack()
    S["pooled"] = S.mean(axis=1)
    print(S.round(2).to_string())
    W = weak_shares()
    weak = {s for s, v in W.items() if v > P.WEAK_SHARE}
    rows = []
    for t, C in methods(cols, weak).items():
        for n, f in C.items():
            per = {}
            for s in sorted(R.subject.unique()):
                tr, te = R[R.subject != s], R[R.subject == s]
                per[s] = float(np.mean(np.abs(f(tr, te, t) - te[t].to_numpy(float))))
            rows.append({"target": t, "method": n, "loso_mae": float(np.mean(list(per.values()))), **{f"s_{s}": v for s, v in per.items()}})
    L = pd.DataFrame(rows)
    L.to_csv(OUT / "loso10.csv", index=False)
    print("\n=== leave one subject out over 10")
    print(L.round(2).to_string(index=False))


if __name__ == "__main__":
    score() if len(sys.argv) > 1 and sys.argv[1] == "score" else predict()
