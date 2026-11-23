"""Tables over all runs of a folder (no arm is picked by its test result; the declared primary arm is A):

    per arm       mean / SD over seeds of the test metrics, and the metrics of the seed ensemble (mean prediction
                  over the seeds; best40 found 10 seeds better than 1 at 10 Hz)
    E41           the best41 formula with the members that exist here (seed-averaged predictions; ybar = the
                  subject-balanced mean of the measured training labels):
                    SBP = ybar_s + 1.25 (0.40 (0.5 ridge_sbpset + 0.5 tnn_sbpset) + 0.40 CNN3 + 0.20 D_sbp - ybar_s
                                         + 0.3 (D_dbp - ybar_d))          [0.4 CNN-residual: no member, left out]
                    DBP = ybar_d + 1.20 (0.60 (ridge_dbpset_qn - ybar_d) + 0.20 (D_dbp - ybar_d) + 0.15 (CNN2 - ybar_s)
                                         + 0.10 (D_sbp - ybar_s))
                  CNN3 = mean of A_sbp, A_sbp_hrn, A_sbp_logf; CNN2 = mean of A_sbp, A_sbp_hrn; D = dbranch
    calibrated    NOT radar-only (a separate calibration task, protocol section 1): the first measured reading of
                  the test session fixes the offset, end = p_end + (y_start - p_start); scored on the end reading
                  only, next to the trivial calibration 'end = start reading' (no radar at all)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

KEYS = ["subject_id", "session_id", "row", "label_type", "radar_center", "split", "y_sbp", "y_dbp"]


def load(runs: Path) -> pd.DataFrame:
    rows = []
    for r in sorted(p for p in runs.iterdir() if (p / "metrics.json").exists()):
        cfg = json.loads((r / "config.json").read_text(encoding="utf-8"))
        P = pd.read_csv(r / "predictions.csv", usecols=KEYS + ["p_sbp", "p_dbp"])
        P["arm"], P["seed"], P["run_id"] = cfg["arm"], cfg["seed"], cfg["run_id"]
        rows.append(P)
    return pd.concat(rows, ignore_index=True)


def score(P: pd.DataFrame) -> dict:
    """MAE on the measured test anchors (per subject: mean over sessions of the mean over anchors), start / end,
    error of the change between the first and the last anchor."""
    T = P[(P.split == "test") & P.label_type.str.startswith("measured")]
    subj, start, end, change = {}, [], [], []
    for (s, ses), g in T.groupby(["subject_id", "session_id"]):
        g = g.sort_values("radar_center")
        e = np.abs(g[["p_sbp", "p_dbp"]].to_numpy() - g[["y_sbp", "y_dbp"]].to_numpy())
        subj.setdefault(s, []).append(e.mean(0))
        start.append(e[0])
        end.append(e[-1])
        if len(g) > 1:
            change.append(np.abs((g[["p_sbp", "p_dbp"]].to_numpy()[-1] - g[["p_sbp", "p_dbp"]].to_numpy()[0])
                                 - (g[["y_sbp", "y_dbp"]].to_numpy()[-1] - g[["y_sbp", "y_dbp"]].to_numpy()[0])))
    mae = np.mean([np.mean(v, 0) for v in subj.values()], 0)
    return {"mae_sbp": mae[0], "mae_dbp": mae[1], "start_sbp": np.mean(start, 0)[0], "start_dbp": np.mean(start, 0)[1],
            "end_sbp": np.mean(end, 0)[0], "end_dbp": np.mean(end, 0)[1],
            "change_sbp": np.mean(change, 0)[0] if change else np.nan, "change_dbp": np.mean(change, 0)[1] if change else np.nan}


def calibrated(P: pd.DataFrame) -> dict:
    T = P[(P.split == "test") & P.label_type.str.startswith("measured")]
    out = []
    for _, g in T.groupby("session_id"):
        g = g.sort_values("radar_center")
        p, y = g[["p_sbp", "p_dbp"]].to_numpy(), g[["y_sbp", "y_dbp"]].to_numpy()
        out.append(np.abs(p[-1] + (y[0] - p[0]) - y[-1]))
    e = np.mean(out, 0)
    return {"cal_end_sbp": e[0], "cal_end_dbp": e[1]}


def seed_mean(D: pd.DataFrame, arm: str) -> pd.DataFrame:
    g = D[D.arm == arm]
    return g.groupby("row", as_index=False).agg({**{k: "first" for k in KEYS if k != "row"}, "p_sbp": "mean", "p_dbp": "mean"})


def tables(runs: Path, ybar: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    D = load(runs)
    per_seed = pd.DataFrame([{"arm": a, "seed": s, **score(g), **calibrated(g)} for (a, s), g in D.groupby(["arm", "seed"])])
    agg = per_seed.groupby("arm").agg(["mean", "std"])
    ens = {a: seed_mean(D, a) for a in D.arm.unique()}
    rows = [{"arm": a, "seeds": int(D[D.arm == a].seed.nunique()), **score(e), **calibrated(e)} for a, e in ens.items()]
    need = ["ridge_sbpset", "tnn_sbpset", "A_sbp", "A_sbp_hrn", "A_sbp_logf", "dbranch", "ridge_dbpset_qn"]
    if all(n in ens for n in need):
        base = ens["ridge_sbpset"].copy()
        m = {n: ens[n].set_index("row").loc[base.row] for n in need}
        ys, yd = ybar
        cnn3 = (m["A_sbp"].p_sbp + m["A_sbp_hrn"].p_sbp + m["A_sbp_logf"].p_sbp).to_numpy() / 3
        cnn2 = (m["A_sbp"].p_sbp + m["A_sbp_hrn"].p_sbp).to_numpy() / 2
        rs = 0.5 * m["ridge_sbpset"].p_sbp.to_numpy() + 0.5 * m["tnn_sbpset"].p_sbp.to_numpy()
        ds, dd = m["dbranch"].p_sbp.to_numpy(), m["dbranch"].p_dbp.to_numpy()
        base["p_sbp"] = ys + 1.25 * (0.40 * rs + 0.40 * cnn3 + 0.20 * ds - ys + 0.3 * (dd - yd))
        base["p_dbp"] = yd + 1.20 * (0.60 * (m["ridge_dbpset_qn"].p_dbp.to_numpy() - yd) + 0.20 * (dd - yd)
                                     + 0.15 * (cnn2 - ys) + 0.10 * (ds - ys))
        rows.append({"arm": "E41 (best41 formula)", "seeds": 3, **score(base), **calibrated(base)})
    T = D[(D.split == "test") & D.label_type.str.startswith("measured")].drop_duplicates("row").sort_values("radar_center")
    y = T[["y_sbp", "y_dbp"]].to_numpy()
    const = pd.DataFrame({"row": T.row, "p_sbp": ybar[0], "p_dbp": ybar[1]})
    rows.append({"arm": "baseline: training mean", "seeds": 0, **score(T.drop(columns=["p_sbp", "p_dbp"]).merge(const, on="row"))})
    rows.append({"arm": "calibration baseline: end = start reading (no radar)", "seeds": 0,
                 "cal_end_sbp": float(abs(y[-1, 0] - y[0, 0])), "cal_end_dbp": float(abs(y[-1, 1] - y[0, 1]))})
    return pd.DataFrame(rows), agg
