"""Label noise of SamChen and rule-based label fixes, LOSO over the 14 labelled subjects (written 06/11; the label QC
rules LQC-1 of label_qc.py and the fixes below were fixed before any of them was scored).

Models (exactly those of the improvement log, recomputed here in numpy so that the training labels can change):
    median        training median SBP / DBP                                   (L01)
    W-map         DBP: Windkessel W-map on td_ms, SBP = median                (L26, run_windkessel.py)
    W-map-hr      DBP: W-map with MAP following HR (SP5) x 0.15 mmHg/bpm      (L34, run_windkessel_hr.py)
                  SBP: that DBP + the training median pulse pressure          (L37)
    hr-pop        training median + WHO slope x (HR SP5 - training median HR), SBP 0.27 / DBP 0.09   (L29 / L30)
A subject's training label is the (weighted) mean of its readings; every fitted constant (medians, tau) is a median.

1. Sensitivity to SamChen's labels (the user's idea "maybe the Omron measured wrong"): his readings 150/115 and 143/105
   replaced by both = their mean | reading 2 only | SBP and DBP - 5 | + 5. The models are retrained with the edited labels
   and scored twice: against the ORIGINAL readings (the official number) and against the edited ones. SamChen's own
   error against edited labels is circular (moving a label toward the prediction lowers it by construction); the other
   13 people show the real effect of the edit through training.
2. Rule-based fixes, applied to every subject, scored on the ORIGINAL readings only:
    qc_weighted   training labels weighted by LQC-1 (label_qc.qc_labels 'weighted')
    qc_clean      training labels from the readings without a value flag ('clean_only')
    drop_first    training labels without each session's first reading (ESH 2021 averages the last two of three)
    drop_ood      training subjects whose label is >= 140 / >= 90 (ESH grade 1+) left out of training
    huber         every fitted constant by a Huber M-estimate (k = 1.345 x 1.4826 MAD) instead of the median
   Permutation p for the radar models: (Td, HR) shuffled together between subjects, 1000 times.
3. Diagnostics (not methods): how far SamChen lies outside the training range, his radar features next to ChengChun's,
   and the HR slope a model would need to reach him (and what it does to everyone else).
-> results/bpfeat/label_noise/"""
import torch  # noqa: F401  (before numpy on this PC)
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import label_qc  # noqa: E402
import run_radar_search14 as rs  # noqa: E402

OUT = Path("results/bpfeat/label_noise")
BETA = {"sbp": 0.27, "dbp": 0.09}
BETA_MAP = (0.27 + 2 * 0.09) / 3
SAM = "SamChen"
TARGETS = [("median", "sbp"), ("median", "dbp"), ("W-map", "dbp"), ("W-map-hr", "dbp"), ("W-map-hr", "sbp"),
           ("hr-pop", "sbp"), ("hr-pop", "dbp")]
LOG_ID = {("median", "sbp"): "L01", ("median", "dbp"): "L01", ("W-map", "dbp"): "L26", ("W-map-hr", "dbp"): "L34",
          ("W-map-hr", "sbp"): "L37", ("hr-pop", "sbp"): "L29", ("hr-pop", "dbp"): "L30"}


def huber(x: np.ndarray, c: float = 1.345, it: int = 50) -> float:
    m = float(np.median(x))
    s = 1.4826 * float(np.median(np.abs(x - m)))
    if s == 0:
        return m
    for _ in range(it):
        r = (x - m) / s
        w = np.minimum(1.0, c / np.maximum(np.abs(r), 1e-12))
        m = float(np.sum(w * x) / np.sum(w))
    return m


def subject_labels(R: pd.DataFrame, subjects: list) -> np.ndarray:
    """(n, 2) weighted mean SBP / DBP of each subject's readings (column 'weight')."""
    g = R.assign(ws=R.sbp * R.weight, wd=R.dbp * R.weight).groupby("subject")[["ws", "wd", "weight"]].sum().loc[subjects]
    return np.c_[g.ws / g.weight, g.wd / g.weight]


def predict(Y: np.ndarray, tr: np.ndarray, s: int, td: np.ndarray, hr: np.ndarray, loc) -> dict:
    sb, db = Y[tr, 0], Y[tr, 1]
    tau = loc(-td[tr] / np.log(db / sb))
    r = np.exp(-td[s] / tau)
    m0 = loc((sb + 2 * db) / 3)
    S = 3 * m0 / (1 + 2 * r)
    dh = hr[s] - loc(hr[tr])
    Sh = 3 * (m0 + BETA_MAP * dh) / (1 + 2 * r)
    return {("median", "sbp"): loc(sb), ("median", "dbp"): loc(db), ("W-map", "dbp"): r * S,
            ("W-map-hr", "dbp"): r * Sh, ("W-map-hr", "sbp"): r * Sh + loc(sb - db),
            ("hr-pop", "sbp"): loc(sb) + BETA["sbp"] * dh, ("hr-pop", "dbp"): loc(db) + BETA["dbp"] * dh}


def loso(Y, train_ok, td, hr, truth, loc=np.median) -> dict:
    """{(model, target): per-subject MAE array} against truth = list of (k, 2) arrays of readings."""
    n = len(Y)
    out = {k: np.zeros(n) for k in TARGETS}
    for s in range(n):
        tr = train_ok & (np.arange(n) != s)
        p = predict(Y, tr, s, td, hr, loc)
        for (m, t), v in p.items():
            out[(m, t)][s] = np.mean(np.abs(v - truth[s][:, 0 if t == "sbp" else 1]))
    return out


def readings_by_subject(R: pd.DataFrame, subjects: list) -> list:
    return [R[R.subject == s][["sbp", "dbp"]].to_numpy(float) for s in subjects]


def perm_p(Y, train_ok, td, hr, truth, loc, observed: dict, n: int = 1000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    radar = [k for k in TARGETS if k[0] != "median"]
    cnt = {k: 0 for k in radar}
    for _ in range(n):
        k_ = rng.permutation(len(Y))
        E = loso(Y, train_ok, td[k_], hr[k_], truth, loc)
        for k in radar:
            cnt[k] += E[k].mean() <= observed[k].mean()
    return {k: cnt[k] / n for k in radar}


def edit_samchen(R: pd.DataFrame, variant: str) -> pd.DataFrame:
    R = R.copy()
    i = R.index[R.subject == SAM]
    if variant == "mean":
        R.loc[i, "sbp"], R.loc[i, "dbp"] = R.loc[i, "sbp"].mean(), R.loc[i, "dbp"].mean()
    elif variant == "reading2":
        R = R.drop(index=i[R.loc[i, "reading_id"] != R.loc[i, "reading_id"].max()])
    elif variant in ("minus5", "plus5"):
        d = -5.0 if variant == "minus5" else 5.0
        R.loc[i, "sbp"] += d
        R.loc[i, "dbp"] += d
    return R


def summarise(E: dict, subjects: list, **extra) -> list:
    k = subjects.index(SAM)
    rows = []
    for (m, t), e in E.items():
        rows.append({"model": m, "target": t, "log": LOG_ID[(m, t)], "mae14": e.mean(), "mae13": np.delete(e, k).mean(),
                     "samchen": e[k], **extra})
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    R, X = rs.data()
    subjects = sorted(R.subject.unique())
    R = R.assign(weight=1.0)
    td = X.loc[subjects, "td_ms"].fillna(X.td_ms.median()).to_numpy(float)
    hr = X.loc[subjects, "hr_sp5"].to_numpy(float)
    truth = readings_by_subject(R, subjects)                               # the ORIGINAL readings, always
    every = np.ones(len(subjects), bool)
    base = loso(subject_labels(R, subjects), every, td, hr, truth)
    print("reproduces the log:", {f"{m} {t}": round(base[(m, t)].mean(), 2) for m, t in TARGETS})

    rows = []                                                              # 1. sensitivity
    for v in ("original", "mean", "reading2", "minus5", "plus5"):
        Re = edit_samchen(R, v)
        Y = subject_labels(Re, subjects)
        E = loso(Y, every, td, hr, truth)
        Ee = loso(Y, every, td, hr, readings_by_subject(Re, subjects))
        for a, b in zip(summarise(E, subjects), summarise(Ee, subjects)):
            rows.append({"variant": v, **{k: a[k] for k in ("model", "target", "log")}, "mae14_orig": a["mae14"],
                         "mae13_orig": a["mae13"], "samchen_orig": a["samchen"], "mae14_edited": b["mae14"],
                         "samchen_edited": b["samchen"],
                         "d13_vs_original": a["mae13"] - base[(a["model"], a["target"])][
                             np.arange(len(subjects)) != subjects.index(SAM)].mean()})
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "sensitivity.csv", index=False)

    rows = []                                                              # 2. rule-based fixes (original labels)
    Q = {p: label_qc.qc_labels(R.drop(columns="weight"), p) for p in ("weighted", "clean_only")}
    first = R.groupby("session_id").reading_id.transform("min").eq(R.reading_id) & \
        R.groupby("session_id").reading_id.transform("size").ge(2)
    fixes = {"none": (R, every, np.median), "qc_weighted": (Q["weighted"], every, np.median),
             "qc_clean": (Q["clean_only"], every, np.median),
             "drop_first": (R.assign(weight=np.where(first, 0.0, 1.0)), every, np.median), "huber": (R, every, huber)}
    Y0 = subject_labels(R, subjects)
    fixes["drop_ood"] = (R, ~((Y0[:, 0] >= 140) | (Y0[:, 1] >= 90)), np.median)
    for name, (Rf, ok, loc) in fixes.items():
        Y = subject_labels(Rf, subjects)
        E = loso(Y, ok, td, hr, truth, loc)
        p = perm_p(Y, ok, td, hr, truth, loc, E)
        for r in summarise(E, subjects, fix=name):
            r["p"] = p.get((r["model"], r["target"]), np.nan)
            r["base14"] = base[("median", r["target"])].mean()
            r["base13"] = np.delete(base[("median", r["target"])], subjects.index(SAM)).mean()
            r["same_model_raw14"] = base[(r["model"], r["target"])].mean()
            rows.append(r)
        print(name, "SamChen training label", np.round(Y[subjects.index(SAM)], 1), "in training:", bool(ok[subjects.index(SAM)]))
    F = pd.DataFrame(rows)
    F.to_csv(OUT / "fixes.csv", index=False)

    k = subjects.index(SAM)                                                # 3. diagnostics
    rest = np.delete(Y0, k, 0)
    rz = lambda v, a: (v - np.median(a)) / (1.4826 * np.median(np.abs(a - np.median(a))))
    D = pd.DataFrame({"subject": subjects, "sbp": Y0[:, 0], "dbp": Y0[:, 1], "ratio": Y0[:, 1] / Y0[:, 0],
                      "pp": Y0[:, 0] - Y0[:, 1], "hr_sp5": hr, "hr_scg": X.loc[subjects, "hr_bpm"].to_numpy(float),
                      "td_ms": td, "range_extent_m": X.loc[subjects, "range_extent_m"].to_numpy(float)})
    D["robust_z_sbp"] = rz(D.sbp, rest[:, 0])
    D["robust_z_dbp"] = rz(D.dbp, rest[:, 1])
    D.to_csv(OUT / "subjects.csv", index=False)
    tr13 = np.arange(len(subjects)) != k                                   # Windkessel ratio check, tau from the other 13
    tau13 = float(np.median(-td[tr13] / np.log(Y0[tr13, 1] / Y0[tr13, 0])))
    D["ratio_windkessel_tau13"] = np.exp(-td / tau13)
    sl = []
    for src in ("hr_sp5", "hr_bpm"):                                       # the MAP-HR slope W-map-hr would need
        h = X.loc[subjects, src].to_numpy(float)
        for b in np.round(np.arange(0.0, 1.21, 0.05), 2):
            E = {}
            for s in range(len(subjects)):
                tr = np.arange(len(subjects)) != s
                sb, db = Y0[tr, 0], Y0[tr, 1]
                r = np.exp(-td[s] / np.median(-td[tr] / np.log(db / sb)))
                S_ = 3 * (np.median((sb + 2 * db) / 3) + b * (h[s] - np.median(h[tr]))) / (1 + 2 * r)
                E[subjects[s]] = (np.mean(np.abs(S_ * r + np.median(sb - db) - truth[s][:, 0])),
                                  np.mean(np.abs(S_ * r - truth[s][:, 1])), S_ * r + np.median(sb - db), S_ * r)
            e = pd.DataFrame(E, index=["sbp_err", "dbp_err", "sbp_pred", "dbp_pred"]).T
            sl.append({"hr": src, "beta_map": b, "sbp14": e.sbp_err.mean(), "dbp14": e.dbp_err.mean(),
                       "sbp13": e.sbp_err.drop(SAM).mean(), "dbp13": e.dbp_err.drop(SAM).mean(),
                       "samchen_pred": f"{e.sbp_pred[SAM]:.0f}/{e.dbp_pred[SAM]:.0f}",
                       "chengchun_pred": f"{e.sbp_pred['ChengChun']:.0f}/{e.dbp_pred['ChengChun']:.0f}",
                       "chengchun_err": f"{e.sbp_err['ChengChun']:.1f}/{e.dbp_err['ChengChun']:.1f}"})
    pd.DataFrame(sl).to_csv(OUT / "slope.csv", index=False)
    D.to_csv(OUT / "subjects.csv", index=False)
    print("tau from the 13 without SamChen:", round(tau13, 3), "s")

    pd.set_option("display.width", 250)
    print(S.round(2).to_string(index=False))
    print(F.round(3).to_string(index=False))
    print(D.round(3).to_string(index=False))
    print(pd.DataFrame(sl).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
