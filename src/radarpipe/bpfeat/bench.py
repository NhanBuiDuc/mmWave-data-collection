"""Leave-one-subject-out bench at the level of the Omron readings (the unit the labels exist for), every subject with
real Omron readings, two protocols:

    free  calibration-free: the held-out subject's BP from radar only (and the training subjects' labels)
    cal   one-point calibration: the held-out subject's FIRST reading is given; every later reading is predicted as
          that reading + a change predicted from the radar change since it (the usual cuff-calibrated protocol)

Score of a candidate = mean over the held-out subjects of the subject's MAE (subjects weighted equally; free: all its
readings, cal: its readings after the first). Two numbers per candidate:
    valid   the score itself (choosing the best candidate by it is optimistic: chosen on the same subjects)
    nested  for each held-out subject the candidate is chosen by the same score over the OTHER subjects only (inner
            leave-one-out), then applied to the held-out one: the honest estimate of "pick the best, then deploy"

Reading features = mean over the clean windows (no cuff / exercise / loss flag) whose centre lies within HALF_S of
the reading's anchor window (bpstudy manifest), anchor included; blocks phys, physmc, rdm4, rdm4mov, circ, ampm of
the bpstudy study folder, bf = the 35 bpfeat features of the reading (bpfeat experiments.reading_features).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from radarpipe.bpfeat import ml

HALF_S = 45.0
BLOCKS = ("phys", "physmc", "rdm4", "rdm4mov", "circ", "ampm")
ALPHAS = (1.0, 10.0, 100.0, 1000.0)


def reading_table(study: Path, bf: pd.DataFrame | None = None, half_s: float | None = HALF_S,  # quality-ok: called from results/bpfeat/run_round*.py
                  extra: dict[str, np.ndarray] | None = None) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """`half_s` None: every clean window of the session (a subject-level radar description, the same for each of its
    readings) instead of the windows near the reading. `extra`: more window blocks [rows of the manifest, ...]."""
    M = pd.read_csv(study / "manifest.csv")
    w, v = np.load(study / "windows.npz"), np.load(study / "variants.npz")
    blocks = {"phys": w["phys"]} | {k: v[k] for k in BLOCKS if k in v.files} | (extra or {})
    cols, X = {}, []
    for k, a in blocks.items():
        a = a.reshape(len(a), -1).astype(float)
        cols[k] = [f"{k}_{i}" for i in range(a.shape[1])]
        X.append(a)
    X = np.concatenate(X, 1)
    X[~np.isfinite(X) | (np.abs(X) > 1e12)] = np.nan          # ampm of variants.npz built before its zero-phase fix
    clean = M.quality_flags.isna().to_numpy()
    rows = []
    for i in np.flatnonzero(M.label_type.str.startswith("measured").to_numpy()):
        a = M.iloc[i]
        close = np.ones(len(M), bool) if half_s is None else (np.abs(M.radar_center - a.radar_center) <= half_s).to_numpy()
        near = (M.session_id == a.session_id).to_numpy() & close & clean
        near[i] = True
        rows.append({"subject": a.subject_id, "session": a.session_id, "reading_id": int(a.reading_id), "t": a.radar_center,
                     "sbp": a.sbp, "dbp": a.dbp, "windows": int(near.sum()),
                     **dict(zip(sum(cols.values(), []), np.nanmean(X[near], 0)))})
    R = pd.DataFrame(rows).sort_values(["subject", "reading_id"]).reset_index(drop=True)
    if bf is not None:                                                     # bpfeat reading features, same readings
        names = [c for c in bf.columns if c not in ("person", "session", "reading", "t_rep", "sbp", "dbp", "pp", "windows")]
        B = bf.assign(reading_id=bf.groupby("session").t_rep.rank().astype(int))[["session", "reading_id"] + names]
        R = R.merge(B.rename(columns={n: f"bf_{n}" for n in names}), on=["session", "reading_id"], how="left")
        cols["bf"] = [f"bf_{n}" for n in names]
    return R, cols


# ---------------------------------------------------------------------- candidates
def _subject_mean(R: pd.DataFrame, t: str) -> float:
    return float(R.groupby("subject")[t].mean().mean())


def free_candidates(cols: dict) -> dict:
    """name -> f(train rows, test rows, target) -> predictions (calibration-free)."""
    C = {"mean (readings)": lambda tr, te, t: np.full(len(te), tr[t].mean()),
         "mean (subjects)": lambda tr, te, t: np.full(len(te), _subject_mean(tr, t))}
    sets = {**{k: v for k, v in cols.items()}, "hr": ["phys_0"], "hr_mc": ["physmc_0"], "phys+mc": cols["phys"] + cols["physmc"],
            "all": sum(cols.values(), [])}
    for s, c in sets.items():
        for a in ALPHAS:
            C[f"ridge[{s}] a={a:g}"] = (lambda c, a: lambda tr, te, t: ml.ridge(tr[c].to_numpy(float), tr[t].to_numpy(float),
                                                                                    te[c].to_numpy(float), a))(c, a)
    for s in ("phys+mc", "bf", "rdm4mov"):
        if s in sets:
            c = sets[s]
            C[f"forest[{s}]"] = (lambda c: lambda tr, te, t: ml.forest(tr[c].to_numpy(float), tr[t].to_numpy(float),
                                                                        te[c].to_numpy(float), trees=100))(c)
    # robust family (round 2): one subject with an extreme level must not pull the prediction of the others
    C["median (subjects)"] = lambda tr, te, t: np.full(len(te), _subject_median(tr, t))
    for s, c in sets.items():
        for a in (100.0, 1000.0):
            for k in (1.0, 0.5):
                C[f"median + {k:g} ridge resid[{s}] a={a:g}"] = _resid_ridge(c, a, k)
                # pulse-pressure route (round 3): DBP = SBP (median of the subjects) - PP from the radar
                C[f"pp route[{s}] a={a:g} k={k:g}"] = _pp_route(c, a, k)
        for k in (1, 2):
            C[f"nearest subject[{s}] k={k}"] = _nearest_subject(c, k)
    # round 4: fewer dimensions than subjects (PCA fit on the training subjects), the P1 / P2 average
    for s in ("rdm4", "rdm4mov", "all"):
        if s in sets:
            for nc in (1, 2, 3):
                for a in (1.0, 10.0):
                    C[f"pp route pca{nc}[{s}] a={a:g}"] = _pp_route(sets[s], a, 1.0, pca=nc)
    if "rdm4" in sets:
        p1, p2 = _resid_ridge(sets["rdm4"], 1000.0, 1.0), _pp_route(sets["rdm4"], 100.0, 1.0)
        C["avg(P1, P2)[rdm4]"] = lambda tr, te, t: 0.5 * (p1(tr, te, t) + p2(tr, te, t))
    return C


def _pca(tr_X: np.ndarray, te_X: np.ndarray, nc: int, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """scores on the first nc principal axes of the training SUBJECTS' mean rows (standardised, NaN = median)."""
    med = np.nanmedian(tr_X, 0)
    med = np.where(np.isfinite(med), med, 0.0)
    A, B = np.where(np.isfinite(tr_X), tr_X, med), np.where(np.isfinite(te_X), te_X, med)
    S = np.array([A[groups == g].mean(0) for g in np.unique(groups)])
    mu, sd = S.mean(0), S.std(0) + 1e-9
    V = np.linalg.svd((S - mu) / sd, full_matrices=False)[2][:nc]
    return ((A - mu) / sd) @ V.T, ((B - mu) / sd) @ V.T


def _pp_route(c, a, k, pca: int | None = None):
    """SBP = median of the training subjects; DBP = that SBP - (median PP of the subjects + k x a ridge of the PP
    residuals on the radar features, robust intercept). `pca`: the ridge sees only that many principal scores."""
    def f(tr, te, t):
        sbp = _subject_median(tr, "sbp")
        if t == "sbp":
            return np.full(len(te), sbp)
        tr = tr.assign(pp=tr.sbp - tr.dbp)
        m = _subject_median(tr, "pp")
        r = tr.pp.to_numpy(float) - m
        Xtr, Xte = tr[c].to_numpy(float), te[c].to_numpy(float)
        if pca:
            Xtr, Xte = _pca(Xtr, Xte, pca, tr.subject.to_numpy())
        p = ml.ridge(Xtr, r, Xte, a) - r.mean()
        return sbp - (m + np.median(r) + k * p)
    return f


def _subject_median(R: pd.DataFrame, t: str) -> float:
    return float(R.groupby("subject")[t].mean().median())


def _resid_ridge(c, a, k):
    """median of the training subjects + k x a ridge on the residuals around it, whose intercept is the residuals'
    median (not mean)."""
    def f(tr, te, t):
        m = _subject_median(tr, t)
        r = tr[t].to_numpy(float) - m
        p = ml.ridge(tr[c].to_numpy(float), r, te[c].to_numpy(float), a) - r.mean()
        return m + np.median(r) + k * p
    return f


def _nearest_subject(c, k):
    """mean BP of the k training subjects (median of them for k = 2) closest to the test reading in the radar features,
    standardised by the spread of the training subjects' means."""
    def f(tr, te, t):
        S = tr.groupby("subject")[c].mean()
        y = tr.groupby("subject")[t].mean().to_numpy(float)
        mu, sd = S.mean().to_numpy(float), S.std().to_numpy(float) + 1e-9
        Z = np.nan_to_num((S.to_numpy(float) - mu) / sd)
        Q = np.nan_to_num((te[c].to_numpy(float) - mu) / sd)
        d = ((Q[:, None, :] - Z[None]) ** 2).mean(2)
        return np.array([np.median(y[np.argsort(row)[:k]]) for row in d])
    return f


def _pairs(R: pd.DataFrame, c: list[str], t: str):
    """(feature change, BP change) of every later reading against the subject's first reading."""
    dX, dy = [], []
    for _, g in R.groupby("subject"):
        g = g.sort_values("reading_id")
        dX.append(g[c].to_numpy(float)[1:] - g[c].to_numpy(float)[:1])
        dy.append(g[t].to_numpy(float)[1:] - g[t].to_numpy(float)[0])
    return np.concatenate(dX), np.concatenate(dy)


def cal_candidates(cols: dict) -> dict:
    """name -> f(train rows, test rows of one subject sorted, target) -> predictions of test rows[1:]."""
    C = {"carry forward (no radar)": lambda tr, te, t: np.full(len(te) - 1, te[t].iloc[0]),
         "first + mean training change": lambda tr, te, t: te[t].iloc[0] + np.full(len(te) - 1, _pairs(tr, ["phys_0"], t)[1].mean())}
    sets = {**{k: v for k, v in cols.items()}, "hr": ["phys_0"], "hr_mc": ["physmc_0"], "phys+mc": cols["phys"] + cols["physmc"],
            "all": sum(cols.values(), [])}

    def ridge_delta(c, a, shrink):
        def f(tr, te, t):
            dX, dy = _pairs(tr, c, t)
            q = te[c].to_numpy(float)
            # no intercept: no radar change -> no BP change. Scale = within-subject SD of the training readings (more
            # rows than the pairs); the predicted change is kept inside the range of the training changes.
            Z = np.where(np.isfinite(dX), dX, 0.0)
            within = tr[c] - tr.groupby("subject")[c].transform("mean")
            sd = np.nan_to_num(within.std().to_numpy(float), nan=1.0) + 1e-9
            w = np.linalg.solve((Z / sd).T @ (Z / sd) + a * np.eye(Z.shape[1]), (Z / sd).T @ dy)
            dq = np.where(np.isfinite(q[1:] - q[:1]), q[1:] - q[:1], 0.0)
            return te[t].iloc[0] + np.clip(shrink * (dq / sd) @ w, min(dy.min(), 0), max(dy.max(), 0))
        return f
    for s, c in sets.items():
        for a in ALPHAS:
            for k in (1.0, 0.5):
                C[f"first + {k:g} ridgeΔ[{s}] a={a:g}"] = ridge_delta(c, a, k)
    # added after the first bench run (so not blind): no selection, the median change of every stable member
    stable = [ridge_delta(c, a, k) for c in sets.values() for a in (100.0, 1000.0) for k in (1.0, 0.5)]
    C["first + median of stable ridgeΔ"] = lambda tr, te, t: np.median([f(tr, te, t) for f in stable], 0)
    return C


# ---------------------------------------------------------------------- evaluation
def _score_free(R, f, t, subjects) -> dict:
    out = {}
    for s in subjects:
        tr, te = R[R.subject != s], R[R.subject == s]
        out[s] = float(np.mean(np.abs(f(tr, te, t) - te[t].to_numpy(float))))
    return out


def _score_cal(R, f, t, subjects) -> dict:
    out = {}
    for s in subjects:
        tr, te = R[R.subject != s], R[R.subject == s].sort_values("reading_id")
        out[s] = float(np.mean(np.abs(f(tr, te, t) - te[t].to_numpy(float)[1:])))
    return out


def run(R: pd.DataFrame, cols: dict, protocol: str, keep: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(per-candidate valid scores, nested selection per held-out subject). `keep`: regular expression, the candidate
    family (fixed before scoring) the nested selection chooses from."""
    import re
    C = free_candidates(cols) if protocol == "free" else cal_candidates(cols)
    if keep:
        C = {n: f for n, f in C.items() if re.search(keep, n)}
    score = _score_free if protocol == "free" else _score_cal
    subjects = sorted(R.subject.unique())
    rows = []
    for name, f in C.items():
        for t in ("sbp", "dbp"):
            per = score(R, f, t, subjects)
            rows.append({"candidate": name, "target": t, "valid": np.mean(list(per.values())), **per})
    V = pd.DataFrame(rows)
    nested = []
    for s in subjects:
        inner = [u for u in subjects if u != s]
        Rin = R[R.subject != s]
        for t in ("sbp", "dbp"):
            per = {n: np.array(list(score(Rin, C[n], t, inner).values())) for n in C}
            best = min(per, key=lambda n: per[n].mean())
            # one-standard-error rule: the simplest candidate within one SE (over the inner subjects) of the best
            limit = per[best].mean() + per[best].std(ddof=1) / np.sqrt(len(inner))
            simple = min((n for n in per if per[n].mean() <= limit), key=lambda n: (complexity(n), per[n].mean()))
            for rule, n in (("min", best), ("1se", simple)):
                nested.append({"held_out": s, "target": t, "rule": rule, "chosen": n,
                               "mae": V[(V.candidate == n) & (V.target == t)][s].iloc[0]})
    return V, pd.DataFrame(nested)


def complexity(name: str) -> int:
    """Order of simplicity for the one-SE rule: no radar < heavily shrunk radar < lightly shrunk < flexible."""
    if "[" not in name and "median of stable" not in name:              # every radar candidate names its feature set
        return 0
    if "median of stable" in name:
        return 1
    if "a=1000" in name:
        return 2 if ("0.5" in name or "Δ" not in name and "resid" not in name) else 3
    if "a=100" in name:
        return 4
    return 5
