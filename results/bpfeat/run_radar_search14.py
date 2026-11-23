"""Radar-only BP search at the subject level on all 14 labelled subjects (15 sessions; Manh's two are one subject):
labels = the Omron readings of every session; features = run_body_feats.py (body size, breathing, cardiac amplitude,
SP5 rate) + run_cardiac_timing.py (SCG-band rate hr_bpm, diastolic time td_ms, lvet_ms, lveti_ms; reliable sessions
preferred), averaged per subject. Methods: median; line[f] (Theil-Sen on one feature); ridge on all standardised
features (a = 1, 10, 100); knn3. Scored by leave one subject out and two valid / rest train (each subject's MAE over
its own readings, subjects equal); the honest number is NESTED (chosen by the training subjects' own LOSO). Also the
max-|rho| permutation scan over the features. -> results/bpfeat/33_search14/"""
import torch  # noqa: F401  (before numpy on this PC)
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
from run_round5_hr import theil_sen  # noqa: E402

from radarpipe.bpstudy.manifest import readings  # noqa: E402
from radarpipe.recorder.store import load_session  # noqa: E402

OUT = Path("results/bpfeat/33_search14")
BODY = Path("results/bpfeat/30_body/body_feats.csv")
CT = Path("results/bpfeat/25_cardiac_timing/cardiac_timing.csv")
FEATS = ["chest_range_m", "rcs_db", "range_extent_m", "beam_extent", "breath_rate", "breath_depth_mm", "breath_cv",
         "heart_amp_um", "hr_sp5", "hr_bpm", "td_ms", "lvet_ms", "lveti_ms"]


def folder(name: str) -> Path:
    from labelled import sessions
    return next(p for p in sessions() if p.name == name)


def data():
    B = pd.read_csv(BODY)
    C = pd.read_csv(CT)
    C = C[C.reliable | ~C.subject.isin(C[C.reliable].subject)]               # a subject's reliable sessions if any
    X = B.groupby("subject")[FEATS[:9]].mean().join(C.groupby("subject")[["hr_bpm", "td_ms", "lvet_ms", "lveti_ms"]].mean())
    R = pd.concat([readings(load_session(folder(s))) for s in B.session], ignore_index=True)
    R = R[R.sbp.notna()].rename(columns={"subject_id": "subject"})[["subject", "session_id", "reading_id", "sbp", "dbp"]]
    return R, X


def line(f):
    def g(Y, X, s, t):
        _, b = theil_sen(X.loc[Y.index, f].to_numpy(float), Y[t].to_numpy(float))
        return float(np.median(Y[t] - b * X.loc[Y.index, f])) + b * float(X.loc[s, f])
    return g


def ridge(a):
    def g(Y, X, s, t):
        Z = X.loc[Y.index]
        mu, sd = Z.mean(), Z.std().replace(0, 1)
        A = ((Z - mu) / sd).to_numpy(float)
        w = np.linalg.solve(A.T @ A + a * np.eye(A.shape[1]), A.T @ (Y[t].to_numpy(float) - Y[t].median()))
        return float(Y[t].median() + ((X.loc[s] - mu) / sd).to_numpy(float) @ w)
    return g


def knn(k):
    def g(Y, X, s, t):
        Z = X.loc[Y.index]
        mu, sd = Z.mean(), Z.std().replace(0, 1)
        d = ((((Z - mu) / sd) - ((X.loc[s] - mu) / sd)) ** 2).sum(1)
        return float(Y.loc[d.nsmallest(k).index, t].mean())
    return g


METHODS = {"median": lambda Y, X, s, t: float(Y[t].median())} | {f"line[{f}]": line(f) for f in FEATS} | \
          {f"ridge a={a}": ridge(a) for a in (1, 10, 100)} | {"knn3": knn(3)}


def mae(R, Y, X, out, m, t):
    return {s: float(np.mean(np.abs(METHODS[m](Y.drop(list(out)), X, s, t) - R[R.subject == s][t]))) for s in out}


def evaluate(R, X, outs, methods):
    Y = R.groupby("subject")[["sbp", "dbp"]].mean()
    rows = []
    for out in outs:
        for m in methods:
            for t in ("sbp", "dbp"):
                e = mae(R, Y, X, out, m, t)
                rows.append({"valid": "+".join(out), "method": m, "target": t, "mae": float(np.mean(list(e.values())))})
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    R, X = data()
    subjects = sorted(R.subject.unique())
    X = X.loc[subjects]
    print(len(subjects), "subjects:", subjects)
    S = {}
    for name, outs in (("LOSO", [(s,) for s in subjects]), ("2-valid", list(itertools.combinations(subjects, 2)))):
        S[name] = evaluate(R, X, outs, METHODS).assign(scheme=name)
    T = pd.concat(S.values())
    T.to_csv(OUT / "search.csv", index=False)
    no_sam = T[~T.valid.str.contains("SamChen")]
    summ = T.groupby(["scheme", "target", "method"]).mae.mean().unstack(["scheme", "target"])
    summ = summ.join(no_sam.groupby(["scheme", "target", "method"]).mae.mean().unstack(["scheme", "target"]), rsuffix=" w/o SamChen")
    summ.round(2).to_csv(OUT / "summary.csv")
    pd.set_option("display.width", 250)
    print(summ.round(2).sort_values(("LOSO", "dbp")).to_string())
    nested = []
    for s in subjects:
        rest = R[R.subject != s]
        inner = evaluate(rest, X, [(q,) for q in subjects if q != s], METHODS)
        for t in ("sbp", "dbp"):
            best = inner[inner.target == t].groupby("method").mae.mean().idxmin()
            Y = rest.groupby("subject")[["sbp", "dbp"]].mean()
            nested.append({"subject": s, "target": t, "chosen": best,
                           "mae": float(np.mean(np.abs(METHODS[best](Y, X, s, t) - R[R.subject == s][t])))})
    N = pd.DataFrame(nested)
    N.to_csv(OUT / "nested.csv", index=False)
    print("nested:", N.groupby("target").mae.mean().round(2).to_dict(), "w/o SamChen:",
          N[N.subject != "SamChen"].groupby("target").mae.mean().round(2).to_dict())
    print(N.groupby("target").chosen.agg(lambda v: v.value_counts().to_dict()).to_string())
    Y = R.groupby("subject")[["sbp", "dbp"]].mean().loc[subjects]
    rng = np.random.default_rng(0)
    Xr = X.rank().to_numpy(float)
    Xc = (Xr - Xr.mean(0)) / Xr.std(0)
    for t in ("sbp", "dbp"):
        y = Y[t].rank().to_numpy(float)
        z = lambda v: (v - v.mean()) / v.std()
        rho = Xc.T @ z(y) / len(y)
        null = np.array([np.abs(Xc.T @ z(rng.permutation(y)) / len(y)).max() for _ in range(5000)])
        top = np.argsort(-np.abs(rho))[:4]
        print(t, "scan: max |rho|", round(float(np.abs(rho).max()), 2), "null 95%", round(float(np.quantile(null, .95)), 2),
              {X.columns[i]: (round(float(rho[i]), 2), round(float((null >= abs(rho[i])).mean()), 3)) for i in top})


if __name__ == "__main__":
    main()
