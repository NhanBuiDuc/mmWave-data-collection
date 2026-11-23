"""Radar-only BP search on the pooled labelled subjects (all 14 sessions, 13 subjects; Manh's two sessions are one
subject and always held out together). Subject-level models on the radar body / physiology features
(run_body_feats.py) beside the earlier fixed methods (P1[rdm4best] + gate, hr5 TS + gate, median):
    line[f]        Theil-Sen of subject-mean BP on one feature f
    ridge[body] a  ridge on the standardised body features (subject means), a = 1, 10, 100
    knn3[body]     mean BP of the 3 nearest training subjects in the standardised body features
Scored by leave one subject out and two valid / rest train (all pairs); the best of the family is optimistic, so the
honest number is NESTED: the method is chosen by the training subjects' own leave-one-out, then applied.
-> results/bpfeat/30_body/search_*.csv"""
import torch  # noqa: F401  (before numpy on this PC)
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import run_hr5_bp as H  # noqa: E402
import run_l2o as L  # noqa: E402
import run_prereg_0511 as Q  # noqa: E402
from run_round5_hr import theil_sen  # noqa: E402

from radarpipe.recorder import process as P  # noqa: E402

OUT = Path("results/bpfeat/30_body")
BODY = ["chest_range_m", "rcs_db", "range_extent_m", "beam_extent", "breath_rate", "breath_depth_mm", "breath_cv",
        "heart_amp_um", "hr_sp5", "hr_sp5_iqr"]


def subj(tr, t, cols):
    return tr.groupby("subject").agg(**{c: (c, "mean") for c in cols}, y=(t, "mean"))


def line(f):
    def g(tr, te, t):
        S = subj(tr, t, [f])
        _, b = theil_sen(S[f].to_numpy(float), S.y.to_numpy(float))
        return float(np.median(S.y - b * S[f])) + b * te[f].to_numpy(float)
    return g


def ridge(a):
    def g(tr, te, t):
        S = subj(tr, t, BODY)
        mu, sd = S[BODY].mean(), S[BODY].std().replace(0, 1)
        X = ((S[BODY] - mu) / sd).to_numpy(float)
        y = S.y.to_numpy(float) - S.y.median()
        w = np.linalg.solve(X.T @ X + a * np.eye(X.shape[1]), X.T @ y)
        return S.y.median() + ((te[BODY] - mu) / sd).to_numpy(float) @ w
    return g


def knn(k):
    def g(tr, te, t):
        S = subj(tr, t, BODY)
        mu, sd = S[BODY].mean(), S[BODY].std().replace(0, 1)
        X, x = ((S[BODY] - mu) / sd).to_numpy(float), ((te[BODY] - mu) / sd).to_numpy(float)
        d = ((x[:, None, :] - X[None]) ** 2).sum(-1)
        return np.array([S.y.to_numpy(float)[np.argsort(r)[:k]].mean() for r in d])
    return g


def family(cols, weak):
    base = H.methods(cols, weak)
    M = {n: base[n] for n in ("median (subjects)", "P1[rdm4best] +gate", "hr5 TS +gate")}
    M |= {f"line[{f}]": line(f) for f in BODY}
    M |= {f"ridge[body] a={a}": ridge(a) for a in (1, 10, 100)} | {"knn3[body]": knn(3)}
    return M


def scores(R, M, outs):
    rows = []
    for out in outs:
        tr, va = R[~R.subject.isin(out)], R[R.subject.isin(out)]
        for n, f in M.items():
            for t in ("sbp", "dbp"):
                e = L.per_subject(f, tr, va, t)
                rows.append({"valid": "+".join(out), "method": n, "target": t, "mae": float(np.mean(list(e.values()))),
                             **{f"e_{s}": v for s, v in e.items()}})
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    R, cols = Q.table()
    B = pd.read_csv(OUT / "body_feats.csv").set_index("session")
    for c in BODY:
        R[c] = R.session.map(B[c])
    R["hr5_bpm"] = R.session.map(B.hr_sp5)
    W = Q.weak_shares()
    weak = {s for s, v in W.items() if v > P.WEAK_SHARE}
    subjects = sorted(R.subject.unique())
    M = family(cols, weak)
    out = {}
    for name, outs in (("LOSO", [(s,) for s in subjects]), ("2-valid", list(itertools.combinations(subjects, 2)))):
        T = scores(R, M, outs).assign(scheme=name)
        T.to_csv(OUT / f"search_{name}.csv", index=False)
        out[name] = T
    S = pd.concat(out.values()).groupby(["scheme", "target", "method"]).mae.mean().unstack(["scheme", "target"]).round(2)
    S.to_csv(OUT / "search_summary.csv")
    pd.set_option("display.width", 200)
    print(S.sort_values(("LOSO", "dbp")).to_string())
    rows = []                                                              # nested: choose on the training subjects' LOSO
    for s in subjects:
        tr = R[R.subject != s]
        inner = scores(tr, M, [(q,) for q in sorted(tr.subject.unique())])
        for t in ("sbp", "dbp"):
            best = inner[inner.target == t].groupby("method").mae.mean().idxmin()
            e = L.per_subject(M[best], tr, R[R.subject == s], t)
            rows.append({"subject": s, "target": t, "chosen": best, "mae": float(np.mean(list(e.values())))})
        print("nested", s, flush=True)
    N = pd.DataFrame(rows)
    N.to_csv(OUT / "search_nested.csv", index=False)
    print(N.groupby("target").mae.mean().round(2).to_string())
    print(N.groupby("target").chosen.agg(lambda v: v.value_counts().to_dict()).to_string())


if __name__ == "__main__":
    main()
