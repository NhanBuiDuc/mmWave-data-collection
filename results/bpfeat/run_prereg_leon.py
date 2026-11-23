"""Evaluation of the pre-registered methods of PREREG_leon.md: fit on the 4 earlier subjects only, apply to Leon once.
Run after results/bpstudy/run_leon.sh (study_leon holds all 5 sessions) and the bpfeat features of Leon."""
import torch  # noqa: F401  (before numpy on this PC)
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from radarpipe.bpfeat import bench

STUDY = Path("results/bpstudy/loso/study_leon")
OUT = Path("results/bpfeat/09_prereg_leon")
TEST = "Leon"
FREE_FAMILY = r"^mean|^median|^nearest|^pp route|a=(100|1000)$|^forest"
CAL_FAMILY = r"^carry|^first|a=(100|1000)$"


def pick(R4, C, protocol, t, rule):
    """the candidate chosen on the 4 training subjects (leave-one-out over them), 'min' or one-SE rule."""
    score = bench._score_free if protocol == "free" else bench._score_cal
    subjects = sorted(R4.subject.unique())
    per = {n: np.array(list(score(R4, f, t, subjects).values())) for n, f in C.items()}
    best = min(per, key=lambda n: per[n].mean())
    if rule == "min":
        return best
    limit = per[best].mean() + per[best].std(ddof=1) / np.sqrt(len(subjects))
    return min((n for n in per if per[n].mean() <= limit), key=lambda n: (bench.complexity(n), per[n].mean()))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    bf = pd.read_csv("results/bpfeat/06_association/reading_features.csv")
    rows = []
    for feat, half in (("session", None), ("near45", 45.0)):
        R, cols = bench.reading_table(STUDY, bf if half else None, half)
        R4, L = R[R.subject != TEST], R[R.subject == TEST].sort_values("reading_id")
        F = {n: f for n, f in bench.free_candidates(cols).items() if re.search(FREE_FAMILY, n)}
        K = {n: f for n, f in bench.cal_candidates(cols).items() if re.search(CAL_FAMILY, n)}
        plan = {"session": [("P1", "free", "median + 1 ridge resid[rdm4] a=1000"), ("P2", "free", "pp route[rdm4] a=100 k=1"),
                            ("P3", "free", "min"), ("P4", "free", "median (subjects)"), ("P5", "free", "mean (readings)")],
                "near45": [("P6", "cal", "carry forward (no radar)"), ("P7", "cal", "first + 0.5 ridgeΔ[physmc] a=1000"),
                           ("P8", "cal", "1se")]}[feat]
        for pid, protocol, name in plan:
            C = F if protocol == "free" else K
            out = {"id": pid, "protocol": protocol, "features": feat}
            for t in ("sbp", "dbp"):
                chosen = pick(R4, C, protocol, t, name) if name in ("min", "1se") else name
                if protocol == "free":
                    p, y = C[chosen](R4, L, t), L[t].to_numpy(float)
                else:
                    p, y = C[chosen](R4, L, t), L[t].to_numpy(float)[1:]
                out[f"{t}_method"] = chosen
                out[f"{t}_pred"] = np.round(p, 1).tolist()
                out[f"{t}_true"] = y.tolist()
                out[f"{t}_mae"] = float(np.mean(np.abs(p - y)))
            rows.append(out)
    for arm in ("A_aug", "tnn_rdm4mov_sn"):
        m = [json.loads((d / "metrics.json").read_text(encoding="utf-8"))["test"]
             for d in sorted(Path("results/bpstudy/loso/runs_leon").glob(f"*_{arm}_seed*"))]
        if m:
            rows.append({"id": {"A_aug": "P9", "tnn_rdm4mov_sn": "P10"}[arm], "protocol": "free", "features": "bpstudy",
                         "sbp_method": arm, "dbp_method": arm, "seeds": len(m),
                         "sbp_mae": float(np.median([x["model"]["mae_sbp"] for x in m])),
                         "dbp_mae": float(np.median([x["model"]["mae_dbp"] for x in m])),
                         "bpstudy_train_mean": [m[0]["baseline_mean"]["mae_sbp"], m[0]["baseline_mean"]["mae_dbp"]]})
    T = pd.DataFrame(rows).sort_values("id", key=lambda s: s.str[1:].astype(int))
    T["pass"] = (T.sbp_mae <= 5) & (T.dbp_mae <= 5)
    T.to_csv(OUT / "results.csv", index=False)
    pd.set_option("display.width", 250)
    print(T[["id", "protocol", "features", "sbp_method", "dbp_method", "sbp_mae", "dbp_mae", "pass"]].round(2).to_string(index=False))
    print(T[["id", "sbp_pred", "sbp_true", "dbp_pred", "dbp_true"]].to_string(index=False))


if __name__ == "__main__":
    main()
