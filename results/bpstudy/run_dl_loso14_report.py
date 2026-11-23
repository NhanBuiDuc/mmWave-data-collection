"""Report on the CNN leave-one-subject-out (loso14/, written by run_dl_loso14.py, which stays as frozen): per-subject
predictions next to the truth, MAE with and without SamChen, whether the CNN ranks subjects (Spearman of the
per-subject prediction with the truth), and Bao's blind score (median over the 13 fold models, frozen in
bao_fold_predictions.csv before Bao's BP was read). -> loso14/report_*.csv"""
import torch  # noqa: F401  (before numpy on this PC)
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).parent))
from run_dl_loso14 import ARMS, BLIND, OUT, S14, anchors, subjects  # noqa: E402

BAO_TRUE = {"sbp": 108.0, "dbp": 73.0}  # both readings 108/73


def per_subject() -> pd.DataFrame:
    rows = []
    for mode in ("plain", "gate"):
        for s in subjects():
            R = OUT / f"runs_{mode}_{s}"
            M = pd.read_csv(OUT / f"study_{mode}_{s}" / "manifest.csv")
            tr = M[(M.split == "train") & M.label_type.str.startswith("measured")]
            med = tr.groupby("subject_id")[["sbp", "dbp"]].mean().median()
            for arm in ARMS.split(","):
                runs = [r for r in sorted(R.glob(f"*_{arm}_seed*")) if r.name.split("_seed")[0].endswith("_" + arm)]
                A = pd.concat([anchors(pd.read_csv(r / "predictions.csv"), s) for r in runs])
                A = A.groupby(["session_id", "reading_id"]).median().reset_index()
                for t in ("sbp", "dbp"):
                    rows.append({"mode": mode, "arm": arm, "test": s, "target": t, "pred": A[f"p_{t}"].mean(),
                                 "true": A[f"y_{t}"].mean(), "mae": np.mean(np.abs(A[f"p_{t}"] - A[f"y_{t}"])),
                                 "median_mae": np.mean(np.abs(med[t] - A[f"y_{t}"]))})
    return pd.DataFrame(rows)


def main():
    P = per_subject()
    P.to_csv(OUT / "report_subjects.csv", index=False)
    out = []
    for (mode, arm, t), g in P.groupby(["mode", "arm", "target"]):
        w = g[g.test != "SamChen"]
        out.append({"mode": mode, "arm": arm, "target": t, "mae": g.mae.mean(), "mae_noSam": w.mae.mean(),
                    "median_mae": g.median_mae.mean(), "median_mae_noSam": w.median_mae.mean(),
                    "rho": spearmanr(g.pred, g.true)[0], "rho_noSam": spearmanr(w.pred, w.true)[0],
                    "pred_sd": g.pred.std(), "true_sd": g.true.std()})
    S = pd.DataFrame(out)
    B = pd.read_csv(OUT / "bao_fold_predictions.csv")
    bao = B.groupby(["mode", "arm"])[["p_sbp", "p_dbp"]].median().reset_index()
    for t in ("sbp", "dbp"):
        bao[f"err_{t}"] = (bao[f"p_{t}"] - BAO_TRUE[t]).abs()
    S = S.merge(bao.melt(id_vars=["mode", "arm"], value_vars=["err_sbp", "err_dbp"], var_name="target",
                         value_name="bao_err").assign(target=lambda d: d.target.str[4:]), on=["mode", "arm", "target"])
    S.to_csv(OUT / "report_summary.csv", index=False)
    bao.to_csv(OUT / "report_bao.csv", index=False)
    pd.set_option("display.width", 220)
    print(S.round(2).to_string(index=False))
    print(bao.round(1).to_string(index=False))
    print(P[(P["mode"] == "plain") & (P.arm == "A_logf")].pivot_table(index="test", columns="target",
                                                                       values=["pred", "true"]).round(1).to_string())


if __name__ == "__main__":
    main()
