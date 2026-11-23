"""Ceiling of the heart-rate route to BP (analysis only, nothing here is a model input): across the 10 labelled
subjects, does the TRUE resting heart rate (Polar H10, mean over the radar step) predict SBP / DBP? Leave one subject
out, Theil-Sen of subject-mean BP on subject HR, against the median of the other subjects; the same with the radar's
session HR (E0 as registered, SP4 and SP5 of spbench). If the H10 line does not beat the median, a better radar HR
cannot lower the BP error either. -> results/bpfeat/23_hr_ceiling/"""
import torch  # noqa: F401  (before numpy on this PC)
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
import run_prereg_new3 as N  # noqa: E402

from radarpipe.bpstudy.sp import h10_reference  # noqa: E402

OUT = Path("results/bpfeat/23_hr_ceiling")


def subject_table() -> pd.DataFrame:
    R, _ = N.table()
    folder = {f.name: f for f in N.sessions()}
    rows = []
    for s, g in R.groupby("subject"):
        f = folder[g.session.iloc[0]]
        ref = h10_reference(f) if (f / "h10" / "hr.csv").exists() else None      # Manh (old session): no H10
        rows.append({"subject": s, "sbp": g.sbp.mean(), "dbp": g.dbp.mean(), "n": len(g),
                     "h10": 60000.0 / ref.rr_ms.mean() if ref is not None and len(ref) else np.nan,
                     "radar_e0": g.hrq_bpm.iloc[0]})
    return pd.DataFrame(rows).set_index("subject")


def loso(S: pd.DataFrame, x: str, t: str) -> tuple[float, float]:
    e_line, e_med = [], []
    for s in S.dropna(subset=[x]).index:
        tr = S.drop(s).dropna(subset=[x])
        b = stats.theilslopes(tr[t], tr[x])[0]
        a = float(np.median(tr[t] - b * tr[x]))
        e_line.append(abs(a + b * S.loc[s, x] - S.loc[s, t]))
        e_med.append(abs(tr[t].median() - S.loc[s, t]))
    return float(np.mean(e_line)), float(np.mean(e_med))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    S = subject_table()
    S.to_csv(OUT / "subjects.csv")
    pd.set_option("display.width", 200)
    print(S.round(1).to_string())
    for x in ("h10", "radar_e0"):
        for t in ("sbp", "dbp"):
            r = stats.spearmanr(S[x], S[t], nan_policy="omit")[0]
            line, med = loso(S, x, t)
            print(f"{x:9s} {t}: spearman {r:+.2f}, LOSO subject-mean MAE line {line:.2f} vs median {med:.2f}")


if __name__ == "__main__":
    main()
