"""Two-element Windkessel on the radar diastolic time (written before it was scored): during diastole the aortic
pressure decays as P(t) = P_es exp(-t / tau), tau = RC, so DBP / SBP ~ exp(-Td / tau) (P_es taken as SBP). One parameter
per fold: tau = median over the training subjects of -Td / ln(DBP / SBP). Radar Td: run_cardiac_timing.py td_ms (as
run_radar_search14, reliable sessions preferred), the session-ensemble version T - LVET of run_scg_morph.py (hf), and
(added after (30)) T - LVET of the beat-aligned waveform of run_scg_wave.py --align.
Models, per test subject, r = exp(-Td / tau):
    W-dbp   SBP = median SBP of the training subjects, DBP = r x that SBP
    W-sbp   DBP = median DBP of the training subjects, SBP = that DBP / r
    W-map   MAP = median of (SBP + 2 DBP) / 3 kept, split by r: SBP = 3 MAP / (1 + 2 r), DBP = r SBP
LOSO over the 14 subjects, with and without SamChen; also Spearman of DBP / SBP with Td. -> 33_search14/windkessel.csv"""
import torch  # noqa: F401  (before numpy on this PC)
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
import run_radar_search14 as rs  # noqa: E402

SCG = Path("results/bpfeat/35_scg_morph")


def td_ensemble() -> pd.Series:
    B = pd.read_csv(rs.BODY)[["session", "subject"]]
    rows = []
    for s in B.session:
        W = pd.read_csv(SCG / "sessions" / f"{s}_windows.csv")
        S = pd.read_csv(SCG / "sessions" / f"{s}.csv")
        rows.append({"session": s, "td_ens_ms": 1e3 * W.T_s.median() - S.lvet_ms_hf.iloc[0]})
    return pd.DataFrame(rows).merge(B, on="session").groupby("subject").td_ens_ms.mean()


def td_wave() -> pd.Series:
    """T (run_scg_morph windows) - LVET of the beat-aligned 10-40 Hz waveform (run_scg_wave.py --align; added 05/11
    after (30), a measurement variant, not a new model)."""
    B = pd.read_csv(rs.BODY)[["session", "subject"]]
    S = pd.read_csv("results/bpfeat/38_scg_wave_aligned/sessions.csv").merge(B, on="session")
    S["td_wave_ms"] = [1e3 * pd.read_csv(SCG / "sessions" / f"{s}_windows.csv").T_s.median() for s in S.session] - S.lvet_ms
    return S.groupby("subject").td_wave_ms.mean()


def predict(Y: pd.DataFrame, td: pd.Series, s: str, model: str) -> tuple[float, float]:
    tr = Y.index
    tau = float(np.median(-td[tr] / np.log(Y.dbp / Y.sbp)))
    r = float(np.exp(-td[s] / tau))
    if model == "W-dbp":
        S = float(Y.sbp.median())
        return S, r * S
    if model == "W-sbp":
        D = float(Y.dbp.median())
        return D / r, D
    m = float(((Y.sbp + 2 * Y.dbp) / 3).median())
    S = 3 * m / (1 + 2 * r)
    return S, r * S


def main():
    R, X = rs.data()
    X = X.join(td_ensemble()).join(td_wave())
    subjects = sorted(R.subject.unique())
    Y = R.groupby("subject")[["sbp", "dbp"]].mean().loc[subjects]
    ratio = Y.dbp / Y.sbp
    for f in ("td_ms", "td_ens_ms", "td_wave_ms"):
        print(f, "rho(DBP/SBP, Td)", round(stats.spearmanr(X.loc[subjects, f], ratio)[0], 2),
              "| w/o SamChen", round(stats.spearmanr(X.loc[subjects, f].drop("SamChen"), ratio.drop("SamChen"))[0], 2))
    rows = []
    for f in ("td_ms", "td_ens_ms", "td_wave_ms"):
        td = X[f].fillna(X[f].median())
        for model in ("median", "W-dbp", "W-sbp", "W-map"):
            for s in subjects:
                Ytr = Y.drop(s)
                p = (float(Ytr.sbp.median()), float(Ytr.dbp.median())) if model == "median" else predict(Ytr, td, s, model)
                truth = R[R.subject == s]
                rows.append({"td": f, "model": model, "subject": s,
                             "sbp": float(np.mean(np.abs(p[0] - truth.sbp))), "dbp": float(np.mean(np.abs(p[1] - truth.dbp)))})
    D = pd.DataFrame(rows)
    D.to_csv(rs.OUT / "windkessel.csv", index=False)
    T = D.groupby(["td", "model"])[["sbp", "dbp"]].mean().join(
        D[D.subject != "SamChen"].groupby(["td", "model"])[["sbp", "dbp"]].mean(), rsuffix=" w/o SamChen")
    pd.set_option("display.width", 200)
    print(T.round(2).to_string())
    print(X.loc[subjects, ["td_ms", "td_ens_ms"]].join(Y).assign(ratio=ratio).round(2).to_string())


if __name__ == "__main__":
    main()
