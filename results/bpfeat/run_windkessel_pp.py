"""SBP from the Windkessel DBP plus a pulse pressure from the radar (written before it was scored). Windkessel: PP ~
SV / C, and the stroke volume has radar proxies (survey 05/11: BCG J-K amplitude vs PP r 0.69, Kim 2018; LVET grows with
SV, Weissler). One parameter per fold, as run_windkessel.py:
    SBP = DBP_W + a z,   a = median over the training subjects of (SBP - DBP) / z,   DBP_W = W-map[td_ms] of the fold
z, listed before scoring:
    one          z = 1 (median PP; the reference)
    lvet         lvet_ms (run_cardiac_timing)
    lvet_frac    LVET / RR (systolic share of the cycle)
    amp          heart_amp_um (run_body_feats, cardiac displacement amplitude)
    amp_rel      heart_amp_um / breath_depth_mm (amplitude freed of the range / aspect of the chest)
    w50          w50_ms_hf (run_scg_morph, width of the AO complex)
LOSO over the 14 subjects, with and without SamChen; permutation p of the best z (family of the 5 non-reference z,
z shuffled between subjects, the Windkessel DBP kept). -> 33_search14/windkessel_pp.csv"""
import torch  # noqa: F401  (before numpy on this PC)
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import run_radar_search14 as rs  # noqa: E402
import run_windkessel as wk  # noqa: E402

SCG = Path("results/bpfeat/35_scg_morph/sessions.csv")
Z = ["one", "lvet", "lvet_frac", "amp", "amp_rel", "w50"]


def features(X: pd.DataFrame) -> pd.DataFrame:
    B = pd.read_csv(rs.BODY)[["session", "subject"]]
    w50 = pd.read_csv(SCG).merge(B, on="session").groupby("subject").w50_ms_hf.mean()
    F = pd.DataFrame({"one": 1.0, "lvet": X.lvet_ms, "lvet_frac": X.lvet_ms / (60000 / X.hr_bpm), "amp": X.heart_amp_um,
                      "amp_rel": X.heart_amp_um / X.breath_depth_mm}, index=X.index).join(w50.rename("w50"))
    return F.fillna(F.median())


def loso(R, Y, td, F, z) -> pd.DataFrame:
    rows = []
    for s in Y.index:
        Yt = Y.drop(s)
        _, d = wk.predict(Yt, td, s, "W-map")
        a = float(np.median((Yt.sbp - Yt.dbp) / F.loc[Yt.index, z]))
        truth = R[R.subject == s]
        rows.append({"z": z, "subject": s, "sbp": float(np.mean(np.abs(d + a * F.loc[s, z] - truth.sbp))),
                     "dbp": float(np.mean(np.abs(d - truth.dbp)))})
    return pd.DataFrame(rows)


def main():
    R, X = rs.data()
    subjects = sorted(R.subject.unique())
    Y = R.groupby("subject")[["sbp", "dbp"]].mean().loc[subjects]
    td = X.loc[subjects, "td_ms"]
    F = features(X).loc[subjects]
    D = pd.concat([loso(R, Y, td, F, z) for z in Z])
    D.to_csv(rs.OUT / "windkessel_pp.csv", index=False)
    med = np.mean([np.mean(np.abs(Y.drop(s).sbp.median() - R[R.subject == s].sbp)) for s in subjects])
    T = D.groupby("z")[["sbp"]].mean().join(D[D.subject != "SamChen"].groupby("z")[["sbp"]].mean(), rsuffix=" w/o SamChen")
    print("median SBP", round(med, 2))
    print(T.loc[Z].round(2).to_string())
    print("rho(PP, z):", {z: round(float(F[z].corr(Y.sbp - Y.dbp, method="spearman")), 2) for z in Z[1:]})
    obs = T.loc[Z[1:], "sbp"].min()
    rng = np.random.default_rng(0)
    null = []
    for _ in range(300):
        P = F.copy()
        P.loc[:, Z[1:]] = F[Z[1:]].to_numpy()[rng.permutation(len(F))]
        null.append(min(loso(R, Y, td, P, z).sbp.mean() for z in Z[1:]))
    print("best z", T.loc[Z[1:], "sbp"].idxmin(), round(obs, 2), "family p", round(float((np.array(null) <= obs).mean()), 3),
          "null median", round(float(np.median(null)), 2))


if __name__ == "__main__":
    main()
