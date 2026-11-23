"""Tables of the 'Radar BP Study' dashboard, built from the result files (no new computation):
    subjects.csv   one row per labelled subject: mean SBP / DBP, readings, the radar heart rates (SCG band, SP5) and the
                   Polar H10 rate (reference only, never a model input), diastolic time, when it was tested blind
    hr_check.csv   one row per session: H10 vs radar heart rate of the SCG-band and SP5 chains
    blind.csv      one row per blind test subject x method x target: MAE of the frozen predictions
    search.csv     one row per method x target: LOSO / 2-valid MAE on the 14 subjects, with and without SamChen, + nested
                   + windkessel (run_windkessel.py: W-map[td_ms] for DBP, the median for SBP)
    calibrated.csv one row per subject x target: one-point calibration (reading 1 -> reading 2) error
    dl.csv         one row per CNN arm x mode x target: LOSO MAE over 13 (results/bpstudy/loso14), if scored
    ledger.csv     the improvement log (run_improvement_log.py): every attempt vs the baseline of its protocol
    features.csv   one row per new radar feature (pulse arrival 34_pulse_map, SCG beat shape 35_scg_morph): half-to-half
                   stability, Spearman with subject BP + family-wise p, LOSO MAE of line[feature] (stable ones only)
-> results/bpfeat/dashboard/"""
import torch  # noqa: F401  (before numpy on this PC)
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import run_radar_search14 as S  # noqa: E402

from radarpipe.bpstudy.sp import h10_reference  # noqa: E402

OUT = Path("results/bpfeat/dashboard")
TESTED = {"Leon": "03/11", "Tin": "03/11", "YingLi": "03/11", "Ha": "04/11", "Phuc": "04/11", "Minh": "04/11",
          "Phat": "05/11", "SamChen": "05/11", "ChengChun": "05/11", "Bao": "05/11"}
WK = Path("results/bpfeat/36_prereg_windkessel")    # the frozen Windkessel fit, scored on each new session from 06/11 on


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    R, X = S.data()
    B = pd.read_csv(S.BODY)
    C = pd.read_csv(S.CT)
    h10 = {}
    for name in B.session:
        f = S.folder(name)
        h10[name] = 60000.0 / h10_reference(f).rr_ms.mean() if (f / "h10" / "hr.csv").exists() else np.nan
    Y = R.groupby("subject").agg(sbp=("sbp", "mean"), dbp=("dbp", "mean"), readings=("sbp", "size"))
    H = B.assign(h10=B.session.map(h10)).groupby("subject").h10.mean()
    sub = Y.join(X[["hr_bpm", "hr_sp5", "td_ms"]]).join(H).reset_index()
    wk = {f: pd.read_csv(f) for f in sorted(WK.glob("scored_*.csv"))}      # scored_<yyyymmdd>_<subject>_lanN.csv
    tested = TESTED | {D.test.iloc[0]: f"{f.stem[13:15]}/{f.stem[11:13]}" for f, D in wk.items()}
    sub["blind_test"] = sub.subject.map(tested).fillna("development")
    sub.round(2).to_csv(OUT / "subjects.csv", index=False)
    hr = B[["session", "subject", "hr_sp5"]].merge(C[["session", "hr_bpm", "reliable"]], on="session")
    hr["h10"] = hr.session.map(h10)
    hr.round(2).to_csv(OUT / "hr_check.csv", index=False)
    parts = []
    for p, group in (("21_prereg_new3", "04/11: Ha, Phuc, Minh"), ("24_prereg_phat", "05/11: Phat"),
                     ("29_prereg_0511", "05/11: SamChen, ChengChun"), ("31_prereg_hrscg", "05/11: SamChen, ChengChun"),
                     ("32_prereg_bao", "05/11: Bao")):
        D = pd.read_csv(Path("results/bpfeat") / p / "scored.csv")
        parts.append(D.groupby(["test", "target", "method"]).abs_err.mean().reset_index().assign(group=group))
    for D in wk.values():
        name = D.test.iloc[0]
        parts.append(D.groupby(["test", "target", "method"]).abs_err.mean().reset_index().assign(group=f"{tested[name]}: {name}"))
    blind =pd.concat(parts, ignore_index=True)
    blind["method"] = blind.method.replace({"median (subjects)": "median", "P1[rdm4best] + quality gate": "P1[rdm4best] + gate"})
    blind = blind.drop_duplicates(["test", "target", "method"]).rename(columns={"test": "subject", "abs_err": "mae"})
    blind.round(2).to_csv(OUT / "blind.csv", index=False)
    T = pd.read_csv("results/bpfeat/33_search14/search.csv")
    rows = []
    for (scheme, t, m), g in T.groupby(["scheme", "target", "method"]):
        rows.append({"scheme": scheme, "target": t, "method": m, "mae": g.mae.mean(),
                     "mae_without_samchen": g[~g.valid.str.contains("SamChen")].mae.mean()})
    N = pd.read_csv("results/bpfeat/33_search14/nested.csv")
    for t, g in N.groupby("target"):
        rows.append({"scheme": "LOSO", "target": t, "method": "nested choice", "mae": g.mae.mean(),
                     "mae_without_samchen": g[g.subject != "SamChen"].mae.mean()})
    wk = Path("results/bpfeat/33_search14/windkessel.csv")
    if wk.exists():                                                        # the frozen pair: W-map DBP, median SBP
        K = pd.read_csv(wk)
        K = K[K.td == "td_ms"]
        for t, m in (("dbp", "W-map"), ("sbp", "median")):
            g = K[K.model == m]
            rows.append({"scheme": "LOSO", "target": t, "method": "windkessel", "mae": g[t].mean(),
                         "mae_without_samchen": g[g.subject != "SamChen"][t].mean()})
    pd.DataFrame(rows).round(2).to_csv(OUT / "search.csv", index=False)
    K = pd.read_csv("results/bpfeat/27_calibrated/calibrated.csv")[["subject", "target", "carry_forward", "minus_drop"]]
    K.round(2).to_csv(OUT / "calibrated.csv", index=False)
    dl = Path("results/bpstudy/loso14/report_summary.csv")
    if dl.exists():
        D = pd.read_csv(dl).rename(columns={"mae_noSam": "mae_without_samchen",
                                            "median_mae_noSam": "median_mae_without_samchen"})
        D[["mode", "arm", "target", "mae", "mae_without_samchen", "median_mae", "median_mae_without_samchen", "rho",
           "bao_err"]].round(2).to_csv(OUT / "dl.csv", index=False)
    rows = []
    for family, d in (("pulse arrival (25)", Path("results/bpfeat/34_pulse_map")),
                      ("SCG beat shape (26)", Path("results/bpfeat/35_scg_morph")),
                      ("HRV (29)", Path("results/bpfeat/37_hrv")),
                      ("SCG waveform (30)", Path("results/bpfeat/38_scg_wave_aligned")),
                      ("chest pulse shape (33)", Path("results/bpfeat/39_chest_pulse")),
                      ("beat-to-beat HRV (36)", Path("results/bpfeat/41_hrv_refined"))):
        if not (d / "bp.csv").exists():
            continue
        St, Bp = pd.read_csv(d / "stability.csv"), pd.read_csv(d / "bp.csv")
        Cr, Lo = Bp[Bp.kind == "corr"], Bp[Bp.kind == "loso"].set_index("method")
        for _, s in St.iterrows():
            name = s.feature + "_new" if (Bp.feature == s.feature + "_new").any() else s.feature   # clash rename
            r = {"family": family, "feature": s.feature, "rho_halves": s.rho_halves, "stable": bool(s.stable)}
            for t in ("sbp", "dbp"):
                c = Cr[(Cr.feature == name) & (Cr.target == t)]
                r[f"rho_{t}"] = c.rho.iloc[0] if len(c) else np.nan
                r[f"p_family_{t}"] = c.p_family.iloc[0] if len(c) else np.nan
                m = f"line[{name}]"
                r[f"loso_{t}"] = Lo.loc[m, t] if m in Lo.index else np.nan
                r[f"loso_{t}_without_samchen"] = Lo.loc[m, f"{t} w/o SamChen"] if m in Lo.index else np.nan
            rows.append(r)
    if rows:
        pd.DataFrame(rows).round(2).to_csv(OUT / "features.csv", index=False)
    log = Path("results/bpfeat/IMPROVEMENT_LOG.csv")                       # run_improvement_log.py
    if log.exists():
        pd.read_csv(log).to_csv(OUT / "ledger.csv", index=False)
    for f in sorted(OUT.glob("*.csv")):
        print(f.name, len(pd.read_csv(f)), "rows")


if __name__ == "__main__":
    main()
