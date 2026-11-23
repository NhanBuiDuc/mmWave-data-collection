"""ERLANGEN_PLAN.md E0-E3 on the outputs of erlangen_beatset.py (radar_windows.csv, ref_windows.csv).
    E0  radar LVET / RR against the Task Force Monitor (ICG LVET, RRI), no blood pressure
    E1  Windkessel between people, Resting, LOSO over 30: median, W-map-hr (radar), HR only, W-map-hr (reference
        timing), W-map-hr with tau from our 15; 1000 permutations of the (Td, HR) pairs across people
    E2  within record (TiltUp, TiltDown, Valsalva): Spearman of Td against DBP / SBP
    E3  W-map-hr on our 15 (L34 features) with tau fixed from Erlangen (radar Td; ICG Td); 1000 permutations
python results/bpdl/run_erlangen.py -> results/bpdl/erlangen/e0.csv, e1.csv, e1_subjects.csv, e2.csv, e3.csv, summary.txt"""
import torch  # noqa: F401  (before numpy on this PC)
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parents[1] / "bpfeat"))
import common as C  # noqa: E402

OUT = Path("results/bpdl/erlangen")
N_PERM = 1000


def load() -> pd.DataFrame:
    W = pd.read_csv(OUT / "radar_windows.csv").merge(pd.read_csv(OUT / "ref_windows.csv"), on=["record", "t0_s"])
    W["ok"] = W.ok.astype(bool)
    W["td_ref"] = W.tfm_RRI - W.tfm_LVET
    W["bp_valid"] = W.tfm_sBP.notna() & W.tfm_dBP.notna()                 # ERLANGEN_PLAN 2b: the TFM's calibrated beat
    W["sbp"], W["dbp"] = W.tfm_sBP, W.tfm_dBP                              # values, not the uncalibrated waveform
    return W


def person_values(W: pd.DataFrame) -> pd.DataFrame:
    """per subject (Resting): radar Td (ok windows, all if none ok), radar HR; reference Td / HR (TFM)."""
    def agg(g):
        k = g[g.ok & g.td_ms.notna()] if (g.ok & g.td_ms.notna()).any() else g
        return pd.Series({"td_ms": k.td_ms.median(), "hr": 60e3 / g.rr_ms.median(), "n_ok": int(g.ok.sum()),
                          "td_ref": g.td_ref.median(), "hr_ref": 60e3 / g.tfm_RRI.median()})
    return W.groupby("subject").apply(agg)


def e0(W: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, g in (("ok windows", W[W.ok]), ("all windows", W)):
        k = g[g.lvet_ms.notna() & g.tfm_LVET.notna()]
        d = k.lvet_ms - k.tfm_LVET
        c = k.groupby("record")[["lvet_ms", "tfm_LVET"]].transform(lambda v: v - v.mean())
        ch = c[k.scenario.isin(["TiltUp", "TiltDown", "Valsalva"]).to_numpy()]
        P = k[k.scenario == "Resting"].groupby("subject")[["lvet_ms", "tfm_LVET"]].median()
        rr = g[g.rr_ms.notna() & g.tfm_RRI.notna()]
        rows.append({"set": name, "windows": len(k), "lvet_bias_ms": d.mean(), "lvet_mae_ms": d.abs().mean(),
                     "r_pooled": k.lvet_ms.corr(k.tfm_LVET), "r_between_resting": P.lvet_ms.corr(P.tfm_LVET),
                     "n_between": len(P), "r_within_tilt_valsalva": ch.lvet_ms.corr(ch.tfm_LVET),
                     "rr_mae_ms": (rr.rr_ms - rr.tfm_RRI).abs().mean(), "rr_within_20ms": ((rr.rr_ms - rr.tfm_RRI).abs() <= 20).mean()})
    D = pd.DataFrame(rows)
    D.attrs["ok_rate"] = W.groupby("scenario").ok.mean().round(3).to_dict()
    return D


def predict(arm: str, Y: pd.DataFrame, td: pd.Series, hr: pd.Series, s: str, tau_ext: float | None = None):
    tr = Y.index
    if arm == "B":
        return float(Y.sbp.median()), float(Y.dbp.median())
    m = float(((Y.sbp + 2 * Y.dbp) / 3).median()) + C.BETA_MAP * (hr[s] - float(hr[tr].median()))
    if arm == "H":
        r = float((Y.dbp / Y.sbp).median())
    else:
        tau = tau_ext if tau_ext is not None else float(np.median(-td[tr] / np.log(Y.dbp / Y.sbp)))
        r = float(np.exp(-td[s] / tau))
    S = 3 * m / (1 + 2 * r)
    return S, r * S


def loso(arm, R, td, hr, tau_ext=None) -> pd.DataFrame:
    Y = R.groupby("subject")[["sbp", "dbp"]].mean()
    P = pd.DataFrame({s: predict(arm, Y.drop(s), td, hr, s, tau_ext) for s in Y.index}, index=["sbp", "dbp"]).T
    return C.score(R, P)


def with_perm(arm, R, td, hr, tau_ext=None, seed=0) -> dict:
    E = loso(arm, R, td, hr, tau_ext)
    out = {"sbp": E.sbp.mean(), "dbp": E.dbp.mean(), "n": len(E)}
    if "SamChen" in E.index:
        out |= {"sbp_wo_samchen": E.sbp.drop("SamChen").mean(), "dbp_wo_samchen": E.dbp.drop("SamChen").mean()}
    if arm == "B":
        return out
    g = np.random.default_rng(seed)
    ps = list(td.index)
    null = []
    for _ in range(N_PERM):
        k = g.permutation(ps)
        En = loso(arm, R, pd.Series(td[k].to_numpy(), ps), pd.Series(hr[k].to_numpy(), ps), tau_ext)
        null.append((En.sbp.mean(), En.dbp.mean()))
    null = np.array(null)
    out |= {"p_sbp": (1 + (null[:, 0] <= out["sbp"]).sum()) / (1 + N_PERM),
            "p_dbp": (1 + (null[:, 1] <= out["dbp"]).sum()) / (1 + N_PERM)}
    return out


def tau_of(Q: pd.DataFrame, td: str) -> float:
    return float(np.median(-Q[td] / np.log(Q.dbp / Q.sbp)))


def main():
    W = load()
    lines = []
    D0 = e0(W)
    D0.to_csv(OUT / "e0.csv", index=False)
    lines += ["E0 radar timing vs Task Force Monitor", D0.round(3).to_string(index=False), f"ok rate {D0.attrs['ok_rate']}"]

    Rs = W[(W.scenario == "Resting") & W.bp_valid.astype(bool)]
    R = Rs[["subject", "sbp", "dbp"]].reset_index(drop=True)
    Q = person_values(W[W.scenario == "Resting"])
    Q = Q.join(R.groupby("subject")[["sbp", "dbp"]].mean(), how="inner")
    Q.to_csv(OUT / "e1_subjects.csv")
    Rq = R[R.subject.isin(Q.index)]
    Qr = Q.dropna(subset=["td_ref", "hr_ref"])
    Rr = Rq[Rq.subject.isin(Qr.index)]

    import run_radar_search14 as rs
    R14, X14 = rs.data()
    Y14 = R14.groupby("subject")[["sbp", "dbp"]].mean()
    tau_ours = float(np.median(-X14.loc[Y14.index, "td_ms"] / np.log(Y14.dbp / Y14.sbp)))
    rows = [{"arm": "E1-B median", "people": "30 radar"} | with_perm("B", Rq, Q.td_ms, Q.hr),
            {"arm": "E1-W W-map-hr radar", "people": "30 radar"} | with_perm("W", Rq, Q.td_ms, Q.hr),
            {"arm": "E1-H HR only", "people": "30 radar"} | with_perm("H", Rq, Q.td_ms, Q.hr),
            {"arm": "E1-T W-map-hr radar, tau ours", "people": "30 radar", "tau": tau_ours}
            | with_perm("W", Rq, Q.td_ms, Q.hr, tau_ours),
            {"arm": "E1-B median (reference subset)", "people": f"{len(Qr)} ref"} | with_perm("B", Rr, Qr.td_ref, Qr.hr_ref),
            {"arm": "E1-R W-map-hr reference timing", "people": f"{len(Qr)} ref"} | with_perm("W", Rr, Qr.td_ref, Qr.hr_ref)]
    E1 = pd.DataFrame(rows)
    E1.to_csv(OUT / "e1.csv", index=False)
    lines += ["", f"E1 Resting, LOSO (tau radar {tau_of(Q, 'td_ms'):.0f} ms, reference {tau_of(Qr, 'td_ref'):.0f} ms,"
              f" ours {tau_ours:.0f} ms)", E1.round(3).to_string(index=False),
              f"between people: r(radar Td, ln DBP/SBP) {Q.td_ms.corr(np.log(Q.dbp / Q.sbp)):.2f},"
              f" r(ref Td, ln DBP/SBP) {Qr.td_ref.corr(np.log(Qr.dbp / Qr.sbp)):.2f}, SBP {Q.sbp.mean():.0f} +- {Q.sbp.std():.0f},"
              f" DBP {Q.dbp.mean():.0f} +- {Q.dbp.std():.0f}"]

    rows = []
    for rec, g in W[W.scenario.isin(["TiltUp", "TiltDown", "Valsalva"]) & W.bp_valid.astype(bool)].groupby("record"):
        k = g[g.ok & g.td_ms.notna()]
        kr = g[g.td_ref.notna()]
        rows.append({"record": rec, "scenario": g.scenario.iloc[0], "n_ok": len(k), "n_ref": len(kr),
                     "rho_radar": stats.spearmanr(k.td_ms, k.dbp / k.sbp)[0] if len(k) >= 6 else np.nan,
                     "rho_ref": stats.spearmanr(kr.td_ref, kr.dbp / kr.sbp)[0] if len(kr) >= 6 else np.nan,
                     "rho_radar_all": stats.spearmanr(g.td_ms, g.dbp / g.sbp, nan_policy="omit")[0] if len(g) >= 6 else np.nan})
    E2 = pd.DataFrame(rows)
    E2.to_csv(OUT / "e2.csv", index=False)
    lines += ["", "E2 within record, Spearman Td vs DBP/SBP (Windkessel: < 0)"]
    for c in ("rho_radar", "rho_ref", "rho_radar_all"):
        v = E2[c].dropna()
        if len(v):
            lines.append(f"  {c:14s} records {len(v):3d}  median {v.median():+.2f}  negative {int((v < 0).sum())}"
                         f"  sign p {stats.binomtest(int((v < 0).sum()), len(v)).pvalue:.3g}")

    B14 = C.score(R14, C.median_baseline(R14))
    rows = [{"arm": "L34 W-map-hr (tau from our training people)", "tau": np.nan}
            | with_perm("W", R14, X14.loc[Y14.index, "td_ms"], X14.loc[Y14.index, "hr_sp5"]),
            {"arm": "E3a tau = Erlangen radar", "tau": tau_of(Q, "td_ms")}
            | with_perm("W", R14, X14.loc[Y14.index, "td_ms"], X14.loc[Y14.index, "hr_sp5"], tau_of(Q, "td_ms")),
            {"arm": "E3b tau = Erlangen ICG timing", "tau": tau_of(Qr, "td_ref")}
            | with_perm("W", R14, X14.loc[Y14.index, "td_ms"], X14.loc[Y14.index, "hr_sp5"], tau_of(Qr, "td_ref"))]
    E3 = pd.DataFrame(rows).assign(base_sbp=B14.sbp.mean(), base_dbp=B14.dbp.mean())
    E3.to_csv(OUT / "e3.csv", index=False)
    lines += ["", f"E3 our 15 (median {B14.sbp.mean():.2f} / {B14.dbp.mean():.2f})", E3.round(3).to_string(index=False)]
    txt = "\n".join(lines)
    (OUT / "summary.txt").write_text(txt, encoding="utf-8")
    print(txt)


if __name__ == "__main__":
    main()
