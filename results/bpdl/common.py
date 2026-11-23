"""Shared pieces of the bpdl experiments: the beat dataset (build_beatset.py) as window ensembles + DSP timing, the
Omron labels of the labelled sessions only, LOSO scoring as run_radar_search14 (each subject's MAE over its own
readings, subjects equal), the Windkessel W-map-hr teacher and a subject-permutation helper."""
import torch  # noqa: F401  (before numpy on this PC)
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "bpfeat"))
import run_cardiac_timing as ct  # noqa: E402
from labelled import sessions as labelled  # noqa: E402
from radarpipe.bpstudy.manifest import readings  # noqa: E402
from radarpipe.recorder.store import load_session  # noqa: E402

BS = Path("results/bpdl/beatset")
FS_E = 100.0                                   # envelope / displacement rate (acc 200 Hz)
PRE, POST = 0.3, 1.2                           # DNN input span around the mark (s)
ALIAS = {"Thien": "phuoc_thien", "nhan": "Nhan"}   # Data Recorder names of the same people
BETA_MAP = (0.27 + 2 * 0.09) / 3


def person(session: str, subject: str) -> str:
    return ALIAS.get(subject, subject)


def label_table() -> pd.DataFrame:
    """Omron readings of the labelled sessions only -> subject, session, reading_id, sbp, dbp."""
    R = pd.concat([readings(load_session(p)) for p in labelled()], ignore_index=True)
    R = R[R.sbp.notna()].rename(columns={"subject_id": "subject", "session_id": "session"})
    return R[["subject", "session", "reading_id", "t_rep", "sbp", "dbp"]].reset_index(drop=True)


def ensembles(z, i: int) -> dict:
    """window i of a beatset npz -> ensemble beats and DSP timing (run_cardiac_timing rules on the 100-Hz envelope)."""
    m = z["marks"][z["marks_off"][i]:z["marks_off"][i + 1]]
    g = z["good"][z["marks_off"][i]:z["marks_off"][i + 1]]
    T = float(z["T"][i])
    eh, el = z["env_hf"][i].astype(float), z["env_lf"][i].astype(float)
    me = (m / 2).round().astype(int)                                       # 200 -> 100 Hz
    a, b = int(PRE * FS_E), int(POST * FS_E)
    sel = g & (me >= max(a, int(ct.PRE_S * FS_E))) & (me + max(b, int(ct.POST_S * FS_E)) <= len(eh))
    ibi = np.diff(m)[g[:-1] & g[1:]] / z["fs"] if len(m) > 1 else np.zeros(0)
    out = {"n_good": int(sel.sum()), "rr_ms": 1e3 * float(np.median(ibi)) if len(ibi) else np.nan, "T": T,
           "periodicity": float(z["periodicity"][i]), "t0": float(z["t0"][i])}
    if sel.sum() < 5:
        return out
    idx = me[sel]
    Sx = {k: np.stack([e[j - a:j + b] for j in idx]) for k, e in (("hf", eh), ("lf", el))}
    out["x"] = np.stack([Sx["hf"].mean(0), Sx["lf"].mean(0)]).astype(np.float32)
    d = z["disp"][i][0].astype(float)                                      # chest pulse (round 3, D12): mean beat of
    dm = np.stack([d[j - a:j + b] for j in idx]).mean(0)                   # the first displacement channel, largest
    dm *= np.sign(dm[a + int(np.argmax(np.abs(dm[a:a + int(0.4 * FS_E)])))]) or 1.0   # extreme in [0, 0.4] s positive,
    out["xd"] = (dm / (dm.std() + 1e-12)).astype(np.float32)               # per-window scale
    p0, p1 = int(ct.PRE_S * FS_E), int(ct.POST_S * FS_E)
    E = np.stack([eh[j - p0:j + p1] for j in idx])
    ao, ac, prom, h = ct.ao_ac(E.mean(0), FS_E, T)
    lv = lambda S: (lambda o, c: (c - o) * 1e3)(*ct.ao_ac(S.mean(0), FS_E, T)[:2])
    tpl = E.mean(0)
    sqi = np.array([np.corrcoef(e, tpl)[0, 1] for e in E])
    out |= {"lvet_ms": (ac - ao) * 1e3, "lvet_odd": lv(E[0::2]), "lvet_even": lv(E[1::2]),
            "ac_contrast": prom / (h - np.median(tpl) + 1e-30), "sqi": sqi, "E": E, "sqi_med": float(np.median(sqi))}
    out["td_ms"] = out["rr_ms"] - out["lvet_ms"]
    out["ok"] = bool(out["n_good"] >= ct.MIN_BEATS and out["periodicity"] >= ct.MIN_PER
                     and out["ac_contrast"] >= ct.MIN_CONTRAST and abs(out["lvet_odd"] - out["lvet_even"]) <= ct.MAX_SPLIT_MS)
    return out


def windows(keep_beats: bool = False, S: pd.DataFrame | None = None) -> tuple[pd.DataFrame, np.ndarray]:
    """every window of every beatset session (S: a subset of sessions.csv) with >= 5 good beats -> (table, X)."""
    S = pd.read_csv(BS / "sessions.csv") if S is None else S
    rows, X = [], []
    for s in S.itertuples():
        z = np.load(BS / f"{s.session}.npz")
        for i in range(len(z["t0"])):
            w = ensembles(z, i)
            if "x" not in w:
                continue
            X.append(np.vstack([w.pop("x"), w.pop("xd")[None]]))           # [env_hf, env_lf, disp]
            if not keep_beats:
                w.pop("E", None)
                w.pop("sqi", None)
            rows.append({"session": s.session, "person": person(s.session, s.subject), "labelled": bool(s.labelled)} | w)
    return pd.DataFrame(rows), np.stack(X)


def session_quantities(Wt: pd.DataFrame) -> pd.DataFrame:
    """per person: Td (median over ok windows, all windows if none ok), HR from the radar beat intervals (SCG band)."""
    def agg(g):
        k = g[g.ok] if g.ok.any() else g
        return pd.Series({"td_ms": k.td_ms.median(), "hr": 60e3 / g.rr_ms.median()})
    return Wt.groupby("person").apply(agg)


def wmap_hr_values(Y: pd.DataFrame, td_tr: pd.Series, hr_tr: pd.Series, td, hr):
    """SBP, DBP of W-map-hr for arrays td, hr, the fit (tau, MAP, HR median) on the training persons of Y."""
    tau = float(np.median(-td_tr[Y.index] / np.log(Y.dbp / Y.sbp)))
    r = np.exp(-np.asarray(td, float) / tau)
    m = float(((Y.sbp + 2 * Y.dbp) / 3).median()) + BETA_MAP * (np.asarray(hr, float) - float(hr_tr[Y.index].median()))
    S = 3 * m / (1 + 2 * r)
    return S, r * S


def score(R: pd.DataFrame, P: pd.DataFrame) -> pd.DataFrame:
    """P: index person, columns sbp, dbp (predictions) -> per-subject MAE over its readings."""
    rows = []
    for s, g in R.groupby("subject"):
        rows.append({"subject": s, "sbp": float(np.mean(np.abs(P.loc[s, "sbp"] - g.sbp))),
                     "dbp": float(np.mean(np.abs(P.loc[s, "dbp"] - g.dbp)))})
    return pd.DataFrame(rows).set_index("subject")


def median_baseline(R: pd.DataFrame) -> pd.DataFrame:
    Y = R.groupby("subject")[["sbp", "dbp"]].mean()
    return pd.DataFrame({s: Y.drop(s).median() for s in Y.index}).T


def summary(name: str, E: pd.DataFrame, B: pd.DataFrame) -> dict:
    return {"arm": name, "sbp": round(E.sbp.mean(), 2), "dbp": round(E.dbp.mean(), 2),
            "base_sbp": round(B.sbp.mean(), 2), "base_dbp": round(B.dbp.mean(), 2),
            "wins_sbp": int((E.sbp < B.sbp).sum()), "wins_dbp": int((E.dbp < B.dbp).sum()),
            "sbp_wo_samchen": round(E.sbp.drop("SamChen").mean(), 2), "dbp_wo_samchen": round(E.dbp.drop("SamChen").mean(), 2)}
