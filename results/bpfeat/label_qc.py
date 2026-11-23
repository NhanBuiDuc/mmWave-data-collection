"""Label QC of the Omron readings, rule set LQC-1 (written 06/11 before any model was rescored with it). For one session
folder, or every labelled session (labelled.py sessions()), one row per Omron attempt with its flags, the reason and a
suggested weight / policy -> results/bpfeat/label_qc/. Inputs: bp_readings.csv, events.csv, the Polar H10 (h10/hr.csv,
h10/sync.json) and the radar quality (qc_segments.csv, session.json, 25_cardiac_timing/cardiac_timing.csv). It NEVER
reads a model prediction or a BP error: a reading is judged only by how it was taken. The H10 and the cuff PR serve the
label QC only and are never model inputs (the models stay radar-only).

Cuff window of a reading: [end - max(end - start, 40 s), end] (the representative-time rule of bpstudy.manifest: a
short Space-to-Space interval means the first Space came late); [start, start + 40 s] without a second Space.

LQC-1 value flags (the number itself may be off; each halves the weight, floor 0.25):
    retry_after_fail  a failed attempt or a cuff_retry less than 60 s before the start (ESH 2021: 3-5 min seated rest,
                      1 min between readings; this cuff re-inflated at once after an aborted one)
    motion_in_cuff    a motion warning raised or active inside the cuff window (oscillometry needs a still arm)
    posture_change    a distance warning raised from 30 s before the window to its end with the chest >= 5 cm away
                      from where it was at the start (the person moved: back support and arm height may have changed).
                      Only warnings against the start position ('lúc đầu'); the old ones against the typed distance
                      ('entered 25 cm', 05/10) say nothing about movement
    pr_mismatch       |cuff PR - H10 HR in the window| > max(10 % of H10, 5 bpm) (Omron pulse accuracy +-5 % of the
                      reading: the cuff did not follow the real pulse)
    irregular_rr      > 10 % of successive H10 RR in the window change by > 20 % (ESH 2021 2.1: validated devices may
                      be inaccurate in arrhythmia)
    implausible       SBP outside 70-250, DBP outside 40-150 or PP < 10 mmHg: weight 0
session flags (which reading is off cannot be told; weight unchanged, policy 'verify'):
    pair_diff_gt10    two readings of the same condition differ by > 10 mmHg in SBP or DBP (ESC/ESH 2018: a third
                      reading is needed); readings after exercise ('recovery') are expected to differ
    identical_pair    SBP, DBP and PR all equal in two readings (compare with the device memory: a copied number?)
information only (weight unchanged):
    narrow_pp         PP < 25 % of SBP (read it with the H10 HR: a short diastole raises DBP / SBP, Windkessel)
    hypertensive      SBP >= 140 or DBP >= 90 (ESH grade 1+): rare here but valid; never a reason to drop (PulseDB:
                      thresholding BP values biases a test set; AAMI/ISO want >= 20 % of readings >= 140 / >= 85)
    paper_entry       typed after the session from paper
    first_reading     the first reading of the session (ESH 2021 averages the last two of three)
    away_from_start   a distance warning (against the start position) still active in the cuff window
timing flags (radar alignment of a reading, not its value; bpstudy.manifest): short_interval, long_interval, end_missing.
radar flags (the radar segment of the session; they concern the features, not the label): chest outside the
position limits, lost frames > 0.1 %, seconds of motion warnings, radar timing unreliable (run_cardiac_timing).
Policy of a reading: 'drop' (weight 0), 'down' (weight < 1), 'verify' (a session flag), 'keep'. The QC'd label of a
session is the weighted mean of its readings.
Opt-in for training scripts: qc_labels(R, policy); the default 'raw' (or the environment variable BP_LABEL_POLICY)
returns the Omron labels unchanged, so nothing changes unless a script asks.
python results/bpfeat/label_qc.py [<session folder> ...]"""
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RULES = "LQC-1"
OUT = Path("results/bpfeat/label_qc")
CT = Path("results/bpfeat/25_cardiac_timing/cardiac_timing.csv")
OMRON_S, SHORT_S, LONG_S = 40.0, 20.0, 75.0                               # bpstudy.manifest
RETRY_S, POSTURE_PRE_S, POSTURE_CM = 60.0, 30.0, 5.0
VALUE = ("retry_after_fail", "motion_in_cuff", "posture_change", "pr_mismatch", "irregular_rr")
REASON = {"retry_after_fail": "đo lại ngay sau lần hỏng", "motion_in_cuff": "cử động trong lúc bơm",
          "posture_change": "người xê dịch ngay trước / trong lúc đo", "pr_mismatch": "PR cuff lệch H10",
          "irregular_rr": "nhịp không đều (H10)", "implausible": "ngoài khoảng sinh lý",
          "pair_diff_gt10": "hai lần đo lệch > 10 mmHg", "identical_pair": "hai lần đo giống hệt (kiểm tra bộ nhớ máy)"}


def spans(E: pd.DataFrame, kind: str, end_s: float) -> list[tuple[float, float, str]]:
    """(raised, cleared, text) of the warnings of one kind ('motion', 'distance', 'loss')."""
    out, open_ = [], None
    for _, e in E[(E.type == "warning") & E.value.astype(str).str.startswith(kind + ":")].iterrows():
        if "cleared" in str(e.value):
            if open_ is not None:
                out.append((open_[0], e.t_s, open_[1]))
            open_ = None
        elif open_ is None:
            open_ = (e.t_s, str(e.value))
    if open_ is not None:
        out.append((open_[0], end_s, open_[1]))
    return out


def h10_window(folder: Path, lo: float, hi: float) -> tuple[float, float, int]:
    """(H10 HR from the RR of the beats inside [lo, hi], fraction of successive RR changing by > 20 %, RR count)."""
    f = folder / "h10" / "hr.csv"
    if not f.exists():
        return np.nan, np.nan, 0
    sync = folder / "h10" / "sync.json"
    delay = json.loads(sync.read_text(encoding="utf-8"))["report_delay"]["seconds"] if sync.exists() else 2.3
    H = pd.read_csv(f)
    H = H[(H.radar_t_s >= lo + delay) & (H.radar_t_s <= hi + delay)]
    rr = np.array([float(x) for v in H.h10_rr_ms.dropna().astype(str) for x in v.split()])
    if len(rr) < 5:
        return np.nan, np.nan, len(rr)
    return 60000.0 / rr.mean(), float(np.mean(np.abs(np.diff(rr)) / rr[:-1] > 0.2)), len(rr)


def radar_quality(folder: Path, E: pd.DataFrame, end_s: float) -> dict:
    info = json.loads((folder / "session.json").read_text(encoding="utf-8")) if (folder / "session.json").exists() else {}
    lim = info.get("position_limits", {}).get("distance_cm", [np.nan, np.nan])
    q = {"chest_cm": np.nan, "chest_outside_limits": False, "lost_frames_pct": np.nan, "motion_s": np.nan,
         "radar_timing_reliable": np.nan}
    if (folder / "qc_segments.csv").exists():
        Q = pd.read_csv(folder / "qc_segments.csv")
        if len(Q):
            r = Q.iloc[0]
            q["chest_cm"] = round(100 * float(r.chest_m), 1)
            q["chest_outside_limits"] = bool(not (lim[0] <= q["chest_cm"] <= lim[1])) if np.isfinite(lim[0]) else False
            q["lost_frames_pct"] = round(100 * float(r.lost_frames) / float(r.frames_expected), 3)
            lo, hi = float(r.frame_start) / 200.0, float(r.frame_end) / 200.0
            q["motion_s"] = round(sum(max(0.0, min(b, hi) - max(a, lo)) for a, b, _ in spans(E, "motion", end_s)), 1)
    if CT.exists():
        C = pd.read_csv(CT)
        c = C[C.session == folder.name]
        if len(c):
            q["radar_timing_reliable"] = bool(c.reliable.iloc[0])
    return q


def session_qc(folder: Path) -> pd.DataFrame:
    folder = Path(folder)
    info = json.loads((folder / "session.json").read_text(encoding="utf-8")) if (folder / "session.json").exists() else {}
    B = pd.read_csv(folder / "bp_readings.csv")
    E = pd.read_csv(folder / "events.csv")
    end_s = float(E.t_s.max())
    ends = E[E.type == "cuff_end"].t_s.to_numpy()
    retry = E[E.type == "cuff_retry"].t_s.to_numpy()
    motion, distance = spans(E, "motion", end_s), spans(E, "distance", end_s)
    radar = radar_quality(folder, E, end_s)
    rows = []
    for i, r in B.iterrows():
        start, end = float(r.t_start_s), float(r.t_end_s)
        has_end = bool(len(ends) and np.min(np.abs(ends - end)) < 0.01)
        lo, hi = (end - max(end - start, OMRON_S), end) if has_end else (start, start + OMRON_S)
        failed = pd.isna(r.sbp)
        flags, timing, info_f = [], [], []
        prev_failed = B.iloc[:i][B.iloc[:i].sbp.isna() & (start - B.iloc[:i].t_end_s.astype(float) < RETRY_S)]
        if not failed and (len(prev_failed) or np.any((retry <= start) & (start - retry < RETRY_S))):
            flags.append("retry_after_fail")
        if any(a < hi and b > lo for a, b, _ in motion):
            flags.append("motion_in_cuff")
        moved = [(a, b) for a, b, text in distance if "entered" not in text and len(cm := [
            float(x) for x in re.findall(r"(\d+(?:\.\d+)?) cm", text)]) >= 2 and abs(cm[0] - cm[1]) >= POSTURE_CM]
        if any(lo - POSTURE_PRE_S <= a <= hi for a, _ in moved):
            flags.append("posture_change")
        elif any(a < lo and b > lo for a, b in moved):
            info_f.append("away_from_start")
        hr, irr, n_rr = h10_window(folder, lo, hi)
        if not failed and np.isfinite(hr) and pd.notna(r.pr) and abs(float(r.pr) - hr) > max(0.1 * hr, 5.0):
            flags.append("pr_mismatch")
        if np.isfinite(irr) and irr > 0.1:
            flags.append("irregular_rr")
        if not failed:
            s, d = float(r.sbp), float(r.dbp)
            if not (70 <= s <= 250 and 40 <= d <= 150 and s - d >= 10):
                flags.append("implausible")
            if s - d < 0.25 * s:
                info_f.append("narrow_pp")
            if s >= 140 or d >= 90:
                info_f.append("hypertensive")
            if "typed" in str(r.note) or "paper" in str(r.note):
                info_f.append("paper_entry")
            if not has_end:
                timing.append("end_missing")
            elif end - start < SHORT_S:
                timing.append("short_interval")
            elif end - start > LONG_S:
                timing.append("long_interval")
        w = 0.0 if failed or "implausible" in flags else max(0.25, 0.5 ** sum(f in VALUE for f in flags))
        rows.append({"session": folder.name, "subject": info.get("subject", folder.name.split("_")[1]),
                     "reading_id": int(r.reading_id), "name": r["name"], "sbp": r.sbp, "dbp": r.dbp, "pr": r.pr,
                     "cuff_lo_s": round(lo, 2), "cuff_hi_s": round(hi, 2), "h10_hr": round(hr, 1) if np.isfinite(hr) else np.nan,
                     "pr_minus_h10": round(float(r.pr) - hr, 1) if np.isfinite(hr) and pd.notna(r.pr) else np.nan,
                     "rr_irregular_frac": round(irr, 3) if np.isfinite(irr) else np.nan, "n_rr": n_rr,
                     "condition": r.get("condition", ""), "failed": failed, "flags": ";".join(flags), "timing_flags": ";".join(timing),
                     "info_flags": ";".join(info_f), "weight": w})
    D = pd.DataFrame(rows)
    ok = D[~D.failed]
    sess = []
    if any(len(c) >= 2 and (np.ptp(c.sbp) > 10 or np.ptp(c.dbp) > 10) for _, c in ok.groupby("condition")):
        sess.append("pair_diff_gt10")
    if len(ok) >= 2 and ok[["sbp", "dbp", "pr"]].duplicated().any():
        sess.append("identical_pair")
    D["session_flags"] = np.where(D.failed, "", ";".join(sess))
    first = ok.index.min() if len(ok) else None
    D.loc[D.index == first, "info_flags"] = D.loc[D.index == first, "info_flags"].map(lambda v: ";".join(filter(None, [v, "first_reading"])))
    D["policy"] = ["drop" if r.weight == 0 else "down" if r.weight < 1 else "verify" if r.session_flags else "keep"
                   for _, r in D.iterrows()]
    D["reason"] = ["lần đo hỏng, không có số" if r.failed else
                   "; ".join(REASON[f] for f in (r["flags"].split(";") + r.session_flags.split(";")) if f in REASON)
                   for _, r in D.iterrows()]
    for k, v in radar.items():
        D[f"radar_{k}" if not k.startswith("radar") else k] = v
    D["rules"] = RULES
    return D


def summary(D: pd.DataFrame) -> pd.DataFrame:
    ok = D[~D.failed]
    g = ok.groupby("session")
    S = g.agg(subject=("subject", "first"), readings=("sbp", "size"), raw_sbp=("sbp", "mean"), raw_dbp=("dbp", "mean"))
    S["qc_sbp"] = g.apply(lambda d: np.average(d.sbp, weights=d.weight) if d.weight.sum() else np.nan)
    S["qc_dbp"] = g.apply(lambda d: np.average(d.dbp, weights=d.weight) if d.weight.sum() else np.nan)
    S["flagged_readings"] = g.apply(lambda d: int((d.policy != "keep").sum()))
    S["session_flags"] = g.session_flags.first()
    S["policies"] = g.policy.agg(lambda v: ",".join(v))
    for c in [c for c in D.columns if c.startswith("radar_")]:
        S[c] = g[c].first()
    S["rules"] = RULES
    return S.reset_index()


def qc_labels(R: pd.DataFrame, policy: str | None = None) -> pd.DataFrame:
    """Opt-in labels for a training script. R: rows (session_id, reading_id, sbp, dbp, ...), e.g.
    run_radar_search14.data()[0]. Adds a 'weight' column:
        raw         1 for every reading (the default; the Omron labels unchanged)
        weighted    the LQC-1 weight
        clean_only  1 for the readings without a value flag, 0 for the others, unless no reading of the session is clean
    A training label is then the weighted mean of a subject's readings. Score models on the raw labels."""
    policy = policy or os.environ.get("BP_LABEL_POLICY", "raw")
    R = R.copy()
    if policy == "raw":
        return R.assign(weight=1.0)
    f = OUT / "readings.csv"
    Q = pd.read_csv(f) if f.exists() else run()
    Q = Q[Q.rules == RULES][["session", "reading_id", "weight", "flags"]].rename(columns={"session": "session_id"})
    R = R.merge(Q, on=["session_id", "reading_id"], how="left")
    R["weight"] = R.weight.fillna(1.0)
    if policy == "clean_only":
        clean = R["flags"].fillna("").eq("")
        has_clean = clean.groupby(R.session_id).transform("any")
        R["weight"] = np.where(has_clean, clean.astype(float), 1.0)
    elif policy != "weighted":
        raise ValueError(f"unknown label policy {policy!r}")
    return R.drop(columns="flags")


def run(folders=None) -> pd.DataFrame:
    """Every labelled session -> readings.csv + sessions.csv (+ one file per session); given folders -> their files."""
    full = not folders
    if full:
        sys.path.insert(0, str(Path(__file__).parent))
        from labelled import sessions
        folders = sessions()
    OUT.mkdir(parents=True, exist_ok=True)
    D = pd.concat([session_qc(Path(f)) for f in folders], ignore_index=True)
    for s, d in D.groupby("session", sort=False):
        d.to_csv(OUT / f"{s}.csv", index=False)
    if full:
        D.to_csv(OUT / "readings.csv", index=False)
        summary(D).round(2).to_csv(OUT / "sessions.csv", index=False)
    return D


if __name__ == "__main__":
    D = run([Path(a) for a in sys.argv[1:]] or None)
    pd.set_option("display.width", 250, "display.max_colwidth", 50)
    print(D[["session", "reading_id", "sbp", "dbp", "pr", "h10_hr", "pr_minus_h10", "flags", "session_flags",
             "timing_flags", "info_flags", "weight", "policy"]].to_string(index=False))
    print(summary(D)[["session", "raw_sbp", "raw_dbp", "qc_sbp", "qc_dbp", "session_flags", "policies", "radar_chest_cm",
                      "radar_chest_outside_limits", "radar_motion_s", "radar_timing_reliable"]].round(1).to_string(index=False))
