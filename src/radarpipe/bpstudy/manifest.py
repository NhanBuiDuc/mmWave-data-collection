"""Audit of the Omron timestamps, the anchor windows, the weak labels and the split, written before any training.

Fields that exist in a Recorder session (and only these are used):
    cuff_start  events.csv `cuff_start` / bp_readings.csv frame_start: the first Space (START pressed on the Omron)
    cuff_end    events.csv `cuff_end` / frame_end: the second Space (the Omron showed its numbers); missing when the
                second Space was never pressed (the row's frame_end is then the session end)
    entered     bp_readings.csv `entered`: when the numbers were typed. NEVER used as the time of the measurement
    radar       frame k is at k / frame rate s from radar frame 0 (frame_clock.csv / frame_times.f64 give the PC
                clock of a frame; the radar's own frame number is the time axis of every table)

Locked rules (protocol of 2026-11-02, section 2):
    representative time of a reading  t = end - max(end - start, OMRON_S) / 2  (the midpoint of the cuff interval
        when Space-to-Space is at least OMRON_S; a shorter interval means the first Space came late, and the
        reading is placed OMRON_S / 2 before its numbers, the rule of train_RF-BP/make_labels.py). Without a
        second Space: t = start + OMRON_S / 2. A convention for synchronisation, not a validated physiological time.
    cuff interval (artifact flag)     [start, end + GUARD_S]; without a second Space [start, session end]
    window flags                      cuff (overlaps a cuff interval), exercise (overlaps an intervention step),
                                      lost (more than LOST_MAX of its 10-Hz samples invalid)
    anchor window of a reading        among the windows without a flag, the one whose centre is nearest t; none when
                                      that is more than MAX_GAP_S away. Two readings never share a window (the
                                      farther one loses it). The signed gap (centre - t) is kept.
    interval                          two readings next in time, both with an anchor, no intervention step between
    interior windows (weak / mean teacher)  centre strictly between the two t, not an anchor, no flag;
                                      alpha = (centre - t0) / (t1 - t0) in [0, 1]; weak label = (1 - alpha) y0 + alpha y1
                                      (an ASSUMPTION about BP between two readings), training subjects only
    reading quality flags             short_interval (Space-to-Space < SHORT_S), long_interval (> LONG_S), end_missing.
                                      Reported; no reading is dropped because of them or because of a prediction error.
Split: by subject, before any window is cut; every session of a subject in one partition.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from radarpipe.bpstudy import data, features, maps, quality
from radarpipe.recorder.plan import INTERVENTION
from radarpipe.recorder.store import load_session

OMRON_S, GUARD_S = 40.0, 5.0
SHORT_S, LONG_S = 20.0, 75.0
LOST_MAX, MAX_GAP_S = 0.02, 120.0


def readings(session) -> pd.DataFrame:
    """One row per Omron measurement with numbers: times, representative time, quality flags."""
    fps, end_s = session.config.frame_rate_hz, session.num_frames / session.config.frame_rate_hz
    ends = {int(e["frame"]) for e in session.events if e["type"] == "cuff_end"}
    rows = []
    for r in session.readings:
        if r["sbp"] in ("", None):
            continue
        start, end = r["frame_start"] / fps, r["frame_end"] / fps
        missing = int(r["frame_end"]) not in ends
        flags = []
        if missing:
            flags.append("end_missing")
            t, cuff = start + OMRON_S / 2, (start, end_s)
        else:
            t, cuff = end - max(end - start, OMRON_S) / 2, (start, end + GUARD_S)
            if end - start < SHORT_S:
                flags.append("short_interval")
            elif end - start > LONG_S:
                flags.append("long_interval")
        rows.append({"subject_id": session.info.get("subject", ""), "session_id": session.path.name,
                     "reading_id": int(r["reading_id"]), "name": r["name"], "step": int(r["step"]),
                     "cuff_start_time": round(start, 3), "cuff_end_time": None if missing else round(end, 3),
                     "t_rep": round(t, 3), "cuff_lo": cuff[0], "cuff_hi": cuff[1], "sbp": float(r["sbp"]),
                     "dbp": float(r["dbp"]), "entered": r.get("entered", ""), "quality_flags": ";".join(flags)})
    return pd.DataFrame(rows)


def exercise_spans(session) -> list[tuple[float, float, int]]:
    return [(r["t_start_s"], r["t_end_s"], int(r["step"])) for r in session.steps
            if r["type"] == INTERVENTION and r["status"] in ("done", "repeated")]


def session_rows(folder: Path, split: str, gate_rule: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """(manifest rows of one session, its readings, its window maps, its window features). `gate_rule`: windows the
    radar-only quality gate (bpstudy.quality, rule chosen against the Polar H10 on other people) rejects get the flag
    'lowq': no anchor, no interior window."""
    session = load_session(folder)
    cube = data.cube(folder)
    W = maps.windows(cube)
    phys = features.window_features(cube)
    R = readings(session)
    ex = exercise_spans(session)
    n = len(W["maps"])
    flags = [[] for _ in range(n)]
    for i in range(n):
        a, b = W["start_s"][i], W["end_s"][i]
        if any(lo < b and a < hi for lo, hi in zip(R.cuff_lo, R.cuff_hi)):
            flags[i].append("cuff")
        if any(lo < b and a < hi for lo, hi, _ in ex):
            flags[i].append("exercise")
        if W["invalid_share"][i] > LOST_MAX:
            flags[i].append("lost")
    if gate_rule:
        keep = quality.gate(quality.windows(cube), gate_rule)
        for i in np.flatnonzero(~keep[:n]):
            flags[i].append("lowq")
    clean = np.array([not f for f in flags])
    # anchors: nearest clean window, no sharing (the nearer reading keeps it)
    anchor, gap = {}, {}
    for j, r in R.iterrows():
        d = np.where(clean, np.abs(W["centre_s"] - r.t_rep), np.inf)
        i = int(np.argmin(d))
        if np.isfinite(d[i]) and d[i] <= MAX_GAP_S:
            anchor[j], gap[j] = i, float(W["centre_s"][i] - r.t_rep)
    for j in list(anchor):
        for k in list(anchor):
            if j != k and j in anchor and k in anchor and anchor[j] == anchor[k]:
                far = j if abs(gap[j]) > abs(gap[k]) else k
                anchor.pop(far)
                R.loc[far, "quality_flags"] = ";".join(x for x in (R.loc[far, "quality_flags"], "shared_window") if x)
    R["anchor_window"] = [anchor.get(j, -1) for j in R.index]
    R["alignment_gap"] = [round(gap[j], 3) if j in anchor else None for j in R.index]
    R.loc[R.anchor_window < 0, "quality_flags"] = R.loc[R.anchor_window < 0, "quality_flags"].map(
        lambda f: ";".join(x for x in (f, "no_anchor_window") if x))
    base = {"subject_id": session.info.get("subject", ""), "session_id": session.path.name, "split": split}
    rows = []
    for i in range(n):
        rows.append({**base, "window_id": i, "radar_start": W["start_s"][i], "radar_end": W["end_s"][i],
                     "radar_center": W["centre_s"][i], "quality_flags": ";".join(flags[i]), "label_type": "none",
                     "reading_id": None, "bp_start": None, "bp_end": None, "cuff_start_time": None,
                     "cuff_end_time": None, "alignment_gap": None, "alpha": None, "sbp": None, "dbp": None})
    M = pd.DataFrame(rows)
    order = R.sort_values("t_rep").index.tolist()
    for pos, j in enumerate(order):                                     # measured anchors
        r = R.loc[j]
        if r.anchor_window < 0:
            continue
        i = int(r.anchor_window)
        kind = "measured_start" if pos == 0 else "measured_end" if pos == len(order) - 1 else "measured_mid"
        M.loc[i, ["label_type", "reading_id", "cuff_start_time", "cuff_end_time", "alignment_gap", "sbp", "dbp"]] = \
            [kind, int(r.reading_id), r.cuff_start_time, r.cuff_end_time, r.alignment_gap, r.sbp, r.dbp]
    for j0, j1 in zip(order[:-1], order[1:]):                            # intervals -> interior windows
        r0, r1 = R.loc[j0], R.loc[j1]
        if r0.anchor_window < 0 or r1.anchor_window < 0:
            continue
        if any(r0.t_rep < hi and lo < r1.t_rep for lo, hi, _ in ex):
            continue
        inside = (M.radar_center > r0.t_rep) & (M.radar_center < r1.t_rep) & (M.label_type == "none") & clean
        for i in np.flatnonzero(inside.to_numpy()):
            alpha = float((W["centre_s"][i] - r0.t_rep) / (r1.t_rep - r0.t_rep))
            weak = split == "train"                                     # never a weak label from test readings
            M.loc[i, ["label_type", "bp_start", "bp_end", "alpha"]] = \
                ["interpolated_weak" if weak else "interior_unlabeled", int(r0.reading_id), int(r1.reading_id), round(alpha, 4)]
            if weak:
                M.loc[i, ["sbp", "dbp"]] = [(1 - alpha) * r0.sbp + alpha * r1.sbp, (1 - alpha) * r0.dbp + alpha * r1.dbp]
    R["split"] = split
    return M, R, W["maps"], phys


def build(train: list[Path], test: list[Path], out: Path, gate_rule: str | None = None) -> dict:
    """Write manifest.csv, readings.csv, windows.npz, protocol.json into `out`; return the protocol dict."""
    out.mkdir(parents=True, exist_ok=True)
    parts = [(Path(f), "train") for f in train] + [(Path(f), "test") for f in test]
    subjects = {}
    for f, split in parts:                                               # subject-wise split, checked first
        subj = load_session(f).info.get("subject", f.name)
        if subjects.setdefault(subj, split) != split:
            raise ValueError(f"subject {subj} is in two partitions")
    Ms, Rs, Xs, Fs = [], [], [], []
    for f, split in parts:
        M, R, X, F = session_rows(f, split, gate_rule)
        Ms.append(M)
        Rs.append(R)
        Xs.append(X)
        Fs.append(F)
    channels = {x.shape[1] for x in Xs}
    if len(channels) != 1:
        raise ValueError(f"sessions with different numbers of virtual channels: {channels}")
    M = pd.concat(Ms, ignore_index=True)
    M.insert(0, "row", np.arange(len(M)))
    R = pd.concat(Rs, ignore_index=True)
    np.savez_compressed(out / "windows.npz", maps=np.concatenate(Xs), phys=np.concatenate(Fs),
                        phys_names=np.array(features.NAMES))
    M.to_csv(out / "manifest.csv", index=False)
    R.drop(columns=["cuff_lo", "cuff_hi"]).to_csv(out / "readings.csv", index=False)
    split_hash = hashlib.sha256(json.dumps(sorted(subjects.items())).encode()).hexdigest()[:12]
    protocol = {"split": subjects, "split_hash": split_hash, "sessions": [str(f) for f, _ in parts],
                "window": {"length_s": maps.WIN_S, "step_s": maps.STEP_S, "bins": maps.NB, "cells": maps.NF,
                           "rate": "radar frame rate (200 Hz), no down-sampling",
                           "representation": "per-antenna range x |f| map adapted from best40 (parralejo_fe.dl_rdm): "
                                             "30 cells of 1/6 Hz over 0-5 Hz + 18 log cells over 5-100 Hz"},
                "timestamp_rule": f"t = end - max(end - start, {OMRON_S:g}) / 2; no second Space: start + {OMRON_S / 2:g}",
                "cuff_artifact_interval": f"[start, end + {GUARD_S:g} s]", "lost_max": LOST_MAX, "max_gap_s": MAX_GAP_S,
                "quality_criteria": f"short_interval < {SHORT_S:g} s, long_interval > {LONG_S:g} s, end_missing: reported, "
                                    "no reading dropped", "weak_labels": "training subjects only, between two readings "
                                    "without an intervention between, alpha in [0, 1], an assumption",
                "quality_gate": gate_rule or "none",
                "label_types": "measured_start / measured_mid / measured_end (anchor windows of readings, in time "
                               "order), interpolated_weak (train), interior_unlabeled (test), none"}
    protocol["counts"] = {f"{k[0]}/{k[1]}": int(v) for k, v in M.groupby(["split", "label_type"]).size().items()}
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")
    return protocol
