"""Scripts 01-07 of the guidelines on the project's 200-frame/s recordings. Outputs in results/bpfeat/.

    exp01   (scripts 01-04) signal-processing ablation against the Polar H10: one stage changed at a time from
            DEFAULT; per window HR agreement, beat sensitivity / PPV / F1 and timing jitter against the H10 R-peaks,
            usable beats, beat consistency, cardiac SNR, unwrap jumps, I/Q arc spread. Recordings: the 6 Data Recorder
            people (SELECT the configuration) + Jeff (CONFIRM only). Rule fixed before running: highest mean F1 over
            the 6 people, ties by the lower jitter. Pictures of one window per method.
    exp02   (script 05) the candidate features with the chosen chain, every window of every recording with a person
            (H10 set, the study sessions, the other sessions of known people; BP tables of other sessions never read)
    exp03   (script 06) repeatability (ICC between / within person over the H10 set; across sessions of one person)
            and feature-BP association: within-subject on Manh (7 readings, windows around each reading), between-
            subject not computable with two labelled people (said, not estimated)
    exp04   (script 07) classical ML, subject-wise (leave one labelled subject out): training mean, HR only, ridge,
            elastic net, random forest, gradient boosting on radar features
"""
from __future__ import annotations

import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from radarpipe.bpfeat import beats as B, core, features as F, h10ref
from radarpipe.bpstudy import data

OUT = Path("results/bpfeat")
WIN_S, STEP_S = 30.0, 10.0
H10_SET = sorted(Path("recordings/datarec/BP_RawADC_v2_candidate").glob("*_IWR6843AOP_BP_RawADC_v2_candidate"))
JEFF = Path("recordings/5min/20261102_Jeff_lan1")
MANH = Path("recordings/sessions/20261005_Manh_lan1")
THIEN = Path("recordings/5min/20261103_phuoc_thien_lan1")         # same person as the Data Recorder "Thien" of the H10 set
FARCHAN = Path("recordings/5min/20261103_Farchan_lan1")
LEON = Path("recordings/5min/20261103_Leon_lan1")
TIN = Path("recordings/5min/20261103_Tin_lan1")
YINGLI = Path("recordings/5min/20261103_YingLi_lan1")
LABELLED = ((MANH, "manh"), (JEFF, "jeff"), (THIEN, "thien"), (FARCHAN, "farchan"), (LEON, "leon"), (TIN, "tin"),
            (YINGLI, "yingli"))   # real Omron
DEFAULT = {"select": "amplitude", "correct": "circle", "separate": "filter"}
CONFIGS = {"default": DEFAULT,
           **{f"select={m}": {**DEFAULT, "select": m} for m in core.SELECTIONS if m != "amplitude"},
           **{f"correct={m}": {**DEFAULT, "correct": m} for m in core.CORRECTIONS if m != "circle"},
           **{f"separate={m}": {**DEFAULT, "separate": m} for m in core.SEPARATIONS if m != "filter"}}


def windows(c: dict):
    rF, valid, fs = c["rF"], ~c["invalid"], float(c["fs"])
    static = rF[valid].mean(0)
    W, step = int(WIN_S * fs), int(STEP_S * fs)
    for s in range(0, len(rF) - W + 1, step):
        x = rF[s:s + W].astype(np.complex128)
        x[~valid[s:s + W]] = static
        yield s / fs, x, float((~valid[s:s + W]).mean())


def exp01(recordings=None, configs=CONFIGS, log=print) -> pd.DataFrame:  # quality-ok: called from results/bpfeat scripts 01-06
    out_dir = OUT / "01_04_signal_processing"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in recordings or (H10_SET + [JEFF]):
        t_start = time.time()
        c = data.cube(f)
        fs, lam, r = float(c["fs"]), float(c["lam"]), c["rBins"]
        H = h10ref.beat_times(f)
        for t0, x, miss in windows(c):
            for name, chain in configs.items():
                try:
                    ch = F.run_chain(x, r, lam, fs, chain)
                except (ValueError, np.linalg.LinAlgError) as exc:
                    rows.append({"recording": f.name, "t0": t0, "config": name, "error": str(exc)})
                    continue
                seg = ch["seg"]
                pk = np.array([t0 + b["peak"] / fs for b in seg["beats"]])
                a = h10ref.align(pk, H, t0, t0 + WIN_S)
                sens, ppv = a.get("sensitivity", np.nan), a.get("ppv", np.nan)
                rows.append({"recording": f.name, "role": "confirm" if f == JEFF else "select", "t0": t0, "config": name,
                             "bin": ch["sel"]["bin"], "antenna": ch["sel"]["antenna"], "n_beats": seg["n"],
                             "usable": seg["usable"], "consistency": seg["consistency"],
                             "card_snr_db": core.cardiac_snr(ch["d"], fs), "unwrap_jumps": ch["cor"]["jumps"],
                             "arc_cv": ch["cor"]["arc_cv"], "sensitivity": sens, "ppv": ppv,
                             "f1": 2 * sens * ppv / (sens + ppv) if sens + ppv > 0 else np.nan,
                             "jitter_ms": a.get("jitter_ms", np.nan), "hr_err": a.get("hr_err", np.nan),
                             "delta_s": a.get("delta_s", np.nan)})
        log(f"{f.name}: {time.time() - t_start:.0f} s")
    R = pd.DataFrame(rows)
    R.to_csv(out_dir / "windows.csv", index=False)
    return R


def summarise01(R: pd.DataFrame) -> pd.DataFrame:  # quality-ok: called from results/bpfeat scripts 01-06
    cols = ["f1", "sensitivity", "ppv", "jitter_ms", "hr_err", "usable", "consistency", "card_snr_db", "unwrap_jumps", "arc_cv"]
    sel = R[R.role == "select"].groupby(["config", "recording"])[cols].mean().groupby("config").mean()
    conf = R[R.role == "confirm"].groupby("config")[cols].mean().add_prefix("jeff_")
    T = sel.join(conf[["jeff_f1", "jeff_jitter_ms", "jeff_hr_err", "jeff_usable"]]).sort_values(["f1", "jitter_ms"], ascending=[False, True])
    T.to_csv(OUT / "01_04_signal_processing" / "summary.csv")
    return T


def figures01(f: Path, t0: float, out_dir: Path) -> None:  # quality-ok: called from results/bpfeat scripts 01-06
    """One window of one recording, every method: I/Q trajectories, phase before / after unwrapping, displacement,
    cardiac waveforms, ensemble-averaged beats."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    c = data.cube(f)
    fs, lam, r = float(c["fs"]), float(c["lam"]), c["rBins"]
    s = int(t0 * fs)
    x = c["rF"][s:s + int(WIN_S * fs)].astype(np.complex128)
    sel = core.select(x, r, lam, fs, "amplitude")
    t = np.arange(len(x)) / fs
    fig, ax = plt.subplots(2, 4, figsize=(18, 8))
    for i, m in enumerate(core.CORRECTIONS):
        cor = core.correct(sel["z"], lam, m)
        ax[0, i].plot(cor["w"].real, cor["w"].imag, lw=0.4)
        ax[0, i].set_title(f"I/Q after '{m}' (arc CV {cor['arc_cv']:.2f}, jumps {cor['jumps']})", fontsize=9)
        ax[0, i].axis("equal")
        ax[1, i].plot(t, cor["phase_wrapped"], lw=0.3, label="wrapped")
        ax[1, i].plot(t, cor["phase"] - cor["phase"].mean(), lw=0.8, label="unwrapped")
        ax[1, i].set_title("phase (rad)", fontsize=9)
        ax[1, i].legend(fontsize=7)
    fig.suptitle(f"{f.name[:40]} t0={t0:g} s: stage 2, I/Q correction")
    fig.tight_layout()
    fig.savefig(out_dir / "fig_stage2_iq.png", dpi=90)
    plt.close(fig)
    fig, ax = plt.subplots(3, 1, figsize=(16, 10))
    for m in core.SELECTIONS:
        ch = F.run_chain(x, r, lam, fs, {**DEFAULT, "select": m})
        ax[0].plot(t, ch["sep"]["cardiac"] * 1e3, lw=0.7, label=f"{m} (bin {ch['sel']['bin']}, ant {ch['sel']['antenna']})")
    ax[0].set_title("stage 1: cardiac waveform (um) per selection method")
    ax[0].legend(fontsize=8)
    for m in core.SEPARATIONS:
        sep = core.separate(sel["d"], fs, m)
        ax[1].plot(t, sep["cardiac"] * 1e3, lw=0.7, label=f"{m} cardiac")
        ax[2].plot(t, sep["resp"], lw=0.8, label=f"{m} respiration")
    ax[1].set_title("stage 3: cardiac (um) per separation method")
    ax[2].set_title("stage 3: respiration (mm)")
    for a in ax[1:]:
        a.legend(fontsize=8)
    ax[2].set_xlabel("s")
    fig.tight_layout()
    fig.savefig(out_dir / "fig_stage1_3_waveforms.png", dpi=90)
    plt.close(fig)
    fig, ax = plt.subplots(1, len(core.SEPARATIONS), figsize=(16, 4))
    for i, m in enumerate(core.SEPARATIONS):
        seg = B.segment(core.separate(sel["d"], fs, m)["cardiac"], fs)
        for b in seg["beats"]:
            ax[i].plot(b["shape"], color="#2a78d6" if b.get("ok") else "#eb6834", lw=0.5, alpha=0.6)
        if seg["template"] is not None:
            ax[i].plot(seg["template"], "k", lw=2)
        ax[i].set_title(f"{m}: {seg['n']} beats, usable {seg['usable']:.0%}, consistency {seg['consistency']:.2f}", fontsize=9)
    fig.suptitle("normalised beats (blue: passed QC, orange: rejected; black: template)")
    fig.tight_layout()
    fig.savefig(out_dir / "fig_beats.png", dpi=90)
    plt.close(fig)


# ---------------------------------------------------------------------- 05: features
SESSIONS = [(f, f.name.split("_")[0].lower()) for f in H10_SET] + [(JEFF, "jeff"), (MANH, "manh"), (THIEN, "thien"), (FARCHAN, "farchan"), (LEON, "leon"), (TIN, "tin"), (YINGLI, "yingli")] + \
           [(Path("recordings/sessions") / n, "nhan") for n in ("20261005_Nhan_lan1", "20261005_Nhan_lan2", "20261102_Nhan_lan1")]


def exp02(chain: dict, sessions=SESSIONS, log=print) -> pd.DataFrame:  # quality-ok: called from results/bpfeat scripts 01-06
    out_dir = OUT / "05_features"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for f, person in sessions:
        t_start = time.time()
        c = data.cube(f)
        fs, lam, r = float(c["fs"]), float(c["lam"]), c["rBins"]
        for t0, x, miss in windows(c):
            try:
                feat, _ = F.window_features(x, r, lam, fs, miss, chain)
            except (ValueError, np.linalg.LinAlgError):
                feat = dict.fromkeys(F.NAMES, np.nan)
            rows.append({"person": person, "session": f.name, "config": str(c["config"]), "t0": t0,
                         "centre_s": t0 + WIN_S / 2, **feat})
        log(f"{f.name}: {time.time() - t_start:.0f} s")
    D = pd.DataFrame(rows)
    D.to_csv(out_dir / "features.csv", index=False)
    (out_dir / "feature_dictionary.json").write_text(json.dumps({"groups": F.GROUPS, "chain": chain, "window_s": WIN_S,
                                                                  "step_s": STEP_S, "fs": "radar frame rate (200 Hz)",
                                                                  "doc": F.__doc__}, indent=2), encoding="utf-8")
    return D


# ---------------------------------------------------------------------- 06: repeatability and BP association
QUALITY_OK = 0.5                                                        # usable_beats of a window used for features


def icc1(values: np.ndarray, groups: np.ndarray) -> float:
    """ICC(1): share of the variance between groups (one-way ANOVA, unequal group sizes)."""
    ok = np.isfinite(values)
    v, g = values[ok], groups[ok]
    labels = np.unique(g)
    if len(labels) < 2:
        return np.nan
    n_i = np.array([(g == u).sum() for u in labels])
    means = np.array([v[g == u].mean() for u in labels])
    N, k = len(v), len(labels)
    msb = (n_i * (means - v.mean()) ** 2).sum() / (k - 1)
    msw = sum(((v[g == u] - m) ** 2).sum() for u, m in zip(labels, means)) / (N - k)
    n0 = (N - (n_i ** 2).sum() / N) / (k - 1)
    return float((msb - msw) / (msb + (n0 - 1) * msw))


def readings_table() -> pd.DataFrame:
    from radarpipe.bpstudy.manifest import readings
    from radarpipe.recorder.store import load_session
    R = pd.concat([readings(load_session(f)).assign(person=p) for f, p in LABELLED], ignore_index=True)
    R["pp"] = R.sbp - R.dbp
    return R


def reading_features(D: pd.DataFrame, R: pd.DataFrame, half_s: float = 75.0) -> pd.DataFrame:
    """Median features of the good windows around every reading (centre within +-half_s of its representative time,
    no overlap with any cuff interval of the session; a cuff lasts at least OMRON_S before its second Space, as in
    the representative-time rule, since a short Space interval means both Spaces came near the result)."""
    from radarpipe.bpstudy.manifest import GUARD_S, OMRON_S
    rows = []
    for _, r in R.iterrows():
        W = D[(D.session == r.session_id) & ((D.centre_s - r.t_rep).abs() <= half_s) & (D.usable_beats >= QUALITY_OK)]
        for _, q in R[R.session_id == r.session_id].iterrows():
            if pd.notna(q.cuff_end_time):
                lo, hi = min(q.cuff_start_time, q.cuff_end_time - OMRON_S), q.cuff_end_time + GUARD_S
            else:
                lo, hi = q.cuff_start_time, q.cuff_start_time + 90
            W = W[~((W.t0 < hi) & (W.t0 + WIN_S > lo))]
        rows.append({"person": r.person, "session": r.session_id, "reading": r["name"], "t_rep": r.t_rep, "sbp": r.sbp,
                     "dbp": r.dbp, "pp": r.pp, "windows": len(W), **W[list(F.NAMES)].median().to_dict()})
    return pd.DataFrame(rows)


def _spearman(a, b):
    from scipy.stats import spearmanr
    ok = np.isfinite(a) & np.isfinite(b)
    return spearmanr(a[ok], b[ok])[0] if ok.sum() >= 4 and np.ptp(a[ok]) > 0 else np.nan


def exp03(D: pd.DataFrame, boot: int = 2000, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:  # quality-ok: called from results/bpfeat scripts 01-06
    from scipy.stats import rankdata, spearmanr
    out_dir = OUT / "06_association"
    out_dir.mkdir(parents=True, exist_ok=True)
    G = D[D.usable_beats >= QUALITY_OK]
    rep = []
    for n in F.NAMES:
        v = G[n].to_numpy(float)
        ses = G.groupby("session")[n].median()
        per = G.groupby(["person", "session"])[n].median().reset_index()
        cross = {p: g[n].std() / (abs(g[n].mean()) + 1e-12) for p, g in per.groupby("person") if len(g) > 1}
        rep.append({"feature": n, "group": next(k for k, v_ in F.GROUPS.items() if n in v_),
                    "icc_person": icc1(v, G.person.to_numpy()), "icc_session": icc1(v, G.session.to_numpy()),
                    "within_session_cv": float(G.groupby("session")[n].apply(lambda s: s.std() / (abs(s.mean()) + 1e-12)).median()),
                    "cross_session_cv_manh": cross.get("manh", np.nan), "cross_session_cv_nhan": cross.get("nhan", np.nan),
                    "between_session_cv": float(ses.std() / (abs(ses.mean()) + 1e-12)), "windows": int(np.isfinite(v).sum())})
    REP = pd.DataFrame(rep)
    REP.to_csv(out_dir / "repeatability.csv", index=False)
    RF = reading_features(D, readings_table())
    RF.to_csv(out_dir / "reading_features.csv", index=False)
    M = RF[RF.person == "manh"]
    rng = np.random.default_rng(seed)
    hr = 60 * M.f0_hz.to_numpy(float)
    rows = []
    for n in F.NAMES:
        x = M[n].to_numpy(float)
        for tgt in ("sbp", "dbp", "pp"):
            y = M[tgt].to_numpy(float)
            rho = _spearman(x, y)
            bs = np.array([b for b in (_spearman(x[i], y[i]) for i in (rng.integers(0, len(x), len(x)) for _ in range(boot)))
                           if np.isfinite(b)])
            ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(hr)
            partial = np.nan
            if ok.sum() >= 5 and n != "f0_hz" and np.ptp(x[ok]) > 0:     # heart rate partialled out of both ranks
                rx, ry, rh = rankdata(x[ok]), rankdata(y[ok]), rankdata(hr[ok])
                res = lambda a: a - np.polyval(np.polyfit(rh, a, 1), rh)
                partial = float(np.corrcoef(res(rx), res(ry))[0, 1])
            fin = np.isfinite(x)
            p = spearmanr(x[fin], y[fin])[1] if fin.sum() >= 4 and np.ptp(x[fin]) > 0 else np.nan
            rows.append({"feature": n, "target": tgt, "n_readings": int(fin.sum()), "spearman": rho,
                         "ci_low": np.percentile(bs, 2.5) if len(bs) else np.nan, "ci_high": np.percentile(bs, 97.5) if len(bs) else np.nan,
                         "p": p, "partial_spearman_hr": partial})
    A = pd.DataFrame(rows)
    ok = A.p.notna()
    if ok.any():                                                         # Benjamini-Hochberg over every test
        p_sorted = A.loc[ok, "p"].sort_values()
        q = (p_sorted * ok.sum() / np.arange(1, ok.sum() + 1))[::-1].cummin()[::-1].clip(upper=1)
        A.loc[q.index, "q_bh"] = q
    A.to_csv(out_dir / "within_subject_manh.csv", index=False)
    J = RF[RF.person == "jeff"].sort_values("t_rep")
    if len(J) == 2:
        cols = list(F.NAMES) + ["sbp", "dbp", "pp"]
        (J.iloc[1][cols].astype(float) - J.iloc[0][cols].astype(float)).to_csv(out_dir / "jeff_change.csv")
    return REP, A


# ---------------------------------------------------------------------- 07: classical ML, subject-wise
def exp04(D: pd.DataFrame, boot: int = 2000, seed: int = 0) -> pd.DataFrame:  # quality-ok: called from results/bpfeat scripts 01-06
    from radarpipe.bpfeat import ml
    out_dir = OUT / "07_classical_ml"
    out_dir.mkdir(parents=True, exist_ok=True)
    RF = reading_features(D, readings_table())
    radar = [n for g in ("A", "B", "D") for n in F.GROUPS[g]]
    rng = np.random.default_rng(seed)
    rows, preds = [], []
    for test in RF.person.unique():
        tr, te = RF[RF.person != test], RF[RF.person == test]
        for tgt in ("sbp", "dbp"):
            y = tr[tgt].to_numpy(float)
            cand = {"training mean": np.full(len(te), y.mean()),
                    "HR only (ridge on f0)": ml.ridge(tr[["f0_hz"]].to_numpy(float), y, te[["f0_hz"]].to_numpy(float), 1.0)}
            for name, fn in ml.MODELS.items():
                cand[f"{name} (radar A+B+D)"] = fn(tr[radar].to_numpy(float), y, te[radar].to_numpy(float))
            for name, p in cand.items():
                e = np.abs(p - te[tgt].to_numpy(float))
                bs = [e[rng.integers(0, len(e), len(e))].mean() for _ in range(boot)]
                rows.append({"test_subject": test, "train_readings": len(tr), "test_readings": len(te), "target": tgt, "model": name,
                             "mae": float(e.mean()), "ci_low": float(np.percentile(bs, 2.5)), "ci_high": float(np.percentile(bs, 97.5))})
                preds += [{"test_subject": test, "reading": rd, "target": tgt, "model": name, "true": t, "pred": float(q)}
                          for rd, t, q in zip(te.reading, te[tgt], p)]
    T = pd.DataFrame(rows)
    T.to_csv(out_dir / "subject_wise.csv", index=False)
    pd.DataFrame(preds).to_csv(out_dir / "predictions.csv", index=False)
    return T
