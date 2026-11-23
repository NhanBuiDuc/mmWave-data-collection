"""Session table -> features -> subject-calibrated models -> evaluation.

The session table (CSV) pairs each radar recording with the cuff reading taken during it:

    recording,subject,sbp,dbp,role,condition
    recordings/20261001_101500,S01,118,76,cal,rest
    recordings/20261001_102000,S01,131,83,test,handgrip

role = cal (used only to calibrate that subject) or test (never used for fitting that subject).
Evaluation is leave-one-subject-out: population slopes / networks come from the other
subjects, the held-out subject contributes only its calibration readings (review guidance:
no subject leakage, calibration strictly separate from test, always report baselines).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Callable

import numpy as np

from radarpipe.bp import evaluate as ev
from radarpipe.bp import models

TARGETS = ("sbp", "dbp")


def read_sessions(path: Path) -> list[dict]:
    path = Path(path)
    rows = []
    with path.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            rec = Path(row["recording"])
            if not rec.is_absolute() and not rec.exists():
                rec = path.parent / rec
            rows.append({**row, "recording": rec, "sbp": float(row["sbp"]), "dbp": float(row["dbp"]),
                         "role": row.get("role", "test").strip().lower() or "test"})
    return rows


# ------------------------------------------------------------------ feature extraction (cached)
def extract(rows: list[dict], algorithm: str, cache_root: Path, params: dict | None = None,
            log: Callable[[str], None] = print, figures: bool = False) -> list[dict]:
    """Run the algorithm's pipeline once per recording; cache features.json + inputs.npy under
    cache_root/<recording>/<algorithm>[-<params hash>]/. Returns rows with 'features' and
    'inputs' added.

    The cache folder name carries a hash of non-default `params`, so changed parameters never
    reuse old features. features.json is written LAST (after inputs.npy, via a temporary name):
    its presence means the entry is complete, an interrupted run leaves nothing half-valid."""
    import hashlib
    from radarpipe.io.recording import Recording
    from radarpipe.pipeline.bp import initial_context, ALGORITHMS
    from radarpipe.pipeline.stage import run_pipeline

    tag = algorithm
    if params:
        tag += "-" + hashlib.sha1(json.dumps(params, sort_keys=True, default=str).encode()).hexdigest()[:8]
    out = []
    for row in rows:
        folder = Path(cache_root) / Path(row["recording"]).name / tag
        feat_file, input_file = folder / "features.json", folder / "inputs.npy"
        if not feat_file.exists():
            rec = Recording.load(row["recording"])
            log(f"{rec.path.name}: {algorithm}")
            ctx = run_pipeline(ALGORITHMS[algorithm].stages, initial_context(rec, algorithm, params),
                               folder if figures else None, log=lambda _: None)
            folder.mkdir(parents=True, exist_ok=True)
            if "bp_inputs" in ctx:
                np.save(input_file, ctx["bp_inputs"])
            pending = feat_file.with_suffix(".json.tmp")
            pending.write_text(json.dumps(ctx.get("bp_features", {}), default=float), encoding="utf-8")
            pending.replace(feat_file)
        feats = json.loads(feat_file.read_text(encoding="utf-8"))
        feats = {k: (np.nan if v is None else float(v)) for k, v in feats.items()}
        out.append({**row, "features": feats, "inputs": np.load(input_file) if input_file.exists() else None})
    return out


def _matrix(rows: list[dict], names: list[str]) -> np.ndarray:
    return np.array([[r["features"].get(n, np.nan) for n in names] for r in rows], dtype=float).reshape(len(rows), len(names))


def _column(rows: list[dict], key: str) -> np.ndarray:
    return np.array([r[key] for r in rows])


# ------------------------------------------------------------------ regression algorithms
def fit_subject(rows: list[dict], subject: str, features: list[str], transforms: list[str],
                alpha: float = 1.0, refine_slopes: bool = False) -> dict:
    """{kind, sbp, dbp} calibrated for `subject`: slopes from the other subjects (all their
    readings), intercept from this subject's calibration readings only."""
    others = [r for r in rows if r["subject"] != subject]
    cal = [r for r in rows if r["subject"] == subject and r["role"] == "cal"]
    if not cal:
        raise ValueError(f"subject {subject} has no calibration (role=cal) reading")
    source = others if len({r["subject"] for r in others}) >= 1 and len(others) >= 3 else cal
    model = {"kind": "regression", "subject": subject, "slopes_from": "other subjects" if source is others else "own calibration"}
    for target in TARGETS:
        pop = models.fit_population(_matrix(source, features), _column(source, target), _column(source, "subject"),
                                    features, transforms, alpha)
        model[target] = models.calibrate(pop, _matrix(cal, features), _column(cal, target), refine_slopes)
    return model


def _loso_regression(rows, features, transforms, alpha, refine_slopes):
    pred = {t: np.full(len(rows), np.nan) for t in TARGETS}
    for s in sorted({r["subject"] for r in rows}):
        test_idx = [i for i, r in enumerate(rows) if r["subject"] == s and r["role"] == "test"]
        if not test_idx or not any(r["subject"] == s and r["role"] == "cal" for r in rows):
            continue
        try:
            model = fit_subject(rows, s, features, transforms, alpha, refine_slopes)
        except ValueError:
            continue
        X = _matrix([rows[i] for i in test_idx], features)
        for t in TARGETS:
            pred[t][test_idx] = models.predict(model[t], X)
    return pred


def _loso_poon_zhang(rows):
    """One-point physics model: calibration point = mean cal PTT and cuff of the subject."""
    pred = {t: np.full(len(rows), np.nan) for t in TARGETS}
    for s in {r["subject"] for r in rows}:
        cal = [r for r in rows if r["subject"] == s and r["role"] == "cal"]
        ptt0 = np.nanmean([r["features"].get("ptt_s", np.nan) for r in cal]) if cal else np.nan
        if not np.isfinite(ptt0):
            continue
        idx = [i for i, r in enumerate(rows) if r["subject"] == s and r["role"] == "test"]
        ptt = np.array([rows[i]["features"].get("ptt_s", np.nan) for i in idx])
        sbp, dbp = models.poon_zhang(ptt, ptt0, np.mean([r["sbp"] for r in cal]), np.mean([r["dbp"] for r in cal]))
        pred["sbp"][idx], pred["dbp"][idx] = sbp, dbp
    return pred


# ------------------------------------------------------------------ network algorithms
def _samples(rows):
    xs, ys, owner = [], [], []
    for i, r in enumerate(rows):
        if r["inputs"] is not None and len(r["inputs"]):
            xs.append(r["inputs"])
            ys.append(np.tile(np.array([r["sbp"], r["dbp"]], dtype=np.float32), (len(r["inputs"]), 1)))
            owner += [i] * len(r["inputs"])
    if not xs:
        return None, None, None
    return np.concatenate(xs), np.concatenate(ys), np.array(owner)


def train_net(rows: list[dict], arch: str, config=None, log=print) -> dict:
    from radarpipe.bp import nets
    x, y, _ = _samples(rows)
    if x is None:
        raise ValueError("no network inputs (no beats/windows passed the quality checks)")
    if arch == "dualstage":
        y = np.repeat(y[:, None, :], x.shape[1], axis=1)
    return nets.train(arch, x, y, config or nets.TrainConfig(), log=log)


def recording_estimates(bundle: dict, rows: list[dict]) -> np.ndarray:
    """[n_rows, 2] median network output over each recording's samples (NaN if none)."""
    from radarpipe.bp import nets
    out = np.full((len(rows), 2), np.nan)
    for i, r in enumerate(rows):
        if r["inputs"] is not None and len(r["inputs"]):
            out[i] = np.median(nets.predict(bundle, r["inputs"]).reshape(-1, 2), axis=0)
    return out


def _loso_net(rows, arch, config, log):
    raw = {t: np.full(len(rows), np.nan) for t in TARGETS}
    cal_pred = {t: np.full(len(rows), np.nan) for t in TARGETS}
    for s in sorted({r["subject"] for r in rows}):
        idx = [i for i, r in enumerate(rows) if r["subject"] == s]
        others = [r for r in rows if r["subject"] != s]
        if not others:
            continue
        log(f"  LOSO {s}: training {arch} on {len({r['subject'] for r in others})} other subjects")
        try:
            bundle = train_net(others, arch, config, log=None)
        except ValueError:
            continue
        est = recording_estimates(bundle, [rows[i] for i in idx])
        cal = [k for k, i in enumerate(idx) if rows[i]["role"] == "cal" and np.all(np.isfinite(est[k]))]
        for j, t in enumerate(TARGETS):
            for k, i in enumerate(idx):
                if rows[i]["role"] == "test":
                    raw[t][i] = est[k, j]
            if cal:
                offset = np.mean([rows[idx[k]][t] - est[k, j] for k in cal])
                for k, i in enumerate(idx):
                    if rows[i]["role"] == "test":
                        cal_pred[t][i] = est[k, j] + offset
    return raw, cal_pred


# ------------------------------------------------------------------ evaluation
def baselines(rows: list[dict]) -> dict[str, dict[str, np.ndarray]]:
    out = {name: {t: np.full(len(rows), np.nan) for t in TARGETS}
           for name in ("B0 carry calibration", "B1 population mean", "B2 calibration + HR")}
    hr = np.array([r["features"].get("hr_bpm", np.nan) for r in rows])
    subjects = _column(rows, "subject")
    for s in set(subjects):
        cal = [i for i, r in enumerate(rows) if r["subject"] == s and r["role"] == "cal"]
        test = [i for i, r in enumerate(rows) if r["subject"] == s and r["role"] == "test"]
        others = [i for i, r in enumerate(rows) if r["subject"] != s]
        if not test:
            continue
        for t in TARGETS:
            y = _column(rows, t)
            if cal:
                out["B0 carry calibration"][t][test] = models.baseline_carry_forward(y[cal], len(test))
            if others:
                out["B1 population mean"][t][test] = models.baseline_population_mean(y[others], len(test))
            ok = [i for i in others if np.isfinite(hr[i])]
            cal_ok = [i for i in cal if np.isfinite(hr[i])]
            if len(ok) >= 3 and cal_ok:
                out["B2 calibration + HR"][t][test] = models.baseline_heart_rate(
                    hr[ok], y[ok], subjects[ok], hr[cal_ok], y[cal_ok], hr[test])
    return out


def _calibration_means(rows: list[dict], target: str) -> np.ndarray:
    """Per reading: mean of its subject's calibration readings (NaN if the subject has none)."""
    y = _column(rows, target)
    out = np.full(len(rows), np.nan)
    for s in {r["subject"] for r in rows}:
        cal = [i for i, r in enumerate(rows) if r["subject"] == s and r["role"] == "cal"]
        if cal:
            out[[i for i, r in enumerate(rows) if r["subject"] == s]] = np.nanmean(y[cal])
    return out


def evaluate(rows: list[dict], algorithm: str, features: list[str] | None = None,
             transforms: list[str] | None = None, alpha: float = 1.0, refine_slopes: bool = False,
             net_config=None, log=print) -> tuple[dict, dict]:
    """Leave-one-subject-out evaluation on role=test rows. Returns (report, predictions)."""
    from radarpipe.pipeline.bp import ALGORITHMS
    alg = ALGORITHMS[algorithm]
    predictions: dict[str, dict[str, np.ndarray]] = {}
    if alg.kind == "regression":
        features = list(features or alg.features)
        transforms = list(transforms or alg.transforms)
        label = " + ".join(f"{t}({f})" if t != "identity" else f for f, t in zip(features, transforms))
        predictions[f"{algorithm}: {label}"] = _loso_regression(rows, features, transforms, alpha, refine_slopes)
        if algorithm == "bp-ptt":
            predictions["bp-ptt: Poon-Zhang 1-point"] = _loso_poon_zhang(rows)
    elif alg.arch == "wavebp":
        raise NotImplementedError("WaveBP trains on continuous BP waveforms, not cuff readings: "
                                  "use scripts/train_wavebp.py (Erlangen dataset)")
    else:
        raw, calibrated = _loso_net(rows, alg.arch, net_config, log)
        predictions[f"{algorithm}: net + calibration offset"] = calibrated
        predictions[f"{algorithm}: net, uncalibrated"] = raw
    predictions.update(baselines(rows))

    test = np.array([r["role"] == "test" for r in rows])
    subjects = _column(rows, "subject")[test]
    reference = {t: _column(rows, t)[test] for t in TARGETS}
    report = {"algorithm": algorithm, "papers": alg.papers, "subjects": int(len(set(subjects))),
              "test_pairs": int(test.sum()), "methods": {}}
    b0 = predictions["B0 carry calibration"]
    calibration = {t: _calibration_means(rows, t)[test] for t in TARGETS}
    for name, pred in predictions.items():
        entry = {t: ev.metrics(pred[t][test], reference[t], subjects, t, calibration[t]) for t in TARGETS}
        for t in TARGETS:
            if "mae" in entry[t]:
                entry[t]["skill_vs_B0"] = ev.skill(pred[t][test], b0[t][test], reference[t])
        report["methods"][name] = entry
    report["note"] = ("Feasibility metrics only: ISO 81060-2 needs >= 85 subjects and a controlled BP "
                      "distribution. A method is informative only if it beats B0 and B2 on test readings "
                      "taken after BP changes or on later days.")
    return report, {name: {t: p[t][test] for t in TARGETS} for name, p in predictions.items()} | {"reference": reference}
