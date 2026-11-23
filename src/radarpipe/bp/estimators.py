"""BP estimators: one strategy per model kind, looked up in a registry.

A model is a dict saved by bp-fit / the training scripts, with at least {"kind": ...}. The
pipeline's ESTIMATE stage and the live engine both call `estimate(model, ctx)`; adding a new
kind of model means writing one function decorated with `@estimator("kind")`, nothing else.

Every estimate carries a `label` saying how far to trust it: subject-calibrated, or a
population model with its measured error on people it never saw.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np

EstimateFn = Callable[[dict, dict], dict]
_REGISTRY: dict[str, EstimateFn] = {}
NO_OFFSET = {"sbp": 0.0, "dbp": 0.0}


def estimator(kind: str) -> Callable[[EstimateFn], EstimateFn]:
    """Register `fn(model, ctx) -> {"bp": {sbp, dbp} | None, ...extra context keys}`."""
    def register(fn: EstimateFn) -> EstimateFn:
        _REGISTRY[kind] = fn
        return fn
    return register


def load_model(path: Path | None) -> dict | None:
    """.json (regression models) or a torch file (networks); None passes through."""
    if path is None:
        return None
    path = Path(path)
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    import torch
    # weights_only: tensors and plain containers only, so a model file cannot carry code to run
    # (cybersecurity control; a file that needs more is refused with torch's explanation)
    return torch.load(path, weights_only=True)


def model_label(model: dict) -> str:
    if not model.get("population_model"):
        return f"subject-calibrated ({model.get('subject', '?')})"
    evaluation = model.get("evaluation", {})
    cv = evaluation.get("cv_unseen_subjects") or evaluation.get("methods", {}).get("WaveBP uncalibrated", {})
    b1 = evaluation.get("methods", {}).get("B1 population mean", {})
    parts = []
    for t in ("sbp", "dbp"):
        if t in cv and "mae" in cv[t]:
            base = cv[t].get("b1_mae", b1.get(t, {}).get("mae", float("nan")))
            parts.append(f"{t.upper()} MAE {cv[t]['mae']:.0f} vs {base:.0f} for 'predict the mean'")
    return "POPULATION model, NOT calibrated to this person" + (f"; on unseen people: {', '.join(parts)}" if parts else "")


def estimate(model: dict | None, ctx: dict) -> dict:
    """Dispatch to the estimator of model["kind"]; {"bp": None} without a model."""
    if not model:
        return {"bp": None}
    try:
        fn = _REGISTRY[model["kind"]]
    except KeyError:
        raise ValueError(f"unknown model kind {model['kind']!r}; known: {sorted(_REGISTRY)}") from None
    out = fn(model, ctx)
    if out.get("bp"):
        out["bp"]["label"] = model_label(model)
    return out


def _with_offset(sbp: float, dbp: float, model: dict) -> dict:
    offset = model.get("offset", NO_OFFSET)
    return {"sbp": float(sbp + offset["sbp"]), "dbp": float(dbp + offset["dbp"])}


# ------------------------------------------------------------------ strategies
@estimator("regression")
def _regression(model: dict, ctx: dict) -> dict:
    from radarpipe.bp.models import predict
    feats = ctx["bp_features"]
    bp = {t: float(predict(model[t], np.array([[feats.get(k, np.nan) for k in model[t]["features"]]]))[0])
          for t in ("sbp", "dbp")}
    return {"bp": bp}


@estimator("net")
def _net(model: dict, ctx: dict) -> dict:
    from radarpipe.bp import nets
    inputs = ctx["bp_inputs"]
    if not len(inputs):
        return {"bp": None}
    sbp, dbp = np.median(nets.predict(model["bundle"], inputs).reshape(-1, 2), axis=0)
    return {"bp": _with_offset(sbp, dbp, model)}


@estimator("wavebp")
def _wavebp(model: dict, ctx: dict) -> dict:
    from radarpipe.bp import wavebp
    inputs = ctx["bp_inputs"]
    if not len(inputs):
        return {"bp": None}
    waves = wavebp.predict(model["bundle"], inputs, category=model.get("category"))
    sbp, dbp = np.median([wavebp.bp_from_waveform(w) for w in waves], axis=0)
    return {"bp": _with_offset(sbp, dbp, model),
            "bp_waveforms": waves + model.get("offset", NO_OFFSET)["dbp"]}
