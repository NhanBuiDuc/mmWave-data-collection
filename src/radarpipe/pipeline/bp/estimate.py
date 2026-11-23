"""Shared last stage: BP from the model's registered estimator + a site-suitability check."""
from __future__ import annotations

import numpy as np

from radarpipe.bp import estimators
from radarpipe.pipeline.bp import registry
from radarpipe.pipeline.stage import Stage
from radarpipe.viz import bp_plots as plots


def site_mismatch(ctx) -> str | None:
    """Warning when the radar sees another body site than the algorithm's papers measured."""
    return registry.site_mismatch(ctx.get("algorithm"), ctx.get("site_types", {}).get("target"))


def _estimate(ctx) -> dict:
    """bp: {sbp, dbp, label[, warning]} from the model's registered estimator, or None."""
    out = estimators.estimate(ctx["params"].get("bp_model"), ctx)
    warning = site_mismatch(ctx)
    if warning and out.get("bp"):
        out["bp"]["warning"] = warning
    return {**out, "site_warning": warning}


def _estimate_summary(ctx) -> dict:
    out = {"features": {k: (round(v, 5) if np.isfinite(v) else None) for k, v in ctx.get("bp_features", {}).items()}}
    if "bp_inputs" in ctx:
        out["network_inputs"] = list(np.shape(ctx["bp_inputs"]))
    out["bp"] = ctx["bp"] if ctx["bp"] else "no model: record cuff readings and run bp-fit"
    if ctx.get("site_warning"):
        out["site_warning"] = ctx["site_warning"]
    return out


ESTIMATE = Stage("estimate", "BP estimate (only with a model)", _estimate, plots.estimate, _estimate_summary)
