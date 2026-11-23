"""BP models as data + pure functions: fit -> JSON-able dict, predict(dict, X) -> BP.

Two families, both calibrated per subject (the reviews found uncalibrated radar models do not
hold up on unseen people, see README):

* Feature regression (any feature vector, including physics transforms of PTT such as 1/PTT^2
  or ln PTT). Slopes are learned from *within-subject* changes of other subjects (ridge on
  subject-centred data), the intercept comes from the new subject's calibration cuff readings.
  With several calibration readings the slopes can also be refined per subject, shrunk
  towards the population slopes.
* One-point physics model of Poon & Zhang (MAP-based Moens-Korteweg + Bramwell-Hill): needs
  one cuff reading and its PTT, no training at all.

Baselines required by the ISO-81060 review: B0 carry the calibration value forward, B1 the
training mean, B2 calibration + k * delta HR.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

EPS = 1e-12

# Physics transforms of a transit time (ISO review Table 1: models 1, 2, 3, 5).
TRANSFORMS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "identity": lambda x: x,
    "inverse": lambda x: 1.0 / x,
    "inverse_square": lambda x: 1.0 / x ** 2,
    "log": np.log,
}


def design(X: np.ndarray, transforms: list[str]) -> np.ndarray:
    """Apply one named transform per feature column."""
    X = np.atleast_2d(np.asarray(X, dtype=float))
    return np.column_stack([TRANSFORMS[t](X[:, j]) for j, t in enumerate(transforms)])


def _centre_by_subject(A: np.ndarray, subjects: np.ndarray) -> np.ndarray:
    out = np.empty_like(A, dtype=float)
    for s in np.unique(subjects):
        m = subjects == s
        out[m] = A[m] - A[m].mean(axis=0)
    return out


def fit_population(X: np.ndarray, y: np.ndarray, subjects: np.ndarray, feature_names: list[str],
                   transforms: list[str] | None = None, alpha: float = 1.0) -> dict:
    """Ridge on within-subject deviations: learns how BP *changes* with the features.

    X [n, f] raw features, y [n] BP, subjects [n]. Rows with NaN are dropped. Standardisation
    uses the within-subject spread so alpha is comparable between features.
    """
    transforms = transforms or ["identity"] * len(feature_names)
    A = design(X, transforms)
    ok = np.all(np.isfinite(A), axis=1) & np.isfinite(y)
    A, y, subjects = A[ok], np.asarray(y, float)[ok], np.asarray(subjects)[ok]
    Ac, yc = _centre_by_subject(A, subjects), _centre_by_subject(y[:, None], subjects)[:, 0]
    scale = Ac.std(axis=0) + EPS
    Z = Ac / scale
    coef = np.linalg.solve(Z.T @ Z + alpha * np.eye(Z.shape[1]), Z.T @ yc) / scale
    return {"kind": "regression", "features": list(feature_names), "transforms": list(transforms),
            "coef": coef.tolist(), "alpha": alpha, "n_rows": int(len(y)),
            "n_subjects": int(len(np.unique(subjects)))}


def calibrate(model: dict, X_cal: np.ndarray, y_cal: np.ndarray, refine_slopes: bool = False,
              prior_strength: float = 5.0) -> dict:
    """Per-subject model: intercept from calibration readings; optionally slopes refined with a
    ridge penalty towards the population slopes (only meaningful when the calibration readings
    span a BP change)."""
    A = design(X_cal, model["transforms"])
    y_cal = np.asarray(y_cal, float)
    ok = np.all(np.isfinite(A), axis=1) & np.isfinite(y_cal)
    A, y_cal = A[ok], y_cal[ok]
    if not len(y_cal):
        raise ValueError("no usable calibration reading (features missing)")
    coef = np.asarray(model["coef"], float)
    if refine_slopes and len(y_cal) >= 2:
        Ac, yc = A - A.mean(axis=0), y_cal - y_cal.mean()
        scale = np.abs(coef) + EPS
        lam = prior_strength * np.diag(1 / scale ** 2) * (np.var(yc) + EPS)
        coef = np.linalg.solve(Ac.T @ Ac + lam, Ac.T @ yc + lam @ coef)
    intercept = float(np.mean(y_cal - A @ coef))
    return {**model, "coef": coef.tolist(), "intercept": intercept, "n_calibration": int(len(y_cal)),
            "calibration_mean_bp": float(y_cal.mean())}


def predict(model: dict, X: np.ndarray) -> np.ndarray:
    """BP for rows of raw features (NaN where a feature is missing)."""
    if "intercept" not in model:
        raise ValueError("model is not calibrated for this subject: run calibrate() first")
    return design(X, model["transforms"]) @ np.asarray(model["coef"], float) + model["intercept"]


# ------------------------------------------------------------------ one-point physics model
def poon_zhang(ptt: np.ndarray, ptt0: float, sbp0: float, dbp0: float,
               gamma_per_mmhg: float = 0.017) -> tuple[np.ndarray, np.ndarray]:
    """ISO review model 14 (Poon & Zhang): one calibration point (SBP0, DBP0, PTT0).

    MAP follows the Moens-Korteweg log law with vessel coefficient gamma (A = 2/gamma), pulse
    pressure scales with (PTT0/PTT)^2 (Bramwell-Hill). Returns (SBP, DBP).
    """
    ratio = ptt0 / np.asarray(ptt, float)
    dbp = sbp0 / 3 + 2 * dbp0 / 3 + (2 / gamma_per_mmhg) * np.log(ratio) - (sbp0 - dbp0) / 3 * ratio ** 2
    return dbp + (sbp0 - dbp0) * ratio ** 2, dbp


# ------------------------------------------------------------------ baselines
def baseline_carry_forward(y_cal: np.ndarray, n_test: int) -> np.ndarray:
    """B0: every test reading = mean of the subject's calibration readings."""
    return np.full(n_test, float(np.mean(y_cal)))


def baseline_population_mean(y_train: np.ndarray, n_test: int) -> np.ndarray:
    """B1: every test reading = mean BP of the training subjects (no calibration)."""
    return np.full(n_test, float(np.mean(y_train)))


def baseline_heart_rate(hr_train: np.ndarray, y_train: np.ndarray, subjects_train: np.ndarray,
                        hr_cal: np.ndarray, y_cal: np.ndarray, hr_test: np.ndarray) -> np.ndarray:
    """B2: calibration value + k * (HR - HR_cal), k from within-subject changes of others."""
    m = fit_population(np.asarray(hr_train)[:, None], y_train, subjects_train, ["hr"], alpha=1e-3)
    return predict(calibrate(m, np.asarray(hr_cal)[:, None], y_cal), np.asarray(hr_test)[:, None])
