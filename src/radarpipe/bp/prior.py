"""Population prior for a person's BP LEVEL from what is known without a cuff.

A radar pulse or chest signal tells how BP *changes*; it carries almost nothing about the absolute
level of a person the model has never seen (our WaveBP, leave-subjects-out: SBP MAE 16.8 vs 16.0
for "predict the mean"). The papers get the level from a cuff: a calibration reading (PolyPulse),
BP-category experts (WaveBP Type I) or demographics as extra inputs (Vysotskaya, airBP).

This module is the demographic route: ridge regression of SBP / DBP on age, sex, BMI and heart
rate (the radar measures the heart rate itself). Fitted on the Zenodo mmWave vital-signs dataset
(110 people, 22-76 y, one cuff reading each; record 16760684, CC BY 4.0). It is a PRIOR: its
leave-one-out error is stored in the model and must be shown with every value. A cuff reading,
when available, always replaces it.

Without a profile (a demo where nobody types their age) only the heart rate is left: the
`radar_only` sub-model. Measured on the same 110 people, nothing a radar can measure predicts the
systolic LEVEL of a stranger (heart rate, HRV, breathing rate, motion amplitudes: SBP MAE
13.2-13.9 vs 13.2 for the mean); the heart rate helps the diastolic level slightly (7.7 vs 7.9).
So that mode is the population average with a small heart-rate correction, and says so.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FEATURES = ("age", "male", "bmi", "hr_bpm")
TARGETS = ("sbp", "dbp")


@dataclass(frozen=True)
class Profile:
    """What the user tells us once: age (years), sex, height (cm), weight (kg)."""
    age: float
    male: bool
    height_cm: float
    weight_kg: float

    @property
    def bmi(self) -> float:
        return self.weight_kg / (self.height_cm / 100) ** 2

    @classmethod
    def parse(cls, text: str) -> "Profile":
        """'age,sex,height_cm,weight_kg', e.g. '30,m,170,65' (sex: m / f)."""
        age, sex, height, weight = (part.strip() for part in text.split(","))
        if sex.lower() not in ("m", "f", "male", "female"):
            raise ValueError("sex must be m or f")
        return cls(float(age), sex.lower().startswith("m"), float(height), float(weight))

    def features(self, hr_bpm: float | None) -> np.ndarray:
        return np.array([self.age, float(self.male), self.bmi, np.nan if hr_bpm is None else hr_bpm])


def _ridge(X: np.ndarray, y: np.ndarray, alpha: float):
    """Standardised ridge; returns (mean, sd, coef [f, t], intercept [t])."""
    mean, sd = X.mean(axis=0), X.std(axis=0) + 1e-9
    Z = (X - mean) / sd
    intercept = y.mean(axis=0)
    coef = np.linalg.solve(Z.T @ Z + alpha * np.eye(Z.shape[1]), Z.T @ (y - intercept))
    return mean, sd, coef, intercept


def _apply(mean, sd, coef, intercept, X: np.ndarray) -> np.ndarray:
    Z = (np.atleast_2d(X) - mean) / sd
    return np.where(np.isfinite(Z), Z, 0.0) @ coef + intercept      # a missing feature = its mean


def fit(X: np.ndarray, y: np.ndarray, alpha: float = 1.0, source: str = "", features=FEATURES) -> dict:
    """X [n, len(features)], y [n, 2] (SBP, DBP mmHg). The returned model carries its own
    leave-one-person-out error and the error of predicting the mean (what it must beat). With the
    full FEATURES it also holds `radar_only`, the same fit on the heart rate alone."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    n = len(y)
    loo, base = np.zeros_like(y), np.zeros_like(y)
    for i in range(n):
        keep = np.arange(n) != i
        loo[i] = _apply(*_ridge(X[keep], y[keep], alpha), X[i])[0]
        base[i] = y[keep].mean(axis=0)
    mean, sd, coef, intercept = _ridge(X, y, alpha)
    err = loo - y
    evaluation = {t: {"mae": float(np.abs(err[:, j]).mean()), "sd": float(err[:, j].std(ddof=1)),
                      "mean_predictor_mae": float(np.abs(base[:, j] - y[:, j]).mean()),
                      "r": float(np.corrcoef(loo[:, j], y[:, j])[0, 1])} for j, t in enumerate(TARGETS)}
    model = {"kind": "bp_prior", "features": list(features), "mean": mean.tolist(), "sd": sd.tolist(),
             "coef": coef.tolist(), "intercept": intercept.tolist(), "alpha": alpha, "people": n,
             "source": source, "leave_one_out": evaluation,
             "target_mean": y.mean(axis=0).tolist(), "target_sd": y.std(axis=0).tolist()}
    if tuple(features) == FEATURES:
        hr = FEATURES.index("hr_bpm")
        model["radar_only"] = fit(X[:, [hr]], y, alpha, source, features=("hr_bpm",))
    return model


def predict(model: dict, profile: Profile | None = None, hr_bpm: float | None = None) -> tuple[float, float]:
    """(SBP, DBP) level. With a profile: for this person; without: the population average, shifted
    by the heart rate. A missing heart rate counts as the population mean rate."""
    if profile is None:
        model, x = model["radar_only"], np.array([np.nan if hr_bpm is None else hr_bpm])
    else:
        x = profile.features(hr_bpm)
    out = _apply(np.array(model["mean"]), np.array(model["sd"]), np.array(model["coef"]),
                 np.array(model["intercept"]), x)[0]
    return float(out[0]), float(out[1])


def describe(model: dict, profile: Profile | None = None) -> str:
    if profile is None:
        e = model["radar_only"]["leave_one_out"]
        return (f"POPULATION AVERAGE of {model['people']} people, shifted by heart rate, not a personal "
                f"level: a person's own value is typically +-{e['sbp']['mae']:.0f} / +-{e['dbp']['mae']:.0f} "
                f"mmHg away (a radar alone cannot tell the level; give --cuff or --profile)")
    e = model["leave_one_out"]
    return (f"level from a population prior (age, sex, BMI, heart rate; {model['people']} people): "
            f"typical error +-{e['sbp']['mae']:.0f} / +-{e['dbp']['mae']:.0f} mmHg, "
            f"vs +-{e['sbp']['mean_predictor_mae']:.0f} / +-{e['dbp']['mean_predictor_mae']:.0f} for one average value")
