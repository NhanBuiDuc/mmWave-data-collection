"""Fit the BP level prior (age, sex, BMI, heart rate -> SBP / DBP) on the Zenodo vital-signs dataset.

    python scripts/train_bp_prior.py --data D:/mmwave_blood_pressure/datasets/zenodo_vitals

Needs only ParticipantsInfo.xlsx of Zenodo record 16760684 (CC BY 4.0). Writes
models/bp_prior_zenodo.json with the leave-one-person-out error next to the coefficients.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from radarpipe.bp import datasets, prior                        # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="folder with ParticipantsInfo.xlsx")
    ap.add_argument("--out", type=Path, default=Path("models/bp_prior_zenodo.json"))
    ap.add_argument("--alpha", type=float, default=1.0)
    args = ap.parse_args()
    people = datasets.zenodo_participants(args.data / "ParticipantsInfo.xlsx")
    X = np.array([[p["age"], p["male"], p["bmi"], p["hr_bpm"]] for p in people])
    y = np.array([[p["sbp"], p["dbp"]] for p in people])
    model = prior.fit(X, y, args.alpha, source="Zenodo 16760684 (110 people, cuff BP before the radar tests)")
    print(f"{len(people)} people, SBP {y[:, 0].mean():.1f} +- {y[:, 0].std():.1f}, DBP {y[:, 1].mean():.1f} +- {y[:, 1].std():.1f}")
    for t, e in model["leave_one_out"].items():
        print(f"  {t.upper()}: leave-one-out MAE {e['mae']:.1f} (predict the mean: {e['mean_predictor_mae']:.1f}), r {e['r']:+.2f}")
    for t, e in model["radar_only"]["leave_one_out"].items():
        print(f"  {t.upper()} without a profile (heart rate only): MAE {e['mae']:.1f} (mean: {e['mean_predictor_mae']:.1f})")
    for name, c in zip(model["features"], model["coef"]):
        print(f"  {name:<7} per SD: SBP {c[0]:+.1f}, DBP {c[1]:+.1f} mmHg")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(model, indent=2), encoding="utf-8")
    print(f"saved {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
