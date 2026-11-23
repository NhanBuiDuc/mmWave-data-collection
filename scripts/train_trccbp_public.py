"""Train the TRCCBP network on the public TRCCBP dataset (31 subjects, UWB radar, cuff labels)
and measure how well it predicts BP of people it has never seen.

    python scripts/train_trccbp_public.py --data D:/MMWAVE/demo_source_code/TRCCBP/data

Data: dataset_28.mat / dataset_3.mat, `signals` [beats, 30] single-beat pulse waves at 20 Hz,
`label` [beats, 4] = (subject, scenario, SBP, DBP), one cuff reading per 30 s record. The
repository has no licence: use locally for research only, do not redistribute the weights.

Evaluation: grouped K-fold by subject on the 28 subjects + the 3 held-out subjects. The only
fair comparison is B1 = "predict the training mean": a network that does not beat it has
learned nothing about the individual.

Beats are scaled per subject (99th percentile of |x|) because the radars differ: absolute
amplitude says more about the distance and radar gain than about blood pressure (ours).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import scipy.io as sio
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from radarpipe.bp import nets                                   # noqa: E402
from radarpipe.bp import evaluate as ev                         # noqa: E402


def load(folder: Path, name: str):
    m = sio.loadmat(folder / f"dataset_{name}.mat")
    lab = m["label"]
    subjects = np.array([f"{name}:{np.asarray(r[0]).ravel()[0]}" for r in lab])
    y = np.array([[float(np.asarray(r[2]).ravel()[0]), float(np.asarray(r[3]).ravel()[0])] for r in lab])
    scenario = np.array([str(np.asarray(r[1]).ravel()[0]) for r in lab])
    return m["signals"].astype(np.float32), y, subjects, scenario


def scale_per_subject(x: np.ndarray, subjects: np.ndarray) -> np.ndarray:
    out = np.empty_like(x)
    for s in np.unique(subjects):
        m = subjects == s
        out[m] = x[m] / (np.percentile(np.abs(x[m]), 99) + 1e-9)
    return out


def per_record(pred: np.ndarray, y: np.ndarray, subjects: np.ndarray, scenario: np.ndarray):
    """Beats of one subject with the same cuff reading form one record: median prediction."""
    keys = [f"{s}|{c}|{a:.0f}/{b:.0f}" for s, c, (a, b) in zip(subjects, scenario, y)]
    uniq = sorted(set(keys))
    idx = {k: i for i, k in enumerate(uniq)}
    k = np.array([idx[x] for x in keys])
    P = np.array([np.median(pred[k == i], axis=0) for i in range(len(uniq))])
    Y = np.array([y[k == i][0] for i in range(len(uniq))])
    S = np.array([subjects[k == i][0] for i in range(len(uniq))])
    return P, Y, S


def summarise(tag, P, Y, S, B1):
    out = {}
    for j, t in enumerate(("sbp", "dbp")):
        m = ev.metrics(P[:, j], Y[:, j], S, t)
        b = np.abs(B1[:, j] - Y[:, j]).mean()
        out[t] = {"mae": m["mae"], "me": m["me"], "sd": m["sd"], "r": m["r"], "b1_mae": float(b),
                  "skill_vs_B1": ev.skill(P[:, j], B1[:, j], Y[:, j]), "sd_ratio": m["sd_ratio"]}
        print(f"{tag:<28} {t.upper()}: MAE {m['mae']:5.1f}  ME {m['me']:+5.1f} ± {m['sd']:4.1f}  "
              f"(predict-the-mean B1: MAE {b:5.1f})  skill {out[t]['skill_vs_B1']:+.2f}  "
              f"SD(pred)/SD(true) {m['sd_ratio']:.2f}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("D:/MMWAVE/demo_source_code/TRCCBP/data"))
    ap.add_argument("--folds", type=int, default=7)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--out", type=Path, default=Path("models/trccbp_public.pt"))
    args = ap.parse_args()

    x28, y28, s28, c28 = load(args.data, "28")
    x3, y3, s3, c3 = load(args.data, "3")
    x28, x3 = scale_per_subject(x28, s28)[:, None, :], scale_per_subject(x3, s3)[:, None, :]
    cfg = nets.TrainConfig(epochs=args.epochs, lr=1e-3, batch=256, weight_decay=1e-4)
    print(f"{len(np.unique(s28))} + {len(np.unique(s3))} subjects, {len(x28)} + {len(x3)} beats; "
          f"SBP {y28[:, 0].mean():.0f} ± {y28[:, 0].std():.0f}, DBP {y28[:, 1].mean():.0f} ± {y28[:, 1].std():.0f}")

    # grouped K-fold by subject on the 28 subjects
    subjects = np.unique(s28)
    rng = np.random.default_rng(0)
    folds = np.array_split(rng.permutation(subjects), args.folds)
    pred = np.zeros_like(y28)
    b1 = np.zeros_like(y28)
    t0 = time.time()
    for i, test_subjects in enumerate(folds):
        test = np.isin(s28, test_subjects)
        bundle = nets.train("trccbp", x28[~test], y28[~test], cfg, log=None)
        pred[test] = nets.predict(bundle, x28[test])
        b1[test] = y28[~test].mean(axis=0)
        print(f"  fold {i + 1}/{args.folds}: {len(test_subjects)} unseen subjects ({time.time() - t0:.0f} s)")
    P, Y, S = per_record(pred, y28, s28, c28)
    B1, _, _ = per_record(b1, y28, s28, c28)
    report = {"cv_unseen_subjects": summarise("28 subjects, unseen (CV)", P, Y, S, B1)}

    # final model on the 28, tested on the 3 held-out subjects, then trained on all 31
    bundle = nets.train("trccbp", x28, y28, cfg, log=None)
    P3, Y3, S3 = per_record(nets.predict(bundle, x3), y3, s3, c3)
    report["heldout_3_subjects"] = summarise("3 held-out subjects", P3, Y3, S3, np.tile(y28.mean(0), (len(Y3), 1)))
    final = nets.train("trccbp", np.concatenate([x28, x3]), np.concatenate([y28, y3]), cfg, log=None)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"kind": "net", "subject": None, "population_model": True, "bundle": final,
                "offset": {"sbp": 0.0, "dbp": 0.0}, "input_scaling": "per-recording 99th percentile",
                "trained_on": "TRCCBP public dataset (31 subjects, UWB 7.3 GHz, 20 Hz, cuff)",
                "evaluation": report}, args.out)
    (args.out.with_suffix(".json")).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved population model to {args.out} (uncalibrated: see evaluation before trusting it)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
