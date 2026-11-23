"""Turn a training checkpoint of scripts/train_wavebp.py into a usable, evaluated model file.

    python scripts/export_wavebp_checkpoint.py --run-dir models/wavebp_run_100 --fold 1 \
        --out models/wavebp_erlangen_e48.pt

A fold checkpoint holds the weights after its last finished epoch, trained on every subject
except the fold's test subjects. The script copies it (the training run may keep writing),
rebuilds the training mean it needs, scores it on the fold's unseen subjects exactly like the
training script does, and writes a model file whose label carries that measured error. The run's
own settings (run.json) are used, so the windows match the training.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from radarpipe.bp import datasets, wavebp                       # noqa: E402
import train_wavebp as tw                                       # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--fold", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    settings = json.loads((args.run_dir / "run.json").read_text(encoding="utf-8"))
    test_subjects = settings["folds"][args.fold - 1]
    with tempfile.TemporaryDirectory() as tmp:                   # a consistent copy of a file still being written
        copy = Path(tmp) / "checkpoint.ckpt"
        shutil.copy2(args.run_dir / f"fold{args.fold}.ckpt", copy)
        ck = torch.load(copy, weights_only=True, map_location="cpu")
    epoch, total = ck["epoch"], ck["signature"]["config"]["epochs"]
    print(f"checkpoint: epoch {epoch} of {total}, trained without {len(test_subjects)} held-out subjects")

    records = datasets.erlangen(Path(settings["data"]), log=lambda _: None)
    xtr = tw.build(records, settings["train_step"])
    xte = tw.build(records, wavebp.WINDOW)
    train = ~np.isin(xtr[2], test_subjects)
    if int(train.sum()) != ck["signature"]["n"]:
        raise SystemExit(f"the data give {int(train.sum())} training windows, the checkpoint was made with "
                         f"{ck['signature']['n']}: not the same data or settings")
    bundle = {"arch": "wavebp", "kwargs": {"n_bins": int(xtr[0].shape[2]), **settings["model"]},
              "state": {k: v.detach().cpu() for k, v in ck["model"].items()}, "target_mean": float(xtr[1][train].mean())}
    mean_bp = np.array([xtr[4][train].mean(), xtr[5][train].mean()])
    pred, ref, subjects = tw.evaluate_fold(bundle, test_subjects, xte, settings["cal"], mean_bp)
    report = tw.report_of(pred, ref, subjects, tw.DATASET, len(test_subjects))
    report.update({"epoch": epoch, "epochs_planned": total, "held_out_subjects": test_subjects,
                   "training_subjects": int(len(set(xtr[2][train]))),
                   "note": "one fold: trained on the other subjects only, evaluated on the held-out ones"})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"kind": "wavebp", "population_model": True, "bundle": bundle, "evaluation": report,
                "trained_on": report["dataset"]}, args.out)
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    print(f"saved {args.out} (epoch {epoch})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
