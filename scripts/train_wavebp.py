"""Train and evaluate WaveBP (mmFormer) on the public Erlangen radar + continuous-BP dataset.

    python scripts/train_wavebp.py --data D:/mmwave_blood_pressure/datasets/erlangen_phase1/extracted

Resume: everything lives in --run-dir (default models/wavebp_run):
    run.json         the run's settings; a restart with different settings is refused (--fresh wipes)
    fold<i>.ckpt     training state after every epoch (weights, optimiser, LR schedule, RNG)
    fold<i>.npz      finished fold: its test predictions; the fold is skipped on restart
    final.ckpt       the final model trained on all subjects
Just run the same command again after an interruption; it continues where it stopped.

Evaluation is grouped K-fold by subject (people never seen in training). For every 8.2 s window
the predicted waveform gives SBP / DBP (median of beat maxima / minima). Compared:
  * WaveBP, uncalibrated         mean of the 5 experts, no information about the person
  * WaveBP, Type I (AHA category) expert chosen by the person's BP category, as in the paper
  * WaveBP + offset               uncalibrated + offset from the person's first `--cal` windows
  * B1 population mean            training-set mean SBP/DBP
  * B0 carry calibration          mean of the same calibration windows
Calibration windows are excluded from every score.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from radarpipe.bp import datasets, wavebp                       # noqa: E402
from radarpipe.bp import evaluate as ev                         # noqa: E402


def build(records, step: int):
    xs, ys, subj, cat, sbp, dbp, order = [], [], [], [], [], [], []
    for r in records:
        for k, (s, x, y) in enumerate(wavebp.windows(r.channels, step, r.abp)):
            if not datasets.valid_window(y) or not np.all(np.isfinite(x)):
                continue
            bs, bd = wavebp.beat_values(y)
            xs.append(x); ys.append(y); subj.append(r.subject)
            sbp.append(np.median(bs)); dbp.append(np.median(bd))
            cat.append(wavebp.aha_category(sbp[-1], dbp[-1]))
            order.append((r.scenario != "Resting", r.scenario, s))      # resting first, then time
    return (np.array(xs), np.array(ys), np.array(subj), np.array(cat), np.array(sbp), np.array(dbp), order)


def values_from_waveforms(w: np.ndarray) -> np.ndarray:
    return np.array([wavebp.bp_from_waveform(y) for y in w]).reshape(-1, 2)


def prepare_run_dir(args, folds: list[list[str]]) -> Path:
    """Create or reuse the run directory; refuse to mix results of different settings."""
    import shutil
    run = args.run_dir
    if args.fresh and run.exists():
        shutil.rmtree(run)
    run.mkdir(parents=True, exist_ok=True)
    settings = {"data": str(args.data), "folds": folds, "max_folds": args.max_folds, "epochs": args.epochs,
                "train_step": args.train_step,
                "cal": args.cal, "model": model_kwargs(args), "flip": args.flip, "lr": args.lr,
                "processing": datasets.PROCESSING}
    marker = run / "run.json"
    if marker.exists():
        previous = json.loads(marker.read_text(encoding="utf-8"))
        if previous != settings:
            raise SystemExit(f"{run} holds a run with different settings:\n  {previous}\nvs\n  {settings}\n"
                             "use --fresh to start over or --run-dir for a separate run")
        print(f"resuming run in {run}")
    else:
        marker.write_text(json.dumps(settings, indent=1), encoding="utf-8")
    return run


def validator(xte_all, test_subjects, cal: int, every: int, history: list):
    """on_epoch callback: every `every` epochs score the net on the fold's held-out people
    (windows after the first `cal` per person): uncalibrated MAE, MAE after the per-person
    calibration offset, B0 (repeat the calibration value) and within-person tracking r."""
    truth = np.column_stack([xte_all[4], xte_all[5]])
    groups = []
    for s in test_subjects:
        idx = np.flatnonzero(xte_all[2] == s)
        if len(idx) > cal:
            groups.append(np.array(sorted(idx, key=lambda j: xte_all[6][j])))

    def on_epoch(epoch: int, net, target_mean: float) -> str | None:
        if epoch % every and epoch != 1:
            return None
        raw, cal_pred, b0, ref, who = [], [], [], [], []
        for g, idx in enumerate(groups):
            p = values_from_waveforms(wavebp.forward_batches(net, xte_all[0][idx]) + target_mean)
            offset = np.nanmean(truth[idx[:cal]] - p[:cal], axis=0)
            raw.append(p[cal:]); cal_pred.append(p[cal:] + offset)
            b0.append(np.tile(truth[idx[:cal]].mean(axis=0), (len(idx) - cal, 1)))
            ref.append(truth[idx[cal:]]); who += [g] * (len(idx) - cal)
        raw, cal_pred, b0, ref = (np.concatenate(v) for v in (raw, cal_pred, b0, ref))
        who = np.array(who)
        mae = lambda p: np.abs(p - ref).mean(axis=0)
        track = [ev.within_subject_tracking(raw[:, j], ref[:, j], who) for j in (0, 1)]
        entry = {"epoch": epoch, "mae_uncal": mae(raw).tolist(), "mae_cal": mae(cal_pred).tolist(),
                 "mae_b0": mae(b0).tolist(), "tracking_r": track}
        history.append(entry)
        return (f"held-out: uncal {entry['mae_uncal'][0]:.1f}/{entry['mae_uncal'][1]:.1f}, "
                f"cal {entry['mae_cal'][0]:.1f}/{entry['mae_cal'][1]:.1f} (B0 {entry['mae_b0'][0]:.1f}/"
                f"{entry['mae_b0'][1]:.1f}), track r {track[0]:+.2f}/{track[1]:+.2f}")
    return on_epoch


DATASET = "Erlangen phase 1 (24 GHz CW radar, chest, supine; CNAP-type continuous BP)"
METHODS = ("WaveBP uncalibrated", "WaveBP Type I (AHA category)", "WaveBP + offset (calibrated)",
           "B1 population mean", "B0 carry calibration")


def evaluate_fold(bundle: dict, test_subjects, xte_all, cal: int, mean_bp: np.ndarray):
    """Score a trained bundle on people it never saw. Per subject the first `cal` windows
    (resting first, then in time) are calibration and are excluded from every score.
    Returns ({method: [n, 2] SBP / DBP}, reference [n, 2], subject of every row)."""
    fold = {m: [] for m in METHODS}
    fold_ref, fold_subj = [], []
    truth = np.column_stack([xte_all[4], xte_all[5]])
    for s in test_subjects:
        idx = np.flatnonzero(xte_all[2] == s)
        if len(idx) <= cal:
            continue
        idx = np.array(sorted(idx, key=lambda j: xte_all[6][j]))
        first, test = idx[:cal], idx[cal:]
        raw = values_from_waveforms(wavebp.predict(bundle, xte_all[0][idx]))
        category = wavebp.aha_category(*truth[first].mean(axis=0))          # from the cuff-like calibration
        typ1 = values_from_waveforms(wavebp.predict(bundle, xte_all[0][test], category=category))
        offset = np.nanmean(truth[first] - raw[:cal], axis=0)
        fold["WaveBP uncalibrated"].append(raw[cal:])
        fold["WaveBP Type I (AHA category)"].append(typ1)
        fold["WaveBP + offset (calibrated)"].append(raw[cal:] + offset)
        fold["B1 population mean"].append(np.tile(mean_bp, (len(test), 1)))
        fold["B0 carry calibration"].append(np.tile(truth[first].mean(axis=0), (len(test), 1)))
        fold_ref.append(truth[test])
        fold_subj += [s] * len(test)
    return {m: np.concatenate(v) for m, v in fold.items()}, np.concatenate(fold_ref), fold_subj


def report_of(pred: dict, ref: np.ndarray, subjects, dataset: str, n_subjects: int) -> dict:
    """Metric report {dataset, subjects, test_windows, methods: {name: {sbp, dbp}}} + printed table."""
    subjects = np.asarray(subjects)
    report = {"dataset": dataset, "subjects": int(n_subjects), "test_windows": int(len(ref)), "methods": {}}
    print(f"\n{'method':<32} {'SBP MAE':>8} {'ME±SD':>13} {'DBP MAE':>8} {'ME±SD':>13}")
    for m, p in pred.items():
        entry = {t: ev.metrics(p[:, j], ref[:, j], subjects, t) for j, t in enumerate(("sbp", "dbp"))}
        report["methods"][m] = entry
        s, d = entry["sbp"], entry["dbp"]
        if "mae" not in s or "mae" not in d:
            print(f"{m:<32} no estimate (coverage {s['coverage']:.0%})")
            continue
        print(f"{m:<32} {s['mae']:8.1f} {s['me']:+6.1f}±{s['sd']:<5.1f} {d['mae']:8.1f} {d['me']:+6.1f}±{d['sd']:<5.1f}")
    return report


def model_kwargs(args) -> dict:
    return {"d_model": args.d_model, "layers": args.layers, "positional": args.positional}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--train-step", type=int, default=256, help="window stride for training (samples)")
    ap.add_argument("--cal", type=int, default=3, help="calibration windows per test subject")
    ap.add_argument("--out", type=Path, default=Path("models/wavebp_erlangen.pt"))
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="tiny run to check the whole script end to end")
    ap.add_argument("--run-dir", type=Path, default=Path("models/wavebp_run"), help="checkpoints and fold results")
    ap.add_argument("--fresh", action="store_true", help="delete the run directory and start over")
    ap.add_argument("--d-model", type=int, default=128, help="Transformer width (paper: 256)")
    ap.add_argument("--layers", type=int, default=4, help="Transformer layers (paper: 12)")
    ap.add_argument("--positional", action="store_true", help="positional encoding before the Transformer")
    ap.add_argument("--flip", action="store_true", help="random sign-flip augmentation (radar polarity)")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-folds", type=int, default=0,
                    help="evaluate only the first N folds (0 = all): a long run gets its held-out score sooner")
    ap.add_argument("--eval-every", type=int, default=5, help="score held-out people every N epochs (curve.json)")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    records = datasets.erlangen(args.data)
    if args.smoke:                                   # 6 subjects, 1 epoch, nothing saved
        keep = sorted({r.subject for r in records})[:6]
        records = [r for r in records if r.subject in keep]
        args.epochs, args.folds, args.out = 1, 2, Path(args.out).with_name("smoke_test.pt")
        args.run_dir = args.run_dir.with_name(args.run_dir.name + "_smoke")
    print(f"{len(records)} records, {len({r.subject for r in records})} subjects, "
          f"{sum(r.abp.size for r in records) / wavebp.FS / 3600:.1f} h")
    xtr_all = build(records, args.train_step)
    xte_all = build(records, wavebp.WINDOW)                      # non-overlapping for scoring
    subjects = np.unique(xte_all[2])
    folds = np.array_split(np.random.default_rng(0).permutation(subjects), args.folds)
    cfg = wavebp.TrainConfig(epochs=args.epochs, lr=args.lr, flip=args.flip)
    net = model_kwargs(args)
    run = prepare_run_dir(args, [list(map(str, f)) for f in folds])
    methods = list(METHODS)
    pred = {m: [] for m in methods}
    ref, ref_subj = [], []
    t0 = time.time()
    if args.max_folds:
        folds = folds[: args.max_folds]
    for i, test_subjects in enumerate(folds):
        done_file = run / f"fold{i + 1}.npz"
        if done_file.exists():                                        # finished before an interruption
            d = np.load(done_file)
            for m in methods:
                pred[m].append(d[m])
            ref.append(d["reference"]); ref_subj += list(d["subjects"])
            print(f"fold {i + 1}/{args.folds}: already done ({done_file.name}), skipped")
            continue
        tr = ~np.isin(xtr_all[2], test_subjects)
        print(f"fold {i + 1}/{args.folds}: train {tr.sum()} windows, test subjects {list(test_subjects)}")
        curve_file = run / f"fold{i + 1}_curve.json"
        curve = json.loads(curve_file.read_text(encoding="utf-8")) if curve_file.exists() else []
        bundle = wavebp.train(xtr_all[0][tr], xtr_all[1][tr], xtr_all[3][tr], cfg,
                              checkpoint=run / f"fold{i + 1}.ckpt",
                              on_epoch=lambda e, n, m: (validator(xte_all, test_subjects, args.cal, args.eval_every, curve)(e, n, m),
                                                        curve_file.write_text(json.dumps(curve, indent=1), encoding="utf-8"))[0],
                              **net)
        mean_bp = np.array([xtr_all[4][tr].mean(), xtr_all[5][tr].mean()])
        arrays, fold_ref, fold_subj = evaluate_fold(bundle, test_subjects, xte_all, args.cal, mean_bp)
        np.savez(done_file, reference=fold_ref, subjects=np.array(fold_subj), **arrays)
        for m in methods:
            pred[m].append(arrays[m])
        ref.append(fold_ref); ref_subj += fold_subj
        print(f"  done ({time.time() - t0:.0f} s), saved {done_file.name}")
    ref = np.concatenate(ref)
    ref_subj = np.array(ref_subj)
    report = report_of({m: np.concatenate(pred[m]) for m in methods}, ref, ref_subj, DATASET, len(subjects))

    print("\nfinal model on all subjects ...")
    final = wavebp.train(xtr_all[0], xtr_all[1], xtr_all[3], cfg, checkpoint=run / "final.ckpt", **net)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"kind": "wavebp", "population_model": True, "bundle": final, "evaluation": report,
                "trained_on": report["dataset"]}, args.out)
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    print(f"saved {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
