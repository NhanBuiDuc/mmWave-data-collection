"""Radar heart rate against the Polar H10, all people together, from the hr_vs_h10*.json files of scripts/hr_vs_h10.py.

    python scripts/hr_summary.py <recording> [<recording> ...] [--key tracked_0.8-3Hz ...] [--out file.json]

Takes hr_vs_h10_filtered.json when there is one (windows left out for a reason given there), else hr_vs_h10.json.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def stats(e: np.ndarray) -> dict:
    return {"windows": int(len(e)), "mae": float(np.mean(np.abs(e))), "rmse": float(np.sqrt(np.mean(e ** 2))),
            "mse": float(np.mean(e ** 2)), "mean_error": float(e.mean()), "max_abs": float(np.max(np.abs(e))),
            "within_5": int(np.sum(np.abs(e) <= 5))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("recordings", type=Path, nargs="+")
    ap.add_argument("--key", action="append")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    keys = args.key or ["tracked_0.8-3Hz", "tracked_1-3Hz"]
    result = {}
    for key in keys:
        rows, every = [], []
        for folder in args.recordings:
            f = folder / "hr_vs_h10_filtered.json"
            f = f if f.exists() else folder / "hr_vs_h10.json"
            j = json.loads(f.read_text(encoding="utf-8"))
            e = np.array([w[key] - w["belt_hr_bpm"] for w in j["windows"] if w.get(key) is not None and w["belt_hr_bpm"] is not None])
            belt = np.mean([w["belt_hr_bpm"] for w in j["windows"]])
            rows.append({"person": folder.name.split("_")[0], "file": f.name, "belt_mean_bpm": float(belt), **stats(e)})
            every.append(e)
        result[key] = {"people": rows, "all": stats(np.concatenate(every))}
        print(f"\n{key}")
        print("person   belt  windows   MAE   RMSE  mean_err  max|e|  within5   file")
        for r in rows + [{"person": "ALL", "belt_mean_bpm": float("nan"), "file": "", **result[key]["all"]}]:
            print(f"{r['person']:7s} {r['belt_mean_bpm']:5.1f}  {r['windows']:5d}  {r['mae']:5.1f}  {r['rmse']:5.1f}  {r['mean_error']:+7.1f}  "
                  f"{r['max_abs']:6.1f}  {r['within_5']:3d}/{r['windows']:<3d}  {r['file']}")
    if args.out:
        args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
