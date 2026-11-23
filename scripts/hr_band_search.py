"""Which heart-rate band fits several people best: every band key found in their hr_vs_h10*.json, pooled errors.

    python scripts/hr_band_search.py <recording> [<recording> ...] [--top 15]

Pooled over all windows of all people: MAE, RMSE, share within 5 bpm; also the worst person's MAE.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("recordings", type=Path, nargs="+")
    ap.add_argument("--top", type=int, default=15)
    args = ap.parse_args()
    data = []
    for folder in args.recordings:
        f = folder / "hr_vs_h10_filtered.json"
        f = f if f.exists() else folder / "hr_vs_h10.json"
        data.append(json.loads(f.read_text(encoding="utf-8"))["windows"])
    keys = [k for k in data[0][0] if k.startswith(("peak_", "tracked_")) and all(k in w[0] for w in data)]
    rows = []
    for k in keys:
        per = [np.array([w[k] - w["belt_hr_bpm"] for w in ws if w[k] is not None]) for ws in data]
        e = np.concatenate(per)
        rows.append((k, float(np.mean(np.abs(e))), float(np.sqrt(np.mean(e ** 2))), float(np.mean(np.abs(e) <= 5)),
                     max(float(np.mean(np.abs(p))) for p in per)))
    rows.sort(key=lambda r: r[2])
    print(f"{'band':22s}  MAE   RMSE  within5  worst person MAE")
    for k, mae, rmse, w5, worst in rows[:args.top]:
        print(f"{k:22s} {mae:5.2f} {rmse:6.2f}  {100 * w5:5.1f} %  {worst:6.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
