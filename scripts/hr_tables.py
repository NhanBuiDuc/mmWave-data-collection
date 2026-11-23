"""Per-person heart-rate tables (radar vs Polar H10) for chosen bands, before and after leaving out the windows where
the two differ by more than --limit bpm, plus the best band found over all bands in the files.

    python scripts/hr_tables.py <recording> [...] [--band 0.5-3Hz --band 1-3Hz] [--limit 5] [--out tables.md]

Method: tracked (dsp/heart_rate). Reads hr_vs_h10_filtered.json when there is one, else hr_vs_h10.json.
"After" keeps, for each band, only the windows with |radar - belt| <= limit in that band: those errors are <= limit
by construction and do not measure accuracy; the count of windows kept does.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def load(folder: Path) -> list:
    f = folder / "hr_vs_h10_filtered.json"
    return json.loads((f if f.exists() else folder / "hr_vs_h10.json").read_text(encoding="utf-8"))["windows"]


def table(people: dict, key: str, limit: float | None) -> list[str]:
    lines = ["| Người | Nhịp tim TB Polar | RMSE | Sai số TB | Khung |", "|---|---|---|---|---|"]
    every = []
    for name, ws in people.items():
        pairs = [(w[key], w["belt_hr_bpm"]) for w in ws if w.get(key) is not None]
        kept = [(r, b) for r, b in pairs if limit is None or abs(r - b) <= limit]
        if not kept:
            lines.append(f"| {name} | - | - | - | 0/{len(pairs)} |")
            continue
        e = np.array([r - b for r, b in kept])
        every.append(e)
        belt = np.mean([b for _, b in kept])
        lines.append(f"| {name} | {belt:.1f} | {np.sqrt(np.mean(e ** 2)):.1f} | {np.mean(np.abs(e)):.1f} | {len(kept)}/{len(pairs)} |")
    e = np.concatenate(every)
    total = sum(len([w for w in ws if w.get(key) is not None]) for ws in people.values())
    lines.append(f"| **Tất cả** | - | **{np.sqrt(np.mean(e ** 2)):.1f}** | **{np.mean(np.abs(e)):.1f}** | {len(e)}/{total} |")
    return lines


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("recordings", type=Path, nargs="+")
    ap.add_argument("--band", action="append")
    ap.add_argument("--limit", type=float, default=5.0)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    people = {f.name.split("_")[0]: load(f) for f in args.recordings}
    keys = [k for k in next(iter(people.values()))[0] if k.startswith("tracked_")
            and all(k in ws[0] for ws in people.values())]

    def rmse(k):
        e = np.concatenate([[w[k] - w["belt_hr_bpm"] for w in ws if w[k] is not None] for ws in people.values()])
        return float(np.sqrt(np.mean(e ** 2)))
    best = min(keys, key=rmse)
    bands = [f"tracked_{b}" for b in (args.band or ["0.5-3Hz", "1-3Hz"])] + [best]
    out = []
    for when, limit in (("trước lọc", None), (f"sau lọc (bỏ khung lệch > {args.limit:g} nhịp/phút)", args.limit)):
        for k in bands:
            tag = " (tốt nhất trước lọc)" if k == best else ""
            out += [f"### Dải {k.removeprefix('tracked_')}{tag}, {when}", ""] + table(people, k, limit) + [""]
    text = "\n".join(out)
    print(text)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
