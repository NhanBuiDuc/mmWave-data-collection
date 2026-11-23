"""python -m radarpipe.bpstudy {build,manifest,train,report} (see the package text)."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

OUT = Path("results/bpstudy")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m radarpipe.bpstudy")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="10-Hz cube and window maps of sessions (cached in the session folders)")
    b.add_argument("sessions", nargs="+", type=Path)
    m = sub.add_parser("manifest", help="timestamps, anchors, weak labels, split -> <out>/study")
    m.add_argument("--train", nargs="+", type=Path, required=True)
    m.add_argument("--test", nargs="+", type=Path, required=True)
    m.add_argument("--out", type=Path, default=OUT / "study")
    m.add_argument("--gate", help="quality gate rule of bpstudy.quality (e.g. snr); flagged windows are no anchor")
    t = sub.add_parser("train", help="train the arms on a study folder")
    t.add_argument("--study", type=Path, default=OUT / "study")
    t.add_argument("--arms", default="A,A_aug,A_delta,B,C,D")
    t.add_argument("--seeds", default="0,1,2")
    t.add_argument("--out", type=Path, default=OUT / "runs")
    e = sub.add_parser("exp", help="non-CNN members: ridge / knn / krr / tnn / dbranch arms")
    e.add_argument("--study", type=Path, default=OUT / "study")
    e.add_argument("--arms", required=True)
    e.add_argument("--seeds", default="0")
    e.add_argument("--out", type=Path, default=OUT / "runs")
    g = sub.add_parser("augcheck", help="picture of the augmentations on one training map")
    g.add_argument("--study", type=Path, default=OUT / "study")
    r = sub.add_parser("report", help="mean / SD over seeds of the runs in a folder")
    r.add_argument("--runs", type=Path, default=OUT / "runs")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        from radarpipe.bpstudy import data, maps
        for s in a.sessions:
            c = data.cube(s)
            w = maps.windows(c)
            print(f"{s}: rF {c['rF'].shape}, invalid {int(c['invalid'].sum())}, windows {w['maps'].shape}")
    elif a.cmd == "manifest":
        from radarpipe.bpstudy.manifest import build
        p = build(a.train, a.test, a.out, a.gate)
        print(f"split {p['split']} ({p['split_hash']}); {p['counts']}")
    elif a.cmd == "train":
        from radarpipe.bpstudy.train import train_one
        a.out.mkdir(parents=True, exist_ok=True)
        for arm in a.arms.split(","):
            for seed in map(int, a.seeds.split(",")):
                print(train_one(a.study, arm, seed, a.out), flush=True)
    elif a.cmd == "exp":
        from radarpipe.bpstudy.experiments import run
        a.out.mkdir(parents=True, exist_ok=True)
        for arm in a.arms.split(","):
            for seed in map(int, a.seeds.split(",")):
                print(run(a.study, arm, a.out, seed), flush=True)
    elif a.cmd == "augcheck":
        from radarpipe.bpstudy.train import augmentation_figure
        print(augmentation_figure(a.study, a.study))
    elif a.cmd == "report":
        from radarpipe.bpstudy.train import summary
        runs = sorted(p for p in a.runs.iterdir() if (p / "metrics.json").exists())
        print(summary(runs, a.runs).round(2).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
