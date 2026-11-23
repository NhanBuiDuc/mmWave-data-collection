"""Deep learning (bpstudy CNN arms on the radar range-time maps) on the pooled labelled data: leave one subject out
over the 13 subjects of study14 (Bao is test in every fold, never trained on). Fold studies are study14 with the split
rewritten (window maps and variants hard-linked, nothing recomputed); arms A, A_aug, A_swa, A_logf x seeds 0-2;
'plain' and 'gate' (weak subjects of the registered gate, recorder WEAK_SHARE on the SP1 replay: Farchan, Phuc, out
of every training set; a weak test subject's fold is still scored as is). Per reading: median over seeds of the
anchor windows' prediction. Usage: run_dl_loso14.py [train|score] -> results/bpstudy/loso14/"""
import torch  # noqa: F401  (before numpy on this PC)
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

S14 = Path("results/bpstudy/study14")
OUT = Path("results/bpstudy/loso14")
ARMS, SEEDS = "A,A_aug,A_swa,A_logf", "0,1,2"
WEAK = {"Farchan", "Phuc"}
BLIND = "Bao"
PY = sys.executable


def fold_study(test: str, gate: bool) -> Path:
    S = OUT / f"study_{'gate' if gate else 'plain'}_{test}"
    if (S / "protocol.json").exists():
        return S
    S.mkdir(parents=True, exist_ok=True)
    for f in ("windows.npz", "variants.npz"):
        if not (S / f).exists():
            try:
                os.link(S14 / f, S / f)
            except OSError:
                shutil.copy2(S14 / f, S / f)
    M = pd.read_csv(S14 / "manifest.csv")
    split = np.where(M.subject_id.isin([test, BLIND]), "test", "train")
    if gate:
        split = np.where((split == "train") & M.subject_id.isin(WEAK), "excluded", split)
    M.assign(split=split).to_csv(S / "manifest.csv", index=False)
    P = json.loads((S14 / "protocol.json").read_text(encoding="utf-8"))
    P["split"] = {s: ("test" if s in (test, BLIND) else "excluded" if gate and s in WEAK else "train") for s in P["split"]}
    P["split_hash"] = hashlib.sha256(json.dumps(sorted(P["split"].items())).encode()).hexdigest()[:12]
    for f in ("readings.csv",):
        if (S14 / f).exists():
            shutil.copy2(S14 / f, S / f)
    (S / "protocol.json").write_text(json.dumps(P, indent=2), encoding="utf-8")
    return S


def subjects() -> list[str]:
    return sorted(s for s in pd.read_csv(S14 / "manifest.csv").subject_id.unique() if s != BLIND)


def train():
    env = dict(os.environ, PYTHONPATH="src")
    for gate in (False, True):
        for s in subjects():
            S = fold_study(s, gate)
            R = OUT / f"runs_{'gate' if gate else 'plain'}_{s}"
            if R.exists() and len(list(R.glob("*_seed2"))) >= len(ARMS.split(",")):
                continue
            R.mkdir(parents=True, exist_ok=True)
            subprocess.run([PY, "-X", "utf8", "-m", "radarpipe.bpstudy", "train", "--study", str(S), "--arms", ARMS,
                            "--seeds", SEEDS, "--out", str(R)], check=True, env=env, stdout=subprocess.DEVNULL)
            print("trained", "gate" if gate else "plain", s, flush=True)


def anchors(P: pd.DataFrame, who: str) -> pd.DataFrame:
    A = P[(P.subject_id == who) & P.label_type.str.startswith("measured")]
    return A.groupby(["session_id", "reading_id"]).agg(p_sbp=("p_sbp", "median"), p_dbp=("p_dbp", "median"),
                                                       y_sbp=("y_sbp", "first"), y_dbp=("y_dbp", "first")).reset_index()


def score():
    rows, blind = [], []
    for mode in ("plain", "gate"):
        for s in subjects():
            R = OUT / f"runs_{mode}_{s}"
            for arm in ARMS.split(","):
                runs = sorted(R.glob(f"*_{arm}_seed*"))
                runs = [r for r in runs if r.name.split("_seed")[0].endswith("_" + arm)]
                if not runs:
                    continue
                parts = [pd.read_csv(r / "predictions.csv") for r in runs]
                A = pd.concat([anchors(p, s) for p in parts]).groupby(["session_id", "reading_id"]).median().reset_index()
                M = pd.read_csv(OUT / f"study_{mode}_{s}" / "manifest.csv")
                tr = M[(M.split == "train") & M.label_type.str.startswith("measured")]
                mean = tr.groupby("subject_id")[["sbp", "dbp"]].mean().median()
                for t in ("sbp", "dbp"):
                    rows.append({"mode": mode, "arm": arm, "test": s, "target": t,
                                 "mae": float(np.mean(np.abs(A[f"p_{t}"] - A[f"y_{t}"])))})
                    rows.append({"mode": mode, "arm": "median (train subjects)", "test": s, "target": t,
                                 "mae": float(np.mean(np.abs(mean[t] - A[f"y_{t}"])))})
                B = pd.concat([anchors(p, BLIND) for p in parts]).groupby(["session_id", "reading_id"])[["p_sbp", "p_dbp"]].median()
                blind.append({"mode": mode, "arm": arm, "fold": s, "p_sbp": float(B.p_sbp.mean()), "p_dbp": float(B.p_dbp.mean())})
    D = pd.DataFrame(rows).drop_duplicates(["mode", "arm", "test", "target"])
    D.to_csv(OUT / "loso14_scores.csv", index=False)
    pd.DataFrame(blind).to_csv(OUT / "bao_fold_predictions.csv", index=False)  # no Bao BP in this file
    T = D.pivot_table(index=["mode", "arm"], columns="target", values="mae", aggfunc="mean").round(2)
    pd.set_option("display.width", 220)
    print(T.to_string())
    print(D.pivot_table(index="test", columns=["target", "mode", "arm"], values="mae").round(1).to_string())


if __name__ == "__main__":
    score() if len(sys.argv) > 1 and sys.argv[1] == "score" else train()
