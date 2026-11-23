"""BP round 14: the recorder's radar-only weak-heartbeat flag (recorder/process.py WEAK_*, SP1) as a session quality
gate. Per labelled session: the share of SP1 rates with confidence < WEAK_CONFIDENCE over the radar step (Processor
replay, no H10 needed); a session is 'weak' when the share > WEAK_SHARE. Leave one subject out over the 7:
    gated   weak TRAINING subjects are left out of the radar models' fit (kept for the medians); a weak TEST subject
            gets the no-radar median
for the fixed methods (SBP: hr TS gated; DBP: P1 on rdm4best), against the same methods ungated and the median."""
import torch  # noqa: F401  (before numpy on this PC)
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from radarpipe.bpfeat import bench, experiments as E
from radarpipe.bpfeat.session_hr import session_hr
from radarpipe.io.recording import ADC_FILE
from radarpipe.live.stream import Frame
from radarpipe.recorder import process as P
from radarpipe.recorder.store import load_session

sys.path.insert(0, str(Path(__file__).parent))
from run_round5_hr import hr_ts  # noqa: E402
from run_round11_beamrdm import blocks  # noqa: E402

OUT = Path("results/bpfeat/19_quality_gate")
NAME = {"manh": "Manh", "jeff": "Jeff", "thien": "phuoc_thien", "farchan": "Farchan", "leon": "Leon", "tin": "Tin", "yingli": "YingLi"}


def weak_share(folder: Path) -> float:
    s = load_session(folder)
    rec, cfg = s.recording, s.config
    radar = [r for r in s.steps if r["type"] == "radar" and r["status"] == "done"]
    lo = int(radar[0]["frame_start"]) if radar else 0
    hi = int(radar[-1]["frame_end"]) if radar else rec.num_frames
    p = P.Processor(cfg)
    p.active, p.want_rates, p.hr_chain = True, True, "SP1"
    low, step, bpf = [], int(2 * cfg.frame_rate_hz), cfg.bytes_per_frame
    with (rec.path / ADC_FILE).open("rb") as f:
        f.seek(lo * bpf)
        for k in range(lo, hi - step + 1, step):
            p.push([Frame(i, f.read(bpf), 0) for i in range(k, k + step)])
            p.slow()
            if p.heart_confidence is not None and k - lo > 20 * cfg.frame_rate_hz:
                low.append(p.heart_confidence < P.WEAK_CONFIDENCE)
    return float(np.mean(low)) if low else np.nan


def gated(f, weak: set, median):
    def g(tr, te, t):
        if te.subject.iloc[0] in weak:
            return median(tr, te, t)
        return f(tr[~tr.subject.isin(weak)], te, t)
    return g


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    W = {}
    for f, p in E.LABELLED:
        W[NAME[p]] = weak_share(f)
        print(NAME[p], "weak share", round(W[NAME[p]], 2), flush=True)
    weak = {s for s, v in W.items() if v > P.WEAK_SHARE}
    print("weak sessions:", weak, flush=True)
    R, cols = bench.reading_table(Path("results/bpstudy/study7"), None, None, extra=blocks())
    H = {NAME[p]: session_hr(f) for f, p in E.LABELLED}
    for k, src in (("hrq_bpm", "bpm"), ("hrq_conf", "confidence"), ("hrq_iqr", "bpm_iqr")):
        R[k] = R.subject.map(lambda s: H[s][src])
    F = bench.free_candidates(cols)
    med = F["median (subjects)"]
    C = {"sbp": {"median": med, "hr TS gated": hr_ts(gated=True)},
         "dbp": {"median": med, "P1[rdm4best]": F["median + 1 ridge resid[rdm4best] a=1000"]}}
    rows = []
    for t, cands in C.items():
        for n, f in list(cands.items()):
            for tag, fn in (("ungated", f), ("quality-gated", gated(f, weak, med))):
                if n == "median" and tag == "quality-gated":
                    continue
                per = {}
                for s in sorted(R.subject.unique()):
                    tr, te = R[R.subject != s], R[R.subject == s]
                    per[s] = float(np.mean(np.abs(fn(tr, te, t) - te[t].to_numpy(float))))
                rows.append({"target": t, "method": n, "gate": tag, "loso_mae": float(np.mean(list(per.values()))),
                             **{f"s_{s}": v for s, v in per.items()}})
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "loso7_gate.csv", index=False)
    pd.DataFrame([W]).to_csv(OUT / "weak_share.csv", index=False)
    pd.set_option("display.width", 220)
    print(T.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
