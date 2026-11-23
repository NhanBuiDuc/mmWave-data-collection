"""Radar-only quality of every recording under recordings/ (12 virtual channels, >= 60 s): the recorder's own code
(recorder/process.Processor, hr_chain SP1) replayed over the whole file, the share of heart rates with a confidence
below WEAK_CONFIDENCE (the weak-heartbeat flag of recorder/process.py), the median shown heart rate and, where the
recording has a Polar H10, its median rate beside it. No blood pressure is read.
-> results/spbench/archive_qc.csv"""
import torch  # noqa: F401  (before numpy on this PC)
from pathlib import Path

import numpy as np
import pandas as pd

from radarpipe.io.recording import ADC_FILE
from radarpipe.live.stream import Frame
from radarpipe.recorder import process as P
from radarpipe.spbench import adc

OUT = Path("results/spbench/archive_qc.csv")


def recordings():
    for f in sorted(Path("recordings").rglob(ADC_FILE)):
        d = f.parent
        if "derived" in d.parts:
            continue
        try:
            rec = adc.recording(d)
        except Exception:
            continue
        cfg = rec.config
        if len(cfg.tx_order) * cfg.num_rx != 12 or rec.num_frames < 60 * cfg.frame_rate_hz:
            continue
        yield d, rec


def h10_median(d: Path) -> float:
    h = d / "h10" / "hr.csv"
    if not h.exists():
        return np.nan
    H = pd.read_csv(h)
    H = H[H.radar_t_s.notna() & (H.h10_hr_bpm > 0)] if len(H) else H
    return float(H.h10_hr_bpm.median()) if len(H) else np.nan


def main():
    done = set(pd.read_csv(OUT).folder) if OUT.exists() else set()
    rows = [pd.read_csv(OUT)] if OUT.exists() else []
    for d, rec in recordings():
        if str(d) in done:
            continue
        cfg = rec.config
        p = P.Processor(cfg)
        p.active, p.want_rates, p.hr_chain = True, True, "SP1"
        step, bpf = int(2 * cfg.frame_rate_hz), cfg.bytes_per_frame
        conf, rate = [], []
        try:
            with (rec.path / ADC_FILE).open("rb") as f:
                for k in range(0, rec.num_frames - step + 1, step):
                    p.push([Frame(i, f.read(bpf), 0) for i in range(k, k + step)])
                    p.slow()
                    if p.heart_confidence is not None and k > 20 * cfg.frame_rate_hz:
                        conf.append(p.heart_confidence)
                        rate.append(p.heart_bpm)
        except Exception as exc:                                   # an unreadable or truncated file: listed, not fatal
            print(d, "failed:", exc, flush=True)
            continue
        conf = np.array(conf)
        row = pd.DataFrame([{"folder": str(d), "seconds": rec.num_frames / cfg.frame_rate_hz,
                             "samples": cfg.num_samples, "rates": len(conf),
                             "weak_share": float((conf < P.WEAK_CONFIDENCE).mean()) if len(conf) else np.nan,
                             "weak": bool(len(conf) and (conf < P.WEAK_CONFIDENCE).mean() > P.WEAK_SHARE),
                             "radar_hr_median": float(np.median(rate)) if rate else np.nan, "h10_hr_median": h10_median(d)}])
        rows.append(row)
        pd.concat(rows).to_csv(OUT, index=False)
        print(row.to_string(index=False, header=False), flush=True)
    T = pd.concat(rows)
    pd.set_option("display.width", 220)
    print(T.sort_values("weak_share", ascending=False).round(2).to_string(index=False))
    print("weak recordings:", int(T.weak.sum()), "of", len(T))


if __name__ == "__main__":
    main()
