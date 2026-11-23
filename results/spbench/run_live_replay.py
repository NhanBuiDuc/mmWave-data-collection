"""The recorder's own live code (recorder/process.py Processor: frame decoding, history buffer, chest-bin choice,
slow() every 2 s) fed synchronously from adc_data.bin as the review Engine would, with hr_chain "E0", "SP1", "SP2", "SP3c", "SP4" and "SP5";
every slow() the shown heart rate is compared with the Polar H10 over the last 10 s (60000 / mean RR, >= 5 beats).
Recordings: the 11 of the signal-processing bench (spbench.bench SELECT + CONFIRM), + Ha, Phuc, Minh (bench2.NEW_CONFIRM)
from 04/11 (chains run after that day: live_replay_SP4,SP5.csv). Chain "SCG" (05/11, live_replay_SCG.csv): its window
runs in a thread of the Processor; here it is waited for after each slow(), so a new rate is shown from the next
slow() on, 2 s after its window ended (live: ~2 s of work, beside the recording, so 2-4 s). That run showed every
window's rate; the Processor now shows only windows that pass dsp.scg's gate (run_live_replay_scg.py: 'SCG ok')."""
import torch  # noqa: F401  (before numpy on this PC)
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from radarpipe.bpstudy.sp import h10_reference
from radarpipe.dsp import scg
from radarpipe.io.recording import ADC_FILE
from radarpipe.live.stream import Frame
from radarpipe.recorder.process import Processor
from radarpipe.spbench import adc
from radarpipe.spbench.bench import CONFIRM, SELECT
from radarpipe.spbench.bench2 import NEW_CONFIRM

OUT = Path("results/spbench")
SLOW_S, REF_S = 2.0, 10.0


def replay(folder: Path, chain: str) -> pd.DataFrame:
    """chain 'X+nowin' (rows already in live_replay.csv): chain X with the range FFT window switched off, from a
    temporary Processor.range_window option, removed again since it did not help (FINDINGS.md). 'X+refine' (rows in
    live_replay_SP1+refine,SP4+refine.csv): spbench round 18b's re-placing on the fundamental's peak (REFINE_BPM 2),
    from a temporary Processor.refine_bpm option, removed again since it did not help either."""
    rec = adc.recording(folder)
    cfg = rec.config
    p = Processor(cfg)
    p.active, p.want_rates, p.hr_chain = True, True, chain.split("+")[0]
    if chain.endswith("+nowin"):
        p.range_window = "boxcar"
    import radarpipe.recorder.process as P                    # 'X+binwinN': chest-bin choice over N s (default 3)
    P.BIN_WINDOW_S = float(chain.split("+binwin")[1]) if "+binwin" in chain else 3.0
    ref = h10_reference(folder)
    fps, bpf = cfg.frame_rate_hz, cfg.bytes_per_frame
    step = int(SLOW_S * fps)
    rows = []
    with (rec.path / ADC_FILE).open("rb") as f:
        for s in range(0, rec.num_frames - step + 1, step):
            p.push([Frame(i, f.read(bpf), 0) for i in range(s, s + step)])
            p.slow()
            shown, end = p._scg, p.scg_end                       # SCG: the window whose rate is shown now
            if p.scg_job is not None:
                p.scg_job.join()
            t1 = (s + step) / fps
            beats = ref[(ref.t >= t1 - REF_S) & (ref.t < t1)]
            if p.heart_bpm is None or len(beats) < 5:
                continue
            h10 = 60000.0 / beats.rr_ms.mean()
            rows.append({"recording": folder.name, "chain": chain, "t_s": t1, "shown": p.heart_bpm, "h10": h10,
                         "abs_err": abs(p.heart_bpm - h10), "conf": getattr(p, "heart_confidence", None)})
            if shown is not None:                                # + its quality and the H10 over that same window
                w = ref[(ref.t >= end / fps - scg.WINDOW_S) & (ref.t < end / fps)]
                rows[-1] |= {"scg": shown.bpm, "ok": shown.ok, "n_good": shown.n_good, "age_s": t1 - end / fps,
                             "h10_win": 60000.0 / w.rr_ms.mean() if len(w) >= 5 else np.nan}
    return pd.DataFrame(rows)


def main():
    path = OUT / ("live_replay.csv" if len(sys.argv) < 2 else f"live_replay_{sys.argv[1]}.csv")
    parts = [pd.read_csv(path)] if path.exists() else []
    done = set(parts[0].recording + "|" + parts[0].chain) if parts else set()
    for folder, role in [(f, "select") for f in SELECT] + [(f, "confirm") for f in CONFIRM + NEW_CONFIRM]:
        for chain in (("E0", "SP1", "SP2", "SP4") if len(sys.argv) < 2 else tuple(sys.argv[1].split(","))):
            if f"{folder.name}|{chain}" in done:
                continue
            D = replay(folder, chain).assign(role=role)
            parts.append(D)
            pd.concat(parts).to_csv(path, index=False)
            print(f"{folder.name} {chain}: {len(D)} rates, MAE {D.abs_err.mean():.2f}", flush=True)
    D = pd.concat(parts)
    per = D.groupby(["chain", "role", "recording"]).abs_err.mean().reset_index()
    S = per.pivot_table(index="chain", columns="role", values="abs_err", aggfunc="mean")
    S["within5_all"] = D.assign(ok=D.abs_err <= 5).groupby("chain").ok.mean()
    c = per[(per.role == "confirm") & ~per.recording.str.contains("Farchan")]
    S["confirm_wo_farchan"] = c.groupby("chain").abs_err.mean()
    S.to_csv(OUT / ("live_replay_summary.csv" if len(sys.argv) < 2 else f"live_replay_summary_{sys.argv[1]}.csv"))
    print(S.round(2).to_string())


if __name__ == "__main__":
    sys.exit(main())
