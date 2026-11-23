"""Can the heart-rate chain survive the 1-Hz line artefact of sessions/20261005_Nhan_lan1 (FINDINGS.md)?

Removal: dsp.artefacts.remove_lines (gate chosen by run_line_gate_sweep.py; the first runs, *_pcgate and
*_rowgate_v1, gated on the first principal component and on ratio 100 in a quarter of the signals and caught little).

Test through the recorder's own live code (run_live_replay.replay, chain SP1 and E0) on the 11 H10 recordings:
    clean          as recorded (the replay of live_replay.csv)
    clean+fix      removal switched on: must change nothing (no false alarm)
    inject         Nhan_lan1's own artefact waveform (its 1-s synchronous average, mm) added to every displacement
    inject+fix     the same with the removal
and Nhan_lan1 itself (no H10) with and without the removal: the shown rate should leave 120 /min.
-> results/spbench/line_removal.csv"""
import torch  # noqa: F401  (before numpy on this PC)
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import run_live_replay as LR  # noqa: E402

from radarpipe.dsp import artefacts, heart_rate, slowtime  # noqa: E402
from radarpipe.spbench import adc, est  # noqa: E402
from radarpipe.spbench.bench import CONFIRM, SELECT  # noqa: E402

OUT = Path("results/spbench/line_removal.csv")
NHAN = Path("recordings/sessions/20261005_Nhan_lan1")
STATE = {"inject": None, "fix": False, "flagged": 0, "calls": 0}
_body_signals = heart_rate.body_signals


def template() -> tuple[np.ndarray, float]:
    """Nhan_lan1's artefact: chest displacement (mm) averaged over every 1-s period of the first 600 s."""
    rec = adc.recording(NHAN)
    fs = rec.config.frame_rate_hz
    n = int(min(rec.num_frames, 600 * fs))
    c = adc.range_variants(NHAN, names=("D0",), frames=n)["D0"]
    x = c["rF"].astype(np.complex128)
    disp = slowtime.site_signal(x[:, :, est.chest_bin(x, c["r"], "motion")], c["lam"])[3]
    per = int(round(fs))
    T = disp[:len(disp) // per * per].reshape(-1, per).mean(0)
    return T - T.mean(), fs


def patched(channels, wavelength_m):
    D = _body_signals(channels, wavelength_m)
    if STATE["inject"] is not None:
        T, fs = STATE["inject"]
        D = D + T[np.arange(D.shape[1]) % len(T)]
    if STATE["fix"]:
        D, flagged = artefacts.remove_lines(D, STATE["fs"])
        STATE["flagged"] += flagged
    STATE["calls"] += 1
    return D


heart_rate.body_signals = patched


def run(folder: Path, chain: str, inject, fix: bool) -> pd.DataFrame:
    STATE.update(inject=inject, fix=fix, flagged=0, calls=0, fs=adc.recording(folder).config.frame_rate_hz)
    if folder == NHAN:
        D = nhan_replay(chain)
    else:
        D = LR.replay(folder, chain)
    cond = ("inject" if inject is not None else "clean") + ("+fix" if fix else "")
    return D.assign(chain=chain, condition=cond, flagged_share=STATE["flagged"] / max(1, STATE["calls"]))


def nhan_replay(chain: str) -> pd.DataFrame:
    """LR.replay without the H10 comparison (Nhan_lan1 has none): every shown rate."""
    from radarpipe.io.recording import ADC_FILE
    from radarpipe.live.stream import Frame
    from radarpipe.recorder.process import Processor
    rec = adc.recording(NHAN)
    cfg = rec.config
    p = Processor(cfg)
    p.active, p.want_rates, p.hr_chain = True, True, chain
    fps, bpf = cfg.frame_rate_hz, cfg.bytes_per_frame
    step, rows = int(LR.SLOW_S * fps), []
    with (rec.path / ADC_FILE).open("rb") as f:
        for s in range(0, min(rec.num_frames, int(600 * fps)) - step + 1, step):
            p.push([Frame(i, f.read(bpf), 0) for i in range(s, s + step)])
            p.slow()
            if p.heart_bpm is not None:
                rows.append({"recording": NHAN.name, "t_s": (s + step) / fps, "shown": p.heart_bpm})
    return pd.DataFrame(rows)


def main():
    T = template()
    print(f"Nhan_lan1 artefact template: {np.ptp(T[0]) * 1000:.1f} um peak to peak", flush=True)
    chains = tuple(sys.argv[1].split(",")) if len(sys.argv) > 1 else ("SP1", "E0")
    parts = []
    for chain in chains:
        for fix in (False, True):
            D = run(NHAN, chain, None, fix)
            parts.append(D)
            print(chain, "Nhan_lan1 fix" if fix else "Nhan_lan1", "median shown", round(D.shown.median(), 1),
                  "share > 100 /min", round((D.shown > 100).mean(), 2), "flagged", round(D.flagged_share.iloc[0], 2), flush=True)
        for folder in SELECT + CONFIRM:
            for inject in (None, T):
                for fix in (False, True):
                    D = run(folder, chain, inject, fix)
                    parts.append(D)
                    print(chain, folder.name[:28], D.condition.iloc[0], "MAE", round(D.abs_err.mean(), 2),
                          "flagged", round(D.flagged_share.iloc[0], 2), flush=True)
            pd.concat(parts).to_csv(OUT, index=False)
    A = pd.concat(parts)
    A.to_csv(OUT, index=False)
    S = A.dropna(subset=["abs_err"]).groupby(["chain", "condition", "recording"]).abs_err.mean().groupby(["chain", "condition"]).mean()
    print(S.round(2).to_string())


if __name__ == "__main__":
    main()
