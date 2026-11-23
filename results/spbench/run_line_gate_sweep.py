"""Gate of the 1-Hz line removal (run_line_removal.py) in the live 20-s window: which line ratio / share of signals?

Nhan_lan1's artefact injected at its own amplitude is about as strong as the heartbeat in the body's displacements:
it captures the tracker (SP1 MAE 4.6 -> 13.4) while its lines reach only 10-130 x the band median per signal in 20 s,
so the 60-s detector setting (ratio 100) flags it in 1-15 % of the windows. Offline, SP1 settings (body bins +-14 cm,
4-s STFT, last 10 s reported), 20-s windows every 10 s over the first 300 s of the 11 H10 recordings, compared with
the H10 over the window's last 10 s:
    flag rate on the clean windows (false alarms) and on the injected ones, per (line ratio, share of signals): chosen REMOVE_RATIO 10, REMOVE_SHARE 0.1
    MAE clean / injected / injected + gated removal / clean + gated removal
-> results/spbench/line_gate_sweep.csv"""
import torch  # noqa: F401  (before numpy on this PC)
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import run_line_removal as R  # noqa: E402

from radarpipe.bpstudy.sp import h10_reference  # noqa: E402
from radarpipe.dsp import artefacts, heart_rate as HR  # noqa: E402
from radarpipe.spbench import adc, est  # noqa: E402
from radarpipe.spbench.bench import CONFIRM, SELECT  # noqa: E402

OUT = Path("results/spbench/line_gate_sweep.csv")
WIN_S, STEP_S, SPAN_S, REF_S = 20.0, 10.0, 300.0, 10.0
RATIOS, SHARES = (5.0, 10.0, 20.0, 30.0, 50.0, 100.0), (0.05, 0.1, 0.25, 0.5)


def rate(D, fs):
    times, scores = HR.score_map(D, fs, HR.RESTING_BAND_HZ, HR.SP1_STFT_S)
    grid = HR.rate_grid(HR.RESTING_BAND_HZ)
    path = HR.track(scores, grid)
    return float(60 * np.median(grid[path][times >= times[-1] + HR.SP1_STFT_S / 2 - REF_S]))


def line_counts(D, fs, ratio):
    return np.array([artefacts.line_artefacts(d, fs, ratio)[0] for d in D])


def main():
    T, _ = R.template()
    artefacts.REMOVE_SHARE = 0.0                                        # always removed: the gate is applied here
    rows = []
    for folder in SELECT + CONFIRM:
        fs = adc.recording(folder).config.frame_rate_hz
        n = int(min(adc.recording(folder).num_frames, SPAN_S * fs))
        c = adc.range_variants(folder, names=("D0",), frames=n)["D0"]
        ref = h10_reference(folder)
        W = int(WIN_S * fs)
        for s in range(0, n - W + 1, int(STEP_S * fs)):
            x = c["rF"][s:s + W].astype(np.complex128)
            lo, hi = HR.body_bins(est.chest_bin(x, c["r"], "motion"), x.shape[2], HR.sp1_spread(c["r"][1] - c["r"][0]))
            t1 = (s + W) / fs
            beats = ref[(ref.t >= t1 - REF_S) & (ref.t < t1)]
            if len(beats) < 5:
                continue
            h10 = 60000.0 / beats.rr_ms.mean()
            clean = R._body_signals(x[:, :, lo:hi], c["lam"])
            inj = clean + T[np.arange(W) % len(T)]
            row = {"recording": folder.name, "t_s": t1, "h10": h10, "clean": rate(clean, fs), "inject": rate(inj, fs),
                   "clean_removed": rate(artefacts.remove_lines(clean, fs)[0], fs),
                   "inject_removed": rate(artefacts.remove_lines(inj, fs)[0], fs)}
            for r in RATIOS:
                row[f"clean_share_r{r:g}"] = float(np.mean(line_counts(clean, fs, r) >= artefacts.MIN_LINES))
                row[f"inject_share_r{r:g}"] = float(np.mean(line_counts(inj, fs, r) >= artefacts.MIN_LINES))
            rows.append(row)
        print(folder.name[:30], len(rows), flush=True)
        pd.DataFrame(rows).to_csv(OUT, index=False)
    A = pd.DataFrame(rows)
    A.to_csv(OUT, index=False)
    err = lambda col: (A[col] - A.h10).abs().groupby(A.recording).mean().mean()    # noqa: E731
    print("\nMAE (mean of recordings): clean", round(err("clean"), 2), "| inject", round(err("inject"), 2),
          "| always removed: clean", round(err("clean_removed"), 2), "inject", round(err("inject_removed"), 2))
    out = []
    for r in RATIOS:
        for share in SHARES:
            fc, fi = A[f"clean_share_r{r:g}"] >= share, A[f"inject_share_r{r:g}"] >= share
            A["gc"] = np.where(fc, A.clean_removed, A.clean)
            A["gi"] = np.where(fi, A.inject_removed, A.inject)
            out.append({"ratio": r, "share": share, "false_alarm": fc.mean(), "caught": fi.mean(),
                        "mae_clean_gated": err("gc"), "mae_inject_gated": err("gi")})
    print(pd.DataFrame(out).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
