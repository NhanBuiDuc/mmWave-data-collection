"""Where (if anywhere) does the radar see Farchan's heartbeat (H10 ~95 /min)? Every steered beam (63 directions,
SP4 grid) x range bin 0.2-0.8 m, one signal each (beam-formed, demodulated), the multi-window Viterbi rate of
dsp.heart_rate on that single signal, on 60-s windows of the radar step; the H10 rate of the same window beside it.
Also the share of the windows each (beam, bin) gets within 5 /min, and its cardiac SNR at the H10 rate."""
import torch  # noqa: F401  (before numpy on this PC)
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from radarpipe.bpstudy.sp import h10_reference
from radarpipe.dsp import angle, heart_rate
from radarpipe.dsp.filters import bandpass
from radarpipe.spbench import adc

FS, WIN = 200.0, 60.0


def main(name="20261103_Farchan_lan1"):
    f = Path("recordings/5min") / name
    c = adc.range_variants(f, names=("D0",))["D0"]
    cfg = adc.recording(f).config
    Wb = angle.beam_weights(cfg.tx_order, cfg.rx_channels, heart_rate.SP4_DIRECTIONS)
    ref = h10_reference(f)
    rows = []
    for s in range(int(85 * FS), len(c["rF"]) - int(WIN * FS), int(WIN * FS)):
        x = c["rF"][s:s + int(WIN * FS)].astype(np.complex128)
        beats = ref[(ref.t >= s / FS) & (ref.t < s / FS + WIN)]
        h10 = 60000.0 / beats.rr_ms.mean()
        xb = np.einsum("fcb,cd->fdb", x, Wb)                               # [frames, beams, bins]
        for k in range(xb.shape[2]):
            D = heart_rate.body_signals(xb[:, :, k:k + 1], c["lam"])          # one signal per beam at bin k
            for j, (az, el) in enumerate(heart_rate.SP4_DIRECTIONS):
                d = D[j:j + 1]
                times, scores = heart_rate.score_map(d, FS, heart_rate.RESTING_BAND_HZ, heart_rate.SP1_STFT_S)
                grid = heart_rate.rate_grid(heart_rate.RESTING_BAND_HZ)
                bpm = float(60 * np.median(grid[heart_rate.track(scores, grid)]))
                v = bandpass(np.gradient(d[0]), FS, (0.8, 4.0))
                fr = np.fft.rfftfreq(len(v), 1 / FS)
                p = np.abs(np.fft.rfft(v * np.hanning(len(v)))) ** 2
                near, band = np.abs(fr - h10 / 60) <= 0.08, (fr >= 0.8) & (fr <= 3.0)
                rows.append({"t0": s / FS, "az": az, "el": el, "range_m": float(c["r"][k]), "radar": bpm, "h10": h10,
                             "err": abs(bpm - h10), "snr_db": 10 * np.log10(p[near].sum() / (p[band & ~near].sum() + 1e-30))})
        print(f"t0 {s / FS:.0f} s done, H10 {h10:.1f}", flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(Path("results/spbench") / f"scan_{name}.csv", index=False)
    G = D.groupby(["az", "el", "range_m"]).agg(mae=("err", "mean"), within5=("err", lambda e: (e <= 5).mean()),
                                               snr_db=("snr_db", "mean")).reset_index()
    pd.set_option("display.width", 200)
    print("best (beam, bin) by MAE vs H10:")
    print(G.sort_values("mae").head(12).round(2).to_string(index=False))
    print("\nbest by cardiac SNR at the H10 rate:")
    print(G.sort_values("snr_db", ascending=False).head(8).round(2).to_string(index=False))
    print("\nshare of (beam, bin) with MAE <= 5:", round(float((G.mae <= 5).mean()), 3))


if __name__ == "__main__":
    main(*sys.argv[1:])
