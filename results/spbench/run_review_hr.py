"""The review program's heart-rate curve (recorder/timeline.compute: one chest bin for the session, 20-s windows
every 5 s, median of the last 10 s) against the Polar H10 over the same last 10 s, with the estimator of the
timeline (E0, chest bin +- 1) and the spbench chains SP1 / SP4 on the same channels. 5-minute sessions with an H10."""
import torch  # noqa: F401  (before numpy on this PC)
from pathlib import Path

import numpy as np
import pandas as pd

from radarpipe.bpstudy.sp import h10_reference
from radarpipe.dsp import angle, heart_rate, slowtime
from radarpipe.recorder import timeline as TL
from radarpipe.recorder.process import GATE_M, LOSS_LIMIT
from radarpipe.recorder.store import load_session

SESSIONS = [Path("recordings/5min") / n for n in ("20261102_Jeff_lan1", "20261103_Farchan_lan1", "20261103_Leon_lan1",
                                                  "20261103_Tin_lan1", "20261103_YingLi_lan1")]
OUT = Path("results/spbench")


def main():
    rows = []
    for f in SESSIONS:
        session = load_session(f)
        cfg = session.config
        fs, lam = cfg.frame_rate_hz, cfg.wavelength_m
        channels, first, lost = TL.chest_channels(session)
        lo, hi = cfg.bin_gate(*GATE_M)
        use = np.zeros(len(channels), bool)
        for row in TL.radar_rows(session):
            use[int(row["frame_start"]):int(row["frame_end"])] = True
        if not use.any():
            use[:] = True
        power = slowtime.moving_power(channels[use])
        inside = np.arange(max(lo, first + 1), min(hi, first + channels.shape[2] - 2) + 1) - first
        b = int(inside[np.argmax(power[inside])])
        sp = heart_rate.sp1_spread(cfg.range_resolution_m)
        W = angle.beam_weights(cfg.tx_order, cfg.rx_channels, heart_rate.SP4_DIRECTIONS)
        ref = h10_reference(f)
        window, hop = int(TL.RATE_WINDOW_S * fs), int(TL.RATE_STEP_S * fs)
        for s in range(0, len(channels) - window + 1, hop):
            if lost[s:s + window].mean() > LOSS_LIMIT:
                continue
            t1 = (s + window) / fs
            beats = ref[(ref.t >= t1 - TL.RATE_REPORT_S) & (ref.t < t1)]
            if len(beats) < 5:
                continue
            h10 = 60000.0 / beats.rr_ms.mean()
            win = channels[s:s + window]
            body = win[:, :, max(0, b - sp):b + sp + 1]
            est = {"E0 (timeline)": heart_rate.estimate(win[:, :, b - 1:b + 2], fs, lam, report_s=TL.RATE_REPORT_S,
                                                         band=heart_rate.RESTING_BAND_HZ),
                   "SP1": heart_rate.estimate(body, fs, lam, report_s=TL.RATE_REPORT_S, band=heart_rate.RESTING_BAND_HZ,
                                              stft_s=heart_rate.SP1_STFT_S),
                   "SP4": heart_rate.estimate(body, fs, lam, report_s=TL.RATE_REPORT_S, band=heart_rate.RESTING_BAND_HZ,
                                              stft_s=heart_rate.SP1_STFT_S, extra=np.einsum("fcb,cd->fdb", body, W))}
            for k, e in est.items():
                if e is not None:
                    rows.append({"session": f.name, "chain": k, "t_s": t1, "radar": e.bpm, "h10": h10,
                                 "abs_err": abs(e.bpm - h10)})
        print(f.name, "done", flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(OUT / "review_hr.csv", index=False)
    P = D.groupby(["chain", "session"]).abs_err.mean().unstack(0)
    P.loc["MEAN"] = P.mean()
    P.loc["MEAN w/o Farchan"] = P.drop(index=[i for i in P.index if "Farchan" in i or i == "MEAN"]).mean()
    P.loc["share <= 5 bpm"] = D.assign(ok=D.abs_err <= 5).groupby("chain").ok.mean()
    pd.set_option("display.width", 200)
    print(P.round(2).to_string())


if __name__ == "__main__":
    main()
