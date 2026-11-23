"""Diastolic time on the expiration beats only (no BP read until the stability rule decides). Respiratory sinus
arrhythmia shortens the beat interval in inspiration, so Td = RR - LVET swings with the breath; the Windkessel models
use the session median over all beats. Here per non-overlapping 30-s window: refined marks (run_beat_refine.py 'env'),
per-beat RR of plausible consecutive pairs, the breathing phase of the chest (0.1-0.5 Hz displacement of the chest bin,
mean of its 12 channels, Hilbert; the chest moving away from the radar = displacement rising = expiration), LVET of the
matching window of 25_cardiac_timing_refined (ok windows only). Per session: Td_all = median(RR) - LVET and
Td_exp = median(RR of expiration beats) - LVET, medians over windows; halves for the stability.
Rule set before the run: Td_exp replaces Td in the Windkessel models only if its first- vs second-half difference is
smaller than Td_all's (median over sessions) and its halves Spearman is not lower.
-> results/bpfeat/45_td_breath/"""
import torch  # noqa: F401  (before numpy on this PC)
import gc
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import hilbert

sys.path.insert(0, str(Path(__file__).parent))
import run_beat_refine as rb  # noqa: E402
import run_cardiac_timing as ct  # noqa: E402
from radarpipe.bpstudy import data  # noqa: E402
from radarpipe.dsp.filters import bandpass  # noqa: E402
from radarpipe.spbench import adc, est  # noqa: E402
from radarpipe.spbench.bench2 import beam_weights  # noqa: E402

OUT = Path("results/bpfeat/45_td_breath")
CTR = Path("results/bpfeat/25_cardiac_timing_refined/windows.csv")


def run_session(folder: Path, L: pd.DataFrame) -> pd.DataFrame:
    data.CHUNK = min(data.CHUNK, 250)
    c = data.cube(folder)
    rF, inv, fs, lam, r = c["rF"], c["invalid"], float(c["fs"]), float(c["lam"]), c["rBins"]
    del c
    W = beam_weights(adc.recording(folder).config, "grid63")
    N = int(ct.WIN_S * fs)
    rows = []
    for name, f0, f1 in ct.seated_steps(folder):
        for s0 in range(f0, min(f1, len(rF)) - N + 1, N):
            t0 = s0 / fs
            lv = L[(L.session == folder.name) & (np.abs(L.t0_s - t0) < 1) & L.ok]
            x = rF[s0:s0 + N].copy()
            v = ~inv[s0:s0 + N]
            if not len(lv) or v.mean() < 0.9:
                continue
            t = time.time()
            x[~v] = x[v].mean(0)
            M = rb.window(x, r, lam, fs, W)
            if "env" not in M:
                continue
            gate = np.flatnonzero((r >= ct.GATE_M[0]) & (r <= ct.GATE_M[1]))
            b = int(gate[np.argmax(((np.abs(x - x.mean(0)) ** 2).mean((0, 1)))[gate])])
            d = est.signals(x[:, :, b:b + 1], lam, "circle").mean(0)
            br = bandpass(d, fs, (0.1, 0.5))
            exp_ = np.gradient(br) > 0                                     # chest moving away: expiration
            mk = np.sort(M["env"])
            rr = np.diff(mk)
            ok = (rr >= 0.7 * np.median(rr)) & (rr <= 1.3 * np.median(rr))
            mid = ((mk[:-1] + mk[1:]) / 2 * fs).astype(int).clip(0, len(br) - 1)
            lvet = float(lv.lvet_ms.iloc[0])
            rows.append({"session": folder.name, "t0_s": t0, "td_all": 1e3 * np.median(rr[ok]) - lvet,
                         "td_exp": 1e3 * np.median(rr[ok & exp_[mid]]) - lvet if (ok & exp_[mid]).sum() >= 3 else np.nan,
                         "n_exp": int((ok & exp_[mid]).sum()), "n_all": int(ok.sum())})
            print(f"  {folder.name} t0 {t0:6.0f} td all {rows[-1]['td_all']:5.0f} exp {rows[-1]['td_exp']:5.0f}  {time.time() - t:.1f}s",
                  flush=True)
            gc.collect()
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    (OUT / "sessions").mkdir(parents=True, exist_ok=True)
    if argv != ["summary"]:
        L = pd.read_csv(CTR)
        for folder in ct.sessions():
            if argv and not any(a in folder.name for a in argv):
                continue
            f = OUT / "sessions" / f"{folder.name}.csv"
            if not f.exists():
                run_session(folder, L).to_csv(f, index=False)
        return 0
    D = pd.concat([pd.read_csv(p) for p in sorted((OUT / "sessions").glob("*.csv")) if p.stat().st_size > 2])
    rows = []
    for s, g in D.groupby("session"):
        h = g.t0_s <= g.t0_s.median()
        rows.append({"session": s, **{f"{k}{p}": g[sel][k].median() for k in ("td_all", "td_exp")
                                      for p, sel in (("", slice(None)), ("_h1", h), ("_h2", ~h))}})
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "sessions.csv", index=False)
    for k in ("td_all", "td_exp"):
        ok = S[[k + "_h1", k + "_h2"]].dropna()
        print(k, "halves rho", round(stats.spearmanr(ok[k + "_h1"], ok[k + "_h2"])[0], 3), "median |h1 - h2| ms",
              round(float((ok[k + "_h1"] - ok[k + "_h2"]).abs().median()), 1), "n", len(ok))
    print(S.round(0).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
