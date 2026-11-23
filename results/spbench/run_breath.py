"""Breathing-rate bench against a respiration reference from the Polar H10: respiratory sinus arrhythmia (RSA).
Reference per 30-s window: the H10 beats' instantaneous heart rate, resampled at 4 Hz, band 0.1-0.5 Hz, Hann
spectrum peak; used only when the peak is clear (fixed before running: peak / mean of the band >= RSA_MIN = 3).
Radar (D0 range cube, chest bin by moving power, as the heart-rate bench):
    B0   the live view's way: vitals.breathing_and_heart on the principal-vector chest displacement (site_signal)
    B1   multi-signal: the 0.1-0.5 Hz spectrum of every channel x bin within +-14 cm (each demodulated on its own,
         dsp.heart_rate.body_signals), each normalised to its maximum, summed; peak
    B2   B1 with the spectra weighted by their own peak / mean (clear breathers count more)
Rates in breaths / min. Recordings: the 11 of the heart-rate bench."""
import torch  # noqa: F401  (before numpy on this PC)
from pathlib import Path

import numpy as np
import pandas as pd

from radarpipe.bpfeat.h10ref import beat_times
from radarpipe.dsp import heart_rate, slowtime, vitals
from radarpipe.dsp.filters import bandpass
from radarpipe.spbench import adc, est
from radarpipe.spbench.bench import CONFIRM, FS, SELECT, STEP_S, WIN_S

OUT = Path("results/spbench")
BAND, RSA_MIN, NFFT = (0.1, 0.5), 3.0, 8192


def peak(f, p):
    band = (f >= BAND[0]) & (f <= BAND[1])
    k = int(np.argmax(np.where(band, p, 0)))
    return 60 * f[k], float(p[k] / (p[band].mean() + 1e-30))


def rsa_rate(beats: np.ndarray, t0: float):
    b = beats[(beats >= t0) & (beats < t0 + WIN_S)]
    if len(b) < 15:
        return np.nan, 0.0
    hr = 60 / np.diff(b)
    tt = np.arange(t0, t0 + WIN_S, 0.25)
    x = np.interp(tt, b[1:], hr)
    x = bandpass(x - x.mean(), 4.0, BAND)
    f = np.fft.rfftfreq(NFFT, 0.25)
    return peak(f, np.abs(np.fft.rfft(x * np.hanning(len(x)), NFFT)) ** 2)


def radar_rates(x: np.ndarray, r: np.ndarray, lam: float):
    b = est.chest_bin(x, r, "motion")
    d0 = slowtime.site_signal(x[:, :, b], lam)[3]
    out = {"B0 live": vitals.breathing_and_heart(d0, FS).breath.bpm}
    sp = max(1, int(round(0.141 / (r[1] - r[0]))))
    D = heart_rate.body_signals(x[:, :, max(0, b - sp):b + sp + 1], lam)
    D = bandpass(D, FS, BAND)[:, ::20]                                    # 10 Hz is plenty for breathing
    f = np.fft.rfftfreq(NFFT, 1 / 10.0)
    P = np.abs(np.fft.rfft(D * np.hanning(D.shape[1]), NFFT, axis=1)) ** 2
    band = (f >= BAND[0]) & (f <= BAND[1])
    Pn = P / (P[:, band].max(1, keepdims=True) + 1e-30)
    out["B1 multi-signal"] = peak(f, Pn.sum(0))[0]
    w = Pn[:, band].max(1) / (Pn[:, band].mean(1) + 1e-30)
    out["B2 multi-signal weighted"] = peak(f, (w[:, None] * Pn).sum(0))[0]
    return out


def main():
    rows = []
    for folder, role in [(f, "select") for f in SELECT] + [(f, "confirm") for f in CONFIRM]:
        beats = beat_times(folder)
        c = adc.range_variants(folder, names=("D0",))["D0"]
        W, step = int(WIN_S * FS), int(STEP_S * FS)
        for s in range(0, len(c["rF"]) - W + 1, step):
            t0 = s / FS
            ref, clear = rsa_rate(beats, t0)
            if not np.isfinite(ref) or clear < RSA_MIN:
                continue
            try:
                rates = radar_rates(c["rF"][s:s + W].astype(np.complex128), c["r"], c["lam"])
            except (ValueError, np.linalg.LinAlgError):
                continue
            for k, v in rates.items():
                rows.append({"recording": folder.name, "role": role, "t0": t0, "method": k, "rsa": ref,
                             "rsa_clear": clear, "radar": v, "abs_err": abs(v - ref)})
        print(folder.name, "done", flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(OUT / "breath.csv", index=False)
    per = D.groupby(["method", "role", "recording"]).abs_err.mean().reset_index()
    S = per.pivot_table(index="method", columns="role", values="abs_err", aggfunc="mean")
    S["within2_all"] = D.assign(ok=D.abs_err <= 2).groupby("method").ok.mean()
    S["windows"] = D.groupby("method").size()
    pd.set_option("display.width", 200)
    print(S.round(2).to_string())
    print(D.groupby(["method", "recording"]).abs_err.mean().unstack(0).round(2).to_string())


if __name__ == "__main__":
    main()
