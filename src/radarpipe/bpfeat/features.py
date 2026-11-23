"""Candidate features of one 30-s window (guidelines section 4), from a chosen processing chain. Beat features are the
median over the beats that passed quality (bpfeat.beats); a window without 5 good beats gives NaN for groups A / D.

A  time / morphology (neutral names): cycle_s, beat_amp_um, rise_s, fall_s, max_slope, min_slope, max_d2, width50_s,
   asymmetry (rise / fall), area, beat_corr
B  frequency (cardiac waveform 0.8-8 Hz, displacement 0.8-20 Hz): f0_hz, h2_h1, h3_h1, card_power_db, spec_centroid,
   spec_entropy, spec_bandwidth, hf_ratio_db (8-20 Hz over 0.8-8 Hz)
D  respiration / variability: resp_rate, resp_amp_mm, sdnn_ms, rmssd_ms, amp_cv, morph_var, rsa_ms (IBI modulation at
   the breathing rate), resp_amp_mod (correlation of beat amplitude with the breathing waveform at the beat)
E  signal quality: card_snr_db, phase_coh (mean correlation of the 12 antenna cardiac waveforms at the bin),
   beat_consistency, motion_level (99th / 50th percentile of 0.1-s displacement steps), missing_pct,
   bin_stability_cm (SD over 2-s blocks of the motion bin), unwrap_jumps, usable_beats
C  (ECG-radar timing) is not measurable with the H10 reference here (bpfeat.h10ref).
"""
from __future__ import annotations

import numpy as np
from scipy.signal import welch

from radarpipe.bpfeat import beats as B, core
from radarpipe.dsp import slowtime, vitals
from radarpipe.dsp.filters import bandpass

GROUPS = {
    "A": ("cycle_s", "beat_amp_um", "rise_s", "fall_s", "max_slope", "min_slope", "max_d2", "width50_s", "asymmetry", "area", "beat_corr"),
    "B": ("f0_hz", "h2_h1", "h3_h1", "card_power_db", "spec_centroid", "spec_entropy", "spec_bandwidth", "hf_ratio_db"),
    "D": ("resp_rate", "resp_amp_mm", "sdnn_ms", "rmssd_ms", "amp_cv", "morph_var", "rsa_ms", "resp_amp_mod"),
    "E": ("card_snr_db", "phase_coh", "beat_consistency", "motion_level", "missing_pct", "bin_stability_cm", "unwrap_jumps", "usable_beats"),
}
NAMES = tuple(n for g in GROUPS.values() for n in g)
CHAIN = {"select": "amplitude", "correct": "circle", "separate": "filter"}


def run_chain(x: np.ndarray, r: np.ndarray, lam: float, fs: float, chain: dict = CHAIN) -> dict:
    sel = core.select(x, r, lam, fs, chain["select"])
    cor = core.correct(sel["z"], lam, chain["correct"])
    d = sel["d"] if chain["select"] == "coherence" else cor["d"]
    sep = core.separate(d, fs, chain["separate"])
    if chain.get("mf"):                       # spbench round 6: beats LOCATED on a matched-filtered copy (SP1 rate as
        from scipy.signal import find_peaks   # spacing); shapes and amplitudes still measured on the cardiac waveform
        from radarpipe.spbench import est
        from radarpipe.spbench.beats import matched
        hr = est.estimate(x, r, lam, fs, spread_m=0.141, stft_s=4.0)[0]
        f0 = hr / 60
        if chain["mf"] == "beamshape":        # round 10: the beam-fused waveform IS the cardiac waveform (beats located and
            from radarpipe.spbench.beats import waveforms  # measured on it); sign and scale matched to the single one so
            hr = est.estimate(x, r, lam, fs, spread_m=0.141, stft_s=4.0, beams=chain["beams"], with_channels=True)[0]
            f0 = hr / 60                                   # amplitudes stay in the single waveform's um range
            fz = waveforms(x, r, lam, hr, beams=chain["beams"])["fused"]
            c1 = sep["cardiac"]
            fz = fz * np.sign(np.dot(fz - fz.mean(), c1 - c1.mean()) + 1e-30) * c1.std() / (fz.std() + 1e-30)
            sep = {**sep, "cardiac": fz}
            m = matched(fz, f0)
            pk, _ = find_peaks(m, distance=max(1, int(0.6 / f0 * fs)), prominence=0.3 * np.std(m))
            return {"sel": sel, "cor": cor, "d": d, "sep": sep, "seg": B.segment(fz, fs, f0, peaks=pk)}
        if chain["mf"] in ("fused", "beamfused"):  # rounds 8 / 9: located on the fused waveform of the channels
            from radarpipe.spbench.beats import waveforms  # (+ the steered beams chain["beams"], spbench beats round 7)
            if chain["mf"] == "beamfused":
                hr = est.estimate(x, r, lam, fs, spread_m=0.141, stft_s=4.0, beams=chain["beams"], with_channels=True)[0]
                f0 = hr / 60
            m = matched(waveforms(x, r, lam, hr, beams=chain.get("beams") if chain["mf"] == "beamfused" else None)["fused"], f0)
        else:
            m = matched(sep["cardiac"], f0)
        pk, _ = find_peaks(m, distance=max(1, int(0.6 / f0 * fs)), prominence=0.3 * np.std(m))
        if chain["mf"] in ("fused", "beamfused"):  # the fused waveform's peaks lead / lag the cardiac waveform's: shift by
            c0 = sep["cardiac"] - sep["cardiac"].mean()           # the lag of their cross-correlation (+-0.3 s)
            m0 = m - m.mean()
            L = int(0.3 * fs)
            xc = [np.dot(c0[max(0, k):len(c0) + min(0, k)], m0[max(0, -k):len(m0) - max(0, k)]) for k in range(-L, L + 1)]
            pk = np.clip(pk + (int(np.argmax(xc)) - L), 0, len(c0) - 1)
        seg = B.segment(sep["cardiac"], fs, f0, peaks=pk)
    else:
        seg = B.segment(sep["cardiac"], fs)
    return {"sel": sel, "cor": cor, "d": d, "sep": sep, "seg": seg}


def window_features(x: np.ndarray, r: np.ndarray, lam: float, fs: float, missing: float, chain: dict = CHAIN) -> tuple[dict, dict]:
    out = dict.fromkeys(NAMES, np.nan)
    ch = run_chain(x, r, lam, fs, chain)
    seg, card, resp, d = ch["seg"], ch["sep"]["cardiac"], ch["sep"]["resp"], ch["d"]
    good = [b for b in seg["beats"] if b.get("ok")]
    # E: quality (always)
    b = ch["sel"]["bin"]
    D = np.array([bandpass(core._disp(x[:, a, b], lam), fs, core.CARD_BAND) for a in range(x.shape[1])])
    C = np.corrcoef(D)
    n2 = int(2 * fs)
    gate = core.gate_bins(r)
    blocks = [int(gate[np.argmax(slowtime.moving_power(x[s:s + n2])[gate])]) for s in range(0, len(x) - n2 + 1, n2)]
    step = np.abs(d[int(0.1 * fs):] - d[:-int(0.1 * fs)])
    out.update(card_snr_db=core.cardiac_snr(d, fs), phase_coh=float(np.abs(C[np.triu_indices(len(C), 1)]).mean()),
               beat_consistency=seg["consistency"], motion_level=float(np.percentile(step, 99) / (np.median(step) + 1e-12)),
               missing_pct=100 * missing, bin_stability_cm=float(np.std(blocks) * (r[1] - r[0]) * 100),
               unwrap_jumps=ch["cor"]["jumps"], usable_beats=seg["usable"])
    # B: frequency
    f, p = welch(card, fs, nperseg=min(len(card), int(10 * fs)))
    band = (f >= 0.8) & (f <= 8.0)
    f0 = seg["f0"]
    at = lambda h: p[np.argmin(np.abs(f - h * f0))]
    pb = p[band] / (p[band].sum() + 1e-30)
    cen = float((f[band] * pb).sum())
    fd, pd_ = welch(d, fs, nperseg=min(len(d), int(10 * fs)))
    out.update(f0_hz=f0, h2_h1=float(at(2) / (at(1) + 1e-30)), h3_h1=float(at(3) / (at(1) + 1e-30)),
               card_power_db=float(10 * np.log10(p[band].sum() + 1e-30)), spec_centroid=cen,
               spec_entropy=float(-(pb * np.log(pb + 1e-30)).sum() / np.log(len(pb))),
               spec_bandwidth=float(np.sqrt((((f[band] - cen) ** 2) * pb).sum())),
               hf_ratio_db=float(10 * np.log10(pd_[(fd >= 8) & (fd <= 20)].sum() / (pd_[(fd >= 0.8) & (fd <= 8)].sum() + 1e-30) + 1e-30)))
    # D (respiration always, beat variability with >= 5 good beats)
    rr = vitals.estimate_rate(resp, fs, core.RESP_BAND)
    out.update(resp_rate=rr.bpm, resp_amp_mm=float(np.ptp(resp)))
    if len(good) >= 5:
        g = lambda k: np.array([bb[k] for bb in good])
        rise, fall = g("rise_s"), g("fall_s")
        out.update(cycle_s=float(np.median(g("dur_s"))), beat_amp_um=float(np.median(g("amp")) * 1e3), rise_s=float(np.median(rise)),
                   fall_s=float(np.median(fall)), max_slope=float(np.median(g("max_slope"))), min_slope=float(np.median(g("min_slope"))),
                   max_d2=float(np.median(g("max_d2"))), width50_s=float(np.median(g("width50_s"))),
                   asymmetry=float(np.median(rise / (fall + 1e-9))), area=float(np.median(g("area"))), beat_corr=float(np.median(g("corr"))))
        ibi = np.diff([bb["peak"] for bb in good]) / fs
        ibi = ibi[(ibi > 0.3) & (ibi < 2.0)]
        amp = g("amp")
        tpk = np.array([bb["peak"] for bb in good])
        out.update(sdnn_ms=float(np.std(ibi) * 1e3) if len(ibi) > 2 else np.nan,
                   rmssd_ms=float(np.sqrt(np.mean(np.diff(ibi) ** 2)) * 1e3) if len(ibi) > 3 else np.nan,
                   amp_cv=float(np.std(amp) / (np.mean(amp) + 1e-12)), morph_var=float(1 - np.mean(g("corr"))),
                   resp_amp_mod=float(np.corrcoef(amp, resp[tpk])[0, 1]) if len(amp) > 3 else np.nan)
        if len(ibi) > 6 and rr.freq_hz > 0:                               # RSA: IBI amplitude at the breathing rate
            ti = tpk[1:len(ibi) + 1] / fs
            out["rsa_ms"] = float(2 * np.abs(np.mean((ibi - ibi.mean()) * np.exp(-2j * np.pi * rr.freq_hz * ti))) * 1e3)
    return out, ch
