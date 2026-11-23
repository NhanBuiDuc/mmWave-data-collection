"""Round 2 of the signal-processing bench (estimator stage, D0 range cube): the round-1 changes that passed on SELECT,
their combinations, wider body spans, and three new scoring ideas (breathing-harmonic notch, 3rd harmonic, product
fusion). Same windows, reference and adoption rule as bench.py.

python -m radarpipe.spbench.bench2 [round] -> results/spbench/windows<round>.csv, summary<round>.csv (round 2, 3, 4, 6, 9 .. 17)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from radarpipe.bpstudy.sp import h10_reference
from radarpipe.spbench import adc, est
from radarpipe.spbench.bench import CONFIRM, FS, OUT, SELECT, STEP_S, WIN_S

S3 = {"spread_m": 0.141}
VARIANTS = {"E0": {}, "spread3": S3, "spread4": {"spread_m": 0.188}, "spread5": {"spread_m": 0.234},
            "spread_all": {"spread_m": 0.40},
            "s3+stft6": S3 | {"stft_s": 6.0}, "s3+jump40": S3 | {"jump": 40.0}, "s3+stft6+jump40": S3 | {"stft_s": 6.0, "jump": 40.0},
            "s3+stft4": S3 | {"stft_s": 4.0}, "s3+notch": S3 | {"resp_notch": True}, "s3+harm3": S3 | {"harm3": 0.25},
            "s3+logfusion": S3 | {"fusion": "log"}, "s3+harm0.75": S3 | {"harm": 0.75}, "s3+band0.7-2.0": S3 | {"band": (0.7, 2.0)},
            "s3+jump25": S3 | {"jump": 25.0}}
S4, S5 = {"spread_m": 0.188}, {"spread_m": 0.234}
SP1 = S3 | {"stft_s": 4.0}                                                 # the round-3 winner
ROUNDS = {"2": VARIANTS,                                                   # round 3: the two winning directions combined
          "3": {"E0": {}, "s3+stft4": S3 | {"stft_s": 4.0}, "s4+stft4": S4 | {"stft_s": 4.0}, "s5+stft4": S5 | {"stft_s": 4.0},
                "s3+stft3": S3 | {"stft_s": 3.0}, "s4+stft5": S4 | {"stft_s": 5.0}, "s5+stft6": S5 | {"stft_s": 6.0},
                "s5+stft5": S5 | {"stft_s": 5.0}, "s4+stft4+jump25": S4 | {"stft_s": 4.0, "jump": 25.0},
                "s4+stft4+hop0.5": S4 | {"stft_s": 4.0, "hop_s": 0.5}, "s4+stft4+logfusion": S4 | {"stft_s": 4.0, "fusion": "log"}},
          # round 4: SP1 as the base; channel selection per frame, frames with large motion carry no evidence
          "4": {"E0": {}, "SP1": SP1, "SP1+top50": SP1 | {"topk": 0.5}, "SP1+top25": SP1 | {"topk": 0.25},
                "SP1+motion3": SP1 | {"motion_gate": 3.0}, "SP1+motion2": SP1 | {"motion_gate": 2.0},
                "SP1+top50+motion3": SP1 | {"topk": 0.5, "motion_gate": 3.0}, "SP1+static": SP1 | {"bin": "static"},
                "SP1+s5": SP1 | {"spread_m": 0.234}, "SP1+top50+s5": SP1 | {"topk": 0.5, "spread_m": 0.234}}}


RANGE6 = {"D0+E0": ("D0", {}), "D0+SP1": ("D0", SP1), "half_bw+SP1": ("half_bw", SP1), "tx13+SP1": ("tx13", SP1),
          "half_bw+E0": ("half_bw", {}), "tx13+E0": ("tx13", {})}
ROUNDS["6"] = RANGE6                                                       # round 6: range stage again, SP1 estimator
# round 9: I/Q balance at the ADC; slow-time rate 100 / 50 frames/s (every 2nd / 4th frame, as a lower frame rate
# would record); circle centre refitted every 5 s; analysis rate 50 Hz; mean of E0 and SP1
ROUNDS["9"] = {"D0+SP1": ("D0", SP1), "iq_gs+SP1": ("iq_gs", SP1), "fps100+SP1": ("D0", SP1, 2), "fps50+SP1": ("D0", SP1, 4),
               "SP1+circle_block5": ("D0", SP1 | {"phase": "circle_block"}), "SP1+work50": ("D0", SP1 | {"work_fs": 50.0}),
               "mean(E0,SP1)": ("D0", {"ens": [{}, SP1]}), "D0+E0": ("D0", {})}


# round 10: is the 50-frames/s gain real? every frame offset of the 1-in-4 grid, and 1-in-3 / 1-in-8
ROUNDS["10"] = {"D0+SP1": ("D0", SP1), **{f"fps50o{o}+SP1": ("D0", SP1, 4, o) for o in range(4)},
                "fps66+SP1": ("D0", SP1, 3), "fps25+SP1": ("D0", SP1, 8), "D0+E0": ("D0", {})}


# round 11: a longer history (60 / 90 s ending at the window's end) tracked, only the last 30 s reported (as the
# live view's report_s); windows without that much history are skipped for every config of the round
ROUNDS["11"] = {"D0+SP1": ("D0", SP1), "SP1+hist60": ("D0", SP1 | {"hist_s": 60.0, "report_s": 30.0}),
                "SP1+hist90": ("D0", SP1 | {"hist_s": 90.0, "report_s": 30.0}),
                "E0+hist90": ("D0", {"hist_s": 90.0, "report_s": 30.0}), "D0+E0": ("D0", {})}


# round 12: angle domain. 15 beams (azimuth -20..20 deg step 10, elevation -10/0/10) steered with the board's
# virtual-array geometry and RX sign table (dsp.angle.virtual_array); demodulated per beam x bin like the channels
ROUNDS["12"] = {"D0+SP1": ("D0", SP1), "SP1+beams15": ("D0", SP1 | {"beams": "grid15"}),
                "SP1+beams15+channels": ("D0", SP1 | {"beams": "grid15", "with_channels": True}),
                "SP1+beams_az7": ("D0", SP1 | {"beams": "az7"}), "D0+E0": ("D0", {})}


SP2 = SP1 | {"beams": "grid15", "with_channels": True}                    # the round-12 winner
# round 13: the beam grid around SP2
ROUNDS["13"] = {"D0+SP1": ("D0", SP1), "SP2": ("D0", SP2), "SP2 grid35": ("D0", SP2 | {"beams": "grid35"}),
                "SP2 fine25": ("D0", SP2 | {"beams": "fine25"}), "SP2 az7": ("D0", SP2 | {"beams": "az7"}),
                "SP2 s4": ("D0", SP2 | {"spread_m": 0.188}), "D0+E0": ("D0", {})}
SP3 = SP2 | {"beams": "grid35"}                                           # the round-13 winner
# round 14: the limits of the beam grid around SP3
ROUNDS["14"] = {"SP3": ("D0", SP3), "SP3 grid63": ("D0", SP3 | {"beams": "grid63"}),
                "SP3 beams only": ("D0", SP3 | {"with_channels": False}), "SP3 top50": ("D0", SP3 | {"topk": 0.5}),
                "D0+SP1": ("D0", SP1), "D0+E0": ("D0", {})}
BEAM_GRIDS = {"grid63": [(a, e) for a in (-40, -30, -20, -10, 0, 10, 20, 30, 40) for e in (-30, -20, -10, 0, 10, 20, 30)],
              "grid15": [(a, e) for a in (-20, -10, 0, 10, 20) for e in (-10, 0, 10)],
              "az7": [(a, 0) for a in (-30, -20, -10, 0, 10, 20, 30)],
              "grid35": [(a, e) for a in (-30, -20, -10, 0, 10, 20, 30) for e in (-20, -10, 0, 10, 20)],
              "fine25": [(a, e) for a in (-10, -5, 0, 5, 10) for e in (-10, -5, 0, 5, 10)]}


def beam_weights(cfg, kind: str) -> np.ndarray:
    from radarpipe.dsp import angle
    pos, corr = angle.virtual_array(cfg.tx_order, cfg.rx_channels)
    dirs = BEAM_GRIDS[kind]
    W = []
    for az, el in dirs:
        a, e = np.radians(az), np.radians(el)
        steer = np.exp(1j * np.pi * (pos[:, 0] * np.sin(a) * np.cos(e) + pos[:, 1] * np.sin(e)))
        W.append(np.conj(steer) * corr / len(pos))
    return np.array(W).T.astype(np.complex128)                             # [ch, beam]


SP4 = SP3 | {"beams": "grid63"}                                           # the round-14 winner
# round 15: short windows (the live view reports after 10-20 s): the last 10 / 20 s of every 30-s window, each with
# the H10 rate of that same span
ROUNDS["15"] = {f"{n} {w}s": ("D0", kw | {"win_s": float(w)}) for w in (10, 20) for n, kw in (("E0", {}), ("SP1", SP1), ("SP4", SP4))}
ROUNDS["15"]["D0+E0"] = ("D0", {})
# round 16: the recorder's live view as it runs (recorder/process.py: range FFT with a Hann window, 20-s window, rate =
# median of the last 10 s, 0.8-2.0 Hz) against no window and / or SP1, SP4; reference = H10 over the same last 10 s
LIVE = {"win_s": 20.0, "report_s": 10.0, "ref_s": 10.0}
ROUNDS["16"] = {"live now: hann+E0": ("hann", LIVE), "hann+SP1": ("hann", SP1 | LIVE), "nowindow+E0": ("D0", LIVE),
                "nowindow+SP1": ("D0", SP1 | LIVE), "nowindow+SP4": ("D0", SP4 | LIVE), "D0+E0": ("D0", {})}


# round 17: the beams only on the chest bin +- 1 (3 bins) beside the 12 channels on +- 14 cm: fewer signals, cheaper
ROUNDS["17"] = {"SP4": ("D0", SP4), "SP4 beams+-1bin": ("D0", SP4 | {"beam_bins": 1}), "SP3 beams+-1bin": ("D0", SP3 | {"beam_bins": 1}),
                "SP4 beams+-0bin": ("D0", SP4 | {"beam_bins": 0}), "D0+SP1": ("D0", SP1), "D0+E0": ("D0", {})}

# round 18: every chain reads the heart rate ~1 /min low against the H10 (median, 9 of 10 recordings; without the
# derivative -6.8 /min, without the 2nd harmonic ~0): the falling spectrum pulls the peak low. The magnitude spectrum
# is multiplied by f^tilt (tilt 1 = the 2nd derivative) before the scoring.
# Tilt 0.5-1.5 (windows18.csv, kept): far worse, the boosted 2nd harmonic pulls the track up (select SP1 2.11 -> 7.86).
# Round 18b: the 2nd-harmonic term stays for tracking, the rate is then re-placed on the fundamental's own peak.
ROUNDS["18"] = {**{f"SP1 tilt{t:g}": ("D0", SP1 | {"tilt": t}) for t in (0.5, 1.0, 1.5)},
                **{f"SP4 tilt{t:g}": ("D0", SP4 | {"tilt": t}) for t in (0.5, 1.0)},
                "SP4": ("D0", SP4), "D0+SP1": ("D0", SP1), "D0+E0": ("D0", {})}
ROUNDS["18b"] = {**{f"SP1 refine{r:g}": ("D0", SP1 | {"refine": r}) for r in (2.0, 4.0)},
                 **{f"SP4 refine{r:g}": ("D0", SP4 | {"refine": r}) for r in (2.0, 4.0)},
                 "SP4": ("D0", SP4), "D0+SP1": ("D0", SP1), "D0+E0": ("D0", {})}

# round 19: breathing harmonics leak into the heart band; the breathing's spatial pattern over the signals (principal
# component(s) of the 0.1-0.5 Hz band) is projected out of every signal before the heart-rate scoring
ROUNDS["19"] = {"SP1 null1": ("D0", SP1 | {"resp_null": 1}), "SP1 null2": ("D0", SP1 | {"resp_null": 2}),
                "SP4 null1": ("D0", SP4 | {"resp_null": 1}), "SP4": ("D0", SP4), "D0+SP1": ("D0", SP1), "D0+E0": ("D0", {})}

# round 20 (survey 04/11): |s''| of the raw complex signal (Iwata et al. 2024) and the higher-harmonic autocorrelation
# pseudo-spectrum (NLHS, Shimomura et al. 2025, on an IWR6843AOP); from this round on the three sessions of 04/11
# (Ha, Phuc, Minh) are confirmation recordings too (NEW_CONFIRM)
ROUNDS["20"] = {"SP1 s2mag": ("D0", SP1 | {"phase": "s2mag", "deriv": False}),
                "SP1 s2mag harm1": ("D0", SP1 | {"phase": "s2mag", "deriv": False, "harm": 1.0}),
                "SP1 nlhs6": ("D0", SP1 | {"nlhs": 6, "deriv2": True, "high_hz": 11.0}),
                "SP1 nlhs12 fs50": ("D0", SP1 | {"nlhs": 12, "deriv2": True, "work_fs": 50.0, "high_hz": 22.0}),
                "SP4": ("D0", SP4), "D0+SP1": ("D0", SP1), "D0+E0": ("D0", {})}
# round 21: |s''| saw Phuc's heartbeat (18.6 -> 6.8) but was a little worse on the select set: |s''| of the body's
# channels added as more signals beside the velocities of SP1 / SP4, and |s''| of the steered beams
ROUNDS["21"] = {"SP1 + s2mag": ("D0", SP1 | {"add_s2mag": True}), "SP4 + s2mag": ("D0", SP4 | {"add_s2mag": True}),
                "SP4 s2mag": ("D0", SP4 | {"phase": "s2mag", "deriv": False}),
                "SP1 s2mag": ("D0", SP1 | {"phase": "s2mag", "deriv": False}),
                "SP4": ("D0", SP4), "D0+SP1": ("D0", SP1), "D0+E0": ("D0", {})}
# round 22: SP4 + |s''| adopted on round 21 (select 2.01 -> 1.77, confirm 6.99 -> 6.08) but pulled low on Nghi
# (1.97 -> 2.79): |s''| is a magnitude, breathing modulates it and its harmonics (48, 60, 75 /min at 12 /min) sit in
# the heart band. Fixes on the |s''| rows only: breathing-harmonic notch, division by the < 0.7 Hz envelope, lower weight
SP5 = SP4 | {"add_s2mag": True}
ROUNDS["22"] = {"SP5 s2notch": ("D0", SP5 | {"s2_notch": True}), "SP5 s2norm": ("D0", SP5 | {"s2_norm": True}),
                "SP5 s2norm+notch": ("D0", SP5 | {"s2_norm": True, "s2_notch": True}), "SP5 s2w0.5": ("D0", SP5 | {"s2_w": 0.5}),
                "SP5": ("D0", SP5), "SP4": ("D0", SP4), "D0+E0": ("D0", {})}
NEW_CONFIRM = [Path("recordings/5min") / n for n in ("20261104_Ha_lan1", "20261104_Phuc_lan1", "20261104_Minh_lan1")]


def _estimate(x, c, fs, kw):
    if "ens" in kw:
        return float(np.nanmean([est.estimate(x, c["r"], c["lam"], fs, **k)[0] for k in kw["ens"]])), np.nan
    return est.estimate(x, c["r"], c["lam"], fs, **kw)


def run_recording(folder: Path, role: str, variants=VARIANTS) -> pd.DataFrame:
    ref = h10_reference(folder)
    pairs = {n: (v + (1, 0))[:4] if isinstance(v, tuple) else ("D0", v, 1, 0) for n, v in variants.items()}
    cubes = adc.range_variants(folder, names=tuple(sorted({p[0] for p in pairs.values()})))
    cfg = adc.recording(folder).config
    for n, (rv, kw, dec, off) in list(pairs.items()):
        if isinstance(kw.get("beams"), str):
            pairs[n] = (rv, kw | {"beams": beam_weights(cfg, kw["beams"])}, dec, off)
    rows = []
    W, step = int(WIN_S * FS), int(STEP_S * FS)
    first = int(max([kw.get("hist_s", 0) for _, kw, _, _ in pairs.values()] + [WIN_S]) * FS) - W
    for s in range(first, min(len(c["rF"]) for c in cubes.values()) - W + 1, step):
        t0 = s / FS
        beats = ref[(ref.t >= t0) & (ref.t < t0 + WIN_S)]
        if len(beats) < 10:
            continue
        h10 = 60000.0 / beats.rr_ms.mean()
        for name, (rv, kw, dec, off) in pairs.items():
            c = cubes[rv]
            ref_hr = h10
            if kw.get("win_s"):                                            # round 15: the last win_s s only, own reference
                ws = kw.get("ref_s", kw["win_s"])                          # (round 16: reference over the last ref_s s)
                b2 = ref[(ref.t >= t0 + WIN_S - ws) & (ref.t < t0 + WIN_S)]
                if len(b2) < max(5, int(0.3 * ws)):
                    continue
                ref_hr = 60000.0 / b2.rr_ms.mean()
            try:
                h = int(kw.get("hist_s", 0) * FS) - W if kw.get("hist_s") else 0
                if kw.get("win_s"):
                    h = int(kw["win_s"] * FS) - W
                k = {a: b for a, b in kw.items() if a not in ("hist_s", "win_s", "ref_s")}
                bpm, conf = _estimate(c["rF"][s - h + off:s + W:dec], c, FS / dec, k)
            except (ValueError, np.linalg.LinAlgError):
                bpm, conf = np.nan, np.nan
            rows.append({"recording": folder.name, "role": role, "t0": t0, "config": name, "h10": ref_hr, "radar": bpm,
                         "conf": conf, "abs_err": abs(bpm - ref_hr) if np.isfinite(bpm) else np.nan})
    return pd.DataFrame(rows)


def summarise(D: pd.DataFrame, ref: str = "E0") -> pd.DataFrame:
    per = D.groupby(["config", "role", "recording"]).abs_err.mean().reset_index()
    S = per.pivot_table(index="config", columns="role", values="abs_err", aggfunc="mean")
    S = S.join(D.assign(ok=D.abs_err <= 5).groupby(["config", "role"]).ok.mean().unstack().add_prefix("within5_"))
    for role in ("select", "confirm"):
        if role in S:
            S[f"d_{role}"] = S[role] - S.loc[ref, role]
    S["adopt"] = (S.get("d_select", 0) < 0) & (S.get("d_confirm", 0) <= 0)
    return S.sort_values("select")


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    rnd = argv[0] if argv else "2"
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"windows{rnd}.csv"
    done = set(pd.read_csv(path).recording) if path.exists() else set()
    confirm = CONFIRM + (NEW_CONFIRM if rnd.isdigit() and int(rnd) >= 20 else [])
    for folder, role in [(f, "select") for f in SELECT] + [(f, "confirm") for f in confirm]:
        if folder.name in done:
            continue
        t = time.time()
        D = run_recording(folder, role, ROUNDS[rnd])
        D.to_csv(path, mode="a", header=not path.exists(), index=False)
        print(f"{folder.name} ({role}): {D.t0.nunique()} windows, {time.time() - t:.0f} s", flush=True)
    S = summarise(pd.read_csv(path), "D0+E0" if rnd in ("6", "9", "10", "11", "12", "13", "14", "15", "16", "17", "18", "18b", "19", "20", "21") else "E0")
    S.to_csv(OUT / f"summary{rnd}.csv")
    pd.set_option("display.width", 200)
    print(S.round(2).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
