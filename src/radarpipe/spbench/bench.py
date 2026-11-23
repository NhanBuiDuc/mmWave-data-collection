"""One step changed at a time against D0 (range stage) + EST0 (estimator), per 30-s window (step 10 s), against the
Polar H10 (60000 / mean RR of the window's beats, beat time = packet arrival - REPORT_DELAY_S; >= 10 beats).

    SELECT   the recordings the project's chain was chosen on before (6 Data Recorder people of 15/10 + Jeff)
    CONFIRM  recordings never used for any signal-processing choice (Farchan, Leon, Tin, YingLi, 03/11)
Rule fixed before running: a change is adopted only if it lowers the mean per-recording MAE on SELECT and does not
raise it on CONFIRM.

python -m radarpipe.spbench.bench  -> results/spbench/windows.csv (appended per recording), summary.csv
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from radarpipe.bpstudy.sp import h10_reference
from radarpipe.spbench import adc, est

OUT = Path("results/spbench")
WIN_S, STEP_S, FS = 30.0, 10.0, 200.0
SELECT = sorted(Path("recordings/datarec/BP_RawADC_v2_candidate").glob("*_IWR6843AOP_BP_RawADC_v2_candidate")) + \
    [Path("recordings/5min/20261102_Jeff_lan1")]
CONFIRM = [Path("recordings/5min") / n for n in ("20261103_Farchan_lan1", "20261103_Leon_lan1", "20261103_Tin_lan1",
                                                 "20261103_YingLi_lan1")]
EST_VARIANTS = {"E0": {}, "spread0": {"spread_m": 0.0}, "spread2": {"spread_m": 0.094}, "spread3": {"spread_m": 0.141},
                "bin_static": {"bin": "static"}, "stft6": {"stft_s": 6.0}, "stft12": {"stft_s": 12.0},
                "stft16": {"stft_s": 16.0}, "harm0": {"harm": 0.0}, "harm1": {"harm": 1.0}, "jump5": {"jump": 5.0},
                "jump40": {"jump": 40.0}, "displacement": {"deriv": False}, "dacm": {"phase": "dacm"},
                "phase_raw": {"phase": "raw"}, "norm_sum": {"norm": "sum"}}


def configs():
    """(name, range variant, estimator kwargs): every range variant with EST0, every estimator variant on D0."""
    out = [(f"range:{n}", n, {}) for n in adc.VARIANTS]
    out += [(f"est:{n}", "D0", kw) for n, kw in EST_VARIANTS.items() if n != "E0"]
    return out


def run_recording(folder: Path, role: str) -> pd.DataFrame:
    ref = h10_reference(folder)
    cubes = adc.range_variants(folder)
    rows = []
    W, step = int(WIN_S * FS), int(STEP_S * FS)
    T = min(len(c["rF"]) for c in cubes.values())
    for s in range(0, T - W + 1, step):
        t0 = s / FS
        beats = ref[(ref.t >= t0) & (ref.t < t0 + WIN_S)]
        if len(beats) < 10:
            continue
        h10 = 60000.0 / beats.rr_ms.mean()
        for name, rv, kw in configs():
            c = cubes[rv]
            try:
                bpm, conf = est.estimate(c["rF"][s:s + W], c["r"], c["lam"], FS, **kw)
            except (ValueError, np.linalg.LinAlgError):
                bpm, conf = np.nan, np.nan
            rows.append({"recording": folder.name, "role": role, "t0": t0, "config": name, "h10": h10, "radar": bpm,
                         "conf": conf, "abs_err": abs(bpm - h10) if np.isfinite(bpm) else np.nan})
    return pd.DataFrame(rows)


def summarise(D: pd.DataFrame) -> pd.DataFrame:
    per = D.groupby(["config", "role", "recording"]).abs_err.mean().reset_index()
    S = per.pivot_table(index="config", columns="role", values="abs_err", aggfunc="mean")
    w5 = D.assign(ok=D.abs_err <= 5).groupby(["config", "role"]).ok.mean().unstack()
    S = S.join(w5.add_prefix("within5_"))
    for role in ("select", "confirm"):
        if role in S:
            S[f"d_{role}"] = S[role] - S.loc["range:D0", role]
    S["adopt"] = (S.get("d_select", 0) < 0) & (S.get("d_confirm", 0) <= 0)
    return S.sort_values("select")


def main(argv=None) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "windows.csv"
    done = set(pd.read_csv(path).recording) if path.exists() else set()
    for folder, role in [(f, "select") for f in SELECT] + [(f, "confirm") for f in CONFIRM]:
        if folder.name in done:
            continue
        t = time.time()
        D = run_recording(folder, role)
        D.to_csv(path, mode="a", header=not path.exists(), index=False)
        print(f"{folder.name} ({role}): {D.t0.nunique()} windows, {time.time() - t:.0f} s", flush=True)
    S = summarise(pd.read_csv(path))
    S.to_csv(OUT / "summary.csv")
    pd.set_option("display.width", 200)
    print(S.round(2).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
