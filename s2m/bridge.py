"""Bridge to the deployed v8.2 code (hand-over, read only): import path, labels, model paths, B1 session reading.

The deployed package `fivemin` lives in the hand-over folder; it is imported from there unchanged. Two things the
deployed code expects from its Linux project tree are provided here:
  * the 15 training labels (only used for the centre `cen` = mean label, PDF B.2), patched into final_v8._labels;
  * the model folder and choices file (hand-over weights/v8.2 and configs/choices_v82.json).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HANDOVER = Path(r"D:\MMWAVE\hand-over\04- Deep Learning Models")
SOURCE = HANDOVER / "source_code"
MODELS = HANDOVER / "weights" / "v8.2"
CHOICES = HANDOVER / "configs" / "choices_v82.json"
B1_ROOT = Path(__file__).resolve().parents[1] / "recordings" / "b1"

FS = 200
BYTES_PER_FRAME = 49152
# the 9 radar positions of Protocol B1 (copy of src/radarpipe/recorder/plan.py B1_POINTS): X = radar-to-chest distance,
# Y = left-right offset (+ = the participant's right), cm
B1_POINTS = {"P1": (47.5, -5.0), "P2": (47.5, 0.0), "P3": (47.5, 5.0),
             "P4": (50.0, -5.0), "P5": (50.0, 0.0), "P6": (50.0, 5.0),
             "P7": (52.5, -5.0), "P8": (52.5, 0.0), "P9": (52.5, 5.0)}

# PDF B.2: one label per training person (mean of Omron 1 and Omron 2), the 15 people of the deployed models
LABELS15 = {"bao": (108, 73), "chengchun": (107.5, 75), "farchan": (109.5, 80), "ha": (113, 67), "hung": (108, 67.5),
            "jeff": (106, 68), "leon": (106.5, 69.5), "manh": (100.5, 60.5), "minh": (111, 73.5), "phat": (123, 77.5),
            "phuc": (123.5, 81), "phuoc_thien": (109, 68), "samchen": (146.5, 110), "tin": (110, 74.5), "yingli": (102, 68.5)}


def setup():
    """Put the hand-over `fivemin` on the path and patch the label table. Returns (V8, V81, V82)."""
    if str(SOURCE) not in sys.path:
        sys.path.insert(0, str(SOURCE))
    from fivemin import final_v8 as V8, final_v81 as V81, final_v82 as V82

    def _labels():
        return pd.DataFrame([dict(subject=k, sbp=v[0], dbp=v[1], complete=True) for k, v in LABELS15.items()])
    V8._labels = _labels
    return V8, V81, V82


def predictor(dev="cpu"):
    V8, V81, V82 = setup()
    return V82.Predictor82(model_dir=MODELS, dev=dev, choices=json.load(open(CHOICES)))


# ----------------------------------------------------------------------------------------------- B1 (9 points) sessions
def b1_sessions() -> list[str]:
    return sorted(d.name for d in B1_ROOT.iterdir() if (d / "steps.csv").exists())


def b1_steps(session: str) -> pd.DataFrame:
    """Radar steps of a B1 session with their point (P1..P9) and the Omron readings just before / after each."""
    d = B1_ROOT / session
    st = pd.read_csv(d / "steps.csv")
    bp = pd.read_csv(d / "bp_readings.csv").dropna(subset=["sbp", "dbp"]).sort_values("t_end_s")
    rad = st[st.type == "radar"].copy()
    rad["point"] = rad.name.str.extract(r"(P[1-9])$")[0]
    before, after = [], []
    for _, r in rad.iterrows():
        b = bp[bp.t_end_s <= r.t_start_s + 1]
        a = bp[bp.t_start_s >= r.t_end_s - 1]
        before.append(b.iloc[-1] if len(b) else None)
        after.append(a.iloc[0] if len(a) else None)
    rad["sbp_before"] = [b.sbp if b is not None else np.nan for b in before]
    rad["dbp_before"] = [b.dbp if b is not None else np.nan for b in before]
    rad["sbp_after"] = [a.sbp if a is not None else np.nan for a in after]
    rad["dbp_after"] = [a.dbp if a is not None else np.nan for a in after]
    rad["sbp_ref"] = rad[["sbp_before", "sbp_after"]].mean(1)
    rad["dbp_ref"] = rad[["dbp_before", "dbp_after"]].mean(1)
    return rad.reset_index(drop=True)


def read_measurement(session: str, frame0: int, L: int):
    """(L*200, 24576) int16 raw ADC from absolute frame `frame0` + invalid flags (PDF A.2, A.4): one seek + one read."""
    d = B1_ROOT / session
    n = int(L * FS)
    with open(d / "adc_data.bin", "rb") as f:
        f.seek(frame0 * BYTES_PER_FRAME)
        buf = f.read(n * BYTES_PER_FRAME)
    assert len(buf) == n * BYTES_PER_FRAME, "beyond the recording"
    adc = np.frombuffer(buf, dtype=np.int16).reshape(n, BYTES_PER_FRAME // 2)
    clk = pd.read_csv(d / "frame_clock.csv")
    present = np.zeros(n, bool)
    f = clk.frame.to_numpy() - frame0
    ok = (f >= 0) & (f < n)
    present[f[ok]] = True
    inv = np.zeros(n, bool)
    bad = clk.frame[clk.missing_bytes > 0].to_numpy() - frame0
    inv[bad[(bad >= 0) & (bad < n)]] = True
    zero = ~np.any(adc != 0, axis=1)
    return adc, inv, dict(absent_from_clock=int((~present).sum()), all_zero=int(zero.sum()), invalid=int(inv.sum()))
