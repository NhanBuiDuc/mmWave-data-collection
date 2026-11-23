"""Round 17: within-subject BP change from the radar heart rate at each reading.

Every subject-level method predicts one value per subject; the subject's own mean BP (an oracle) would already reach
SBP 2.75 / DBP 1.96 mmHg over the 19 readings, so SBP 2.90 (hr TS gated) is near that ceiling and a further gain needs
the change between the readings of one subject (Manh 98-114, Tin 106-114 mmHg).

Per reading: radar heart rate over READ_S around the reading (spbench SP1 settings, as bpfeat.session_hr chain SP1),
and, for the analysis only, the Polar H10 rate over the same span where there is one.
    1. within-subject association: deviations from the subject's mean, pooled (Pearson r, slope)
    2. leave one subject out: hr TS gated (subject level) + beta * (reading rate - the subject's mean reading rate),
       beta = pooled within-subject slope of the training subjects (0 when fewer than 3 training subjects have a rate
       spread), the same quality gate as hr TS.
    3. comparator without radar: the same + the mean change from the first to the second reading (protocol order).
-> results/bpfeat/20_reading_hr/"""
import torch  # noqa: F401  (before numpy on this PC)
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from run_round5_hr import GATE, IQR_MAX, hr_ts, loso  # noqa: E402

from radarpipe.bpfeat import bench, experiments as E  # noqa: E402
from radarpipe.bpfeat.session_hr import SP1, session_hr  # noqa: E402
from radarpipe.bpstudy import data  # noqa: E402
from radarpipe.bpstudy.sp import h10_reference  # noqa: E402
from radarpipe.spbench import est  # noqa: E402

STUDY = Path("results/bpstudy/study7")
OUT = Path("results/bpfeat/20_reading_hr")
READ_S = 60.0
NAME = {"manh": "Manh", "jeff": "Jeff", "thien": "phuoc_thien", "farchan": "Farchan", "leon": "Leon", "tin": "Tin",
        "yingli": "YingLi"}


def reading_rates(R: pd.DataFrame) -> pd.DataFrame:
    folders = {NAME[p]: f for f, p in E.LABELLED}
    rows = []
    for s, G in R.groupby("subject"):
        c = data.cube(folders[s])
        x = c["rF"].astype(np.complex128)
        x[c["invalid"]] = x[~c["invalid"]].mean(0)
        fs, lam, r = float(c["fs"]), float(c["lam"]), c["rBins"]
        try:
            ref = h10_reference(folders[s])
        except Exception:                                                # no H10 (Manh's session)
            ref = None
        for _, a in G.iterrows():
            lo = int(max(0, (a.t - READ_S / 2) * fs))
            seg = x[lo:lo + int(READ_S * fs)]
            v, q = est.estimate(seg, r, lam, fs, **SP1)
            h10 = np.nan
            if ref is not None:
                b = ref[(ref.t >= a.t - READ_S / 2) & (ref.t < a.t + READ_S / 2)]
                h10 = 60000.0 / b.rr_ms.mean() if len(b) >= 10 else np.nan
            rows.append({"subject": s, "reading_id": a.reading_id, "hr_read": v, "hr_read_conf": q, "h10_read": h10})
    return pd.DataFrame(rows)


def within(R, col, t):
    d = R.dropna(subset=[col]).copy()
    d = d[d.groupby("subject")[col].transform("count") >= 2]
    dx = d[col] - d.groupby("subject")[col].transform("mean")
    dy = d[t] - d.groupby("subject")[t].transform("mean")
    slope = float((dx * dy).sum() / ((dx ** 2).sum() + 1e-12))
    return float(np.corrcoef(dx, dy)[0, 1]), slope, len(d)


def hr_ts_reading(gated=True):
    base = hr_ts(gated=gated)

    def f(tr, te, t):
        y = base(tr, te, t)
        S = tr.groupby("subject").agg(c=("hrq_conf", "first"), q=("hrq_iqr", "first"))
        keep = S[(S.c >= GATE) & (S.q <= IQR_MAX)].index
        d = tr[tr.subject.isin(keep)]
        dx = d.hr_read - d.groupby("subject").hr_read.transform("mean")
        dy = d[t] - d.groupby("subject")[t].transform("mean")
        spread = (d.groupby("subject").hr_read.transform("std") > 0).groupby(d.subject).first().sum()
        beta = float((dx * dy).sum() / ((dx ** 2).sum() + 1e-12)) if spread >= 3 else 0.0
        ok = te.hrq_conf.iloc[0] >= GATE and te.hrq_iqr.iloc[0] <= IQR_MAX
        return y + (beta * (te.hr_read - te.hr_read.mean())).to_numpy(float) if ok else y
    return f


def hr_ts_order(gated=True):
    """Comparator without radar: hr TS gated + the mean half-difference second - first reading of the training subjects
    with two readings (the fixed 5-min protocol: reading 1 at ~1.5 min, reading 2 at ~6 min); Manh's 7 readings: 0."""
    base = hr_ts(gated=gated)

    def f(tr, te, t):
        y = base(tr, te, t)
        two = tr[tr.groupby("subject").reading_id.transform("count") == 2].sort_values(["subject", "reading_id"])
        half = float(two.groupby("subject")[t].apply(lambda v: (v.iloc[1] - v.iloc[0]) / 2).mean())
        if len(te) != 2:
            return y
        return y + np.array([-half, half])
    return f


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    R, _ = bench.reading_table(STUDY, None, None)
    H = {NAME[p]: session_hr(f) for f, p in E.LABELLED}
    R["hrq_bpm"] = R.subject.map(lambda s: H[s]["bpm"])
    R["hrq_conf"] = R.subject.map(lambda s: H[s]["confidence"])
    R["hrq_iqr"] = R.subject.map(lambda s: H[s]["bpm_iqr"])
    R = R.merge(reading_rates(R), on=["subject", "reading_id"])
    R.to_csv(OUT / "readings.csv", index=False)
    print(R[["subject", "reading_id", "t", "sbp", "dbp", "hr_read", "hr_read_conf", "h10_read"]].round(1).to_string())
    for col in ("hr_read", "h10_read"):
        for t in ("sbp", "dbp"):
            rr, b, n = within(R, col, t)
            print(f"within-subject {col} vs {t}: r {rr:+.2f}, slope {b:+.2f} mmHg per /min, {n} readings")
    rows = []
    for name, f in {"median (subjects)": lambda tr, te, t: np.full(len(te), tr.groupby("subject")[t].mean().median()),
                    "hr TS gated": hr_ts(gated=True), "hr TS gated + reading hr": hr_ts_reading(),
                    "hr TS gated + reading order (no radar)": hr_ts_order()}.items():
        for t in ("sbp", "dbp"):
            per, e = loso(R, f, t)
            rows.append({"method": name, "target": t, "loso_mae": float(np.mean(list(per.values()))),
                         **{f"s_{s}": v for s, v in per.items()}})
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "loso7.csv", index=False)
    pd.set_option("display.width", 250)
    print(T.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
