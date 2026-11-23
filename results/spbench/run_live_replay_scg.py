"""What the live view should show with the SCG chain (live_replay_SCG.csv, run_live_replay.py SCG), against the Polar
H10 over the last 10 s at every slow() (2 s), beside SP5 on the same ticks (live_replay_SP4,SP5.csv):
    SP5          the SP5 chain
    SCG all      the newest SCG window's rate, whatever its quality
    SCG ok       only while the newest window passed dsp.scg's quality gate (Beats.ok); nothing shown otherwise
    SCG hold     the newest window that passed the gate, while it ended at most HOLD_S ago
    SCG / SP5    the newest SCG window if it passed the gate, else SP5
    SCG ~ SP5    the newest SCG window if it passed the gate and is within AGREE_BPM of SP5, else SP5 (AGREE_BPM set
                 before this was run, the "within 5 /min" of FINDINGS.md; it catches a doubled period the gate let by)
live_replay_SCG.csv was replayed with every window's rate shown, the gate is applied here on the same ticks (exact:
the gate does not change which windows run); the Processor now shows 'SCG ok' (FINDINGS.md round 23).
Coverage = share of the SP5 ticks with a rate shown. "SCG ok vs own window": the same rates against the H10 over the
30 s they were measured on (how much of the error is the 30-s window and its age, not the beats).
python results/spbench/run_live_replay_scg.py -> results/spbench/live_replay_scg_summary.csv"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("results/spbench")
HOLD_S, AGREE_BPM = 60.0, 5.0
POLICIES = ("SP5", "SCG all", "SCG ok", "SCG hold", "SCG / SP5", "SCG ~ SP5")


def policies(C: pd.DataFrame, P: pd.DataFrame) -> pd.DataFrame:
    """one row per SP5 tick: what each policy shows."""
    M = P[["recording", "role", "t_s", "h10", "shown"]].rename(columns={"shown": "SP5"}).merge(
        C[["recording", "t_s", "scg", "ok", "age_s", "h10_win"]], on=["recording", "t_s"], how="left")
    M["ok"] = M.ok.astype("boolean").fillna(False).astype(bool)
    M["SCG all"] = M.scg
    M["SCG ok"] = M.scg.where(M.ok)
    M["SCG / SP5"] = M.scg.where(M.ok, M.SP5)
    M["agree"] = M.ok & ((M.scg - M.SP5).abs() <= AGREE_BPM)
    M["SCG ~ SP5"] = M.scg.where(M.agree, M.SP5)
    hold = pd.Series(np.nan, index=M.index)
    for _, g in M.sort_values("t_s").groupby("recording", sort=False):
        value, end = np.nan, -np.inf                                       # the newest window that passed the gate
        for i, t, v, ok, age in zip(g.index, g.t_s, g.scg, g.ok, g.age_s):
            if ok:
                value, end = v, t - age
            hold[i] = value if t - end <= HOLD_S else np.nan
    M["SCG hold"] = hold
    return M


def main():
    C = pd.read_csv(OUT / "live_replay_SCG.csv")
    P = pd.read_csv(OUT / "live_replay_SP4,SP5.csv")
    P = P[(P.chain == "SP5") & P.recording.isin(C.recording)]
    M = policies(C, P)
    def score(name: str, shown: pd.Series, ref: pd.Series) -> dict:
        E = M.assign(err=(shown - ref).abs()).dropna(subset=["err"])
        per = E.groupby(["role", "recording"]).err.mean()                  # mean over its ticks, then over recordings
        sel, conf = (per[r] if r in per.index.get_level_values(0) else pd.Series(dtype=float) for r in ("select", "confirm"))
        return {"policy": name, "coverage": len(E) / len(M), "select": sel.mean(), "confirm": conf.mean(),
                "confirm_wo_farchan": conf[~conf.index.str.contains("Farchan")].mean(), "median_tick": E.err.median(),
                "within5": (E.err <= 5).mean(), "over10": (E.err > 10).mean()}

    rows = [score(name, M[name], M.h10) for name in POLICIES]
    rows.append(score("SCG ok vs own window", M["SCG ok"], M.h10_win))
    rows.append(score("SCG ~ SP5: SCG shown", M.scg.where(M.agree), M.h10))
    rows.append(score("  SP5 on those ticks", M.SP5.where(M.agree), M.h10))
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "live_replay_scg_summary.csv", index=False)
    pd.set_option("display.width", 220)
    print(S.round(2).to_string(index=False))
    per = pd.DataFrame({name: M.assign(err=(M[name] - M.h10).abs()).groupby("recording").err.mean() for name in POLICIES})
    per["ok_share"] = M.groupby("recording").ok.mean()
    per["scg_shown"] = M.groupby("recording").agree.mean()
    per.index = per.index.str.split("_IWR").str[0]
    print(per.round(2).to_string())
    print("age of the shown SCG window (s): median", round(C.age_s.median(), 1), "max", round(C.age_s.max(), 1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
