"""Round 7: the BP feature chain with beats LOCATED by the spbench round-6 matched filter (SP1 rate as spacing; shapes
and amplitudes still on the cardiac waveform) against the EXP-02 chain, on every feature session:
    1. repeatability: ICC by person / by session of the 35 features (windows with >= 50 % usable beats)
    2. BP, leave one subject out over the 7 labelled subjects: the bf block (35 features near each reading) old vs mf
Round 8 (argument 'fused'): beats located on the matched-filtered FUSED multi-channel waveform instead;
round 9 ('beamfused'): fused over the channels + 35 steered beams; round 10 ('beamshape'): shapes measured on it."""
import sys
import torch  # noqa: F401  (before numpy on this PC)
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from radarpipe.bpfeat import bench, experiments as E, features as F
from radarpipe.bpstudy import data

OUT = Path("results/bpfeat/13_round7_mf")


def features(chain, path):
    if path.exists():
        return pd.read_csv(path)
    rows = []
    for f, person in E.SESSIONS:
        t = time.time()
        c = data.cube(f)
        if chain.get("mf") in ("beamfused", "beamshape"):   # beam weights of this session's array (rounds 9, 10)
            from radarpipe.spbench import adc
            from radarpipe.spbench.bench2 import beam_weights
            chain = {**chain, "beams": beam_weights(adc.recording(f).config, "grid35")}
        fs, lam, r = float(c["fs"]), float(c["lam"]), c["rBins"]
        for t0, x, miss in E.windows(c):
            try:
                feat, _ = F.window_features(x, r, lam, fs, miss, chain)
            except (ValueError, np.linalg.LinAlgError):
                feat = dict.fromkeys(F.NAMES, np.nan)
            rows.append({"person": person, "session": f.name, "t0": t0, "centre_s": t0 + E.WIN_S / 2, **feat})
        print(f"{f.name}: {time.time() - t:.0f} s", flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(path.with_suffix(".tmp"), index=False)
    os.replace(path.with_suffix(".tmp"), path)
    return D


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    chain = json.loads((E.OUT / "05_features" / "feature_dictionary.json").read_text(encoding="utf-8"))["chain"]
    D0 = pd.read_csv(E.OUT / "05_features" / "features.csv")
    mode = sys.argv[1] if len(sys.argv) > 1 else "mf"
    Dm = features({**chain, "mf": True if mode == "mf" else mode}, OUT / f"features_{mode}.csv")
    rows = []
    for tag, D in (("old", D0), ("mf", Dm)):
        G = D[D.usable_beats >= E.QUALITY_OK]
        for n in F.NAMES:
            v = G[n].to_numpy(float)
            rows.append({"chain": tag, "feature": n, "icc_person": E.icc1(v, G.person.to_numpy()),
                         "icc_session": E.icc1(v, G.session.to_numpy()), "windows": len(G)})
    I = pd.DataFrame(rows).pivot_table(index="feature", columns="chain", values=["icc_person", "icc_session"])
    I.to_csv(OUT / f"icc_old_vs_{mode}.csv")
    pd.set_option("display.width", 200)
    print(I.round(3).to_string())
    print("mean ICC by person:", I["icc_person"].mean().round(3).to_dict(), "| windows kept:",
          {"old": int((D0.usable_beats >= E.QUALITY_OK).sum()), "mf": int((Dm.usable_beats >= E.QUALITY_OK).sum())})
    R_ = E.readings_table()
    res = []
    for tag, D in (("old", D0), ("mf", Dm)):
        RF = E.reading_features(D, R_)
        R, cols = bench.reading_table(Path("results/bpstudy/study7"), RF, 45.0)
        V, N = bench.run(R, cols, "free", r"^mean \(|^median \(|ridge\[bf\] a=(100|1000)$|resid\[bf\]|pp route\[bf\]|nearest subject\[bf\]")
        V = V.assign(chain=tag)
        res.append(V)
        print(tag, "nested", N.groupby(["rule", "target"]).mae.mean().round(2).to_dict(), flush=True)
    V = pd.concat(res)
    V.to_csv(OUT / f"bp_bf_old_vs_{mode}.csv", index=False)
    print(V.pivot_table(index="candidate", columns=["chain", "target"], values="valid").round(2).to_string())


if __name__ == "__main__":
    main()
