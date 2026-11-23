import torch  # noqa: F401
import sys, time
from pathlib import Path
import pandas as pd
from radarpipe.bpstudy import sp
root = Path("recordings/datarec/BP_RawADC_v2_candidate")
folders = sorted(p for p in root.iterdir() if (p / "adc_data.bin").exists()) + [Path("recordings/sessions/5min/20261102_Jeff_lan1")]
out = []
for f in folders:
    t0 = time.time()
    R = sp.evaluate(f, ('D0', 'static', 'cardiac', 'mean', 'best', 'dc_mean', 'dc_none', 'ellipse', 'dacm', 'hann', 'loop0', 'tx1'))
    R.to_csv(Path("results/bpstudy") / f"spd_{f.name[:12]}.csv", index=False)
    out.append(R)
    print(f.name, len(R), f"{time.time()-t0:.0f} s", flush=True)
pd.concat(out).to_csv("results/bpstudy/sp_disp.csv", index=False)
print("DONE")
