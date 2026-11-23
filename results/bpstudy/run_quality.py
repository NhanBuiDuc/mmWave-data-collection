import torch  # noqa: F401
import time
from pathlib import Path
import numpy as np
import pandas as pd
from radarpipe.bpstudy import data, quality, sp
root = Path("recordings/datarec/BP_RawADC_v2_candidate")
folders = sorted(p for p in root.iterdir() if (p / "adc_data.bin").exists()) + [Path("recordings/sessions/5min/20261102_Jeff_lan1")]
out = []
for f in folders:
    t0 = time.time()
    q = quality.windows(data.cube(f))
    ref = sp.h10_reference(f)
    q["ref_hr"] = [60000.0 / ref[(ref.t >= a) & (ref.t < a + 30)].rr_ms.mean() if ((ref.t >= a) & (ref.t < a + 30)).sum() >= 10 else np.nan for a in q.t0]
    q["recording"] = f.name
    q["role"] = "test" if "Jeff" in f.name else "select"
    out.append(q)
    print(f.name, len(q), f"{time.time()-t0:.0f} s", flush=True)
pd.concat(out).to_csv("results/bpstudy/quality_all.csv", index=False)
print("DONE")
