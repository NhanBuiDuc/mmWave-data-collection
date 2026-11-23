"""Which chest signals the beat marks are built from, judged against the Polar H10 only (no BP): the marks of
run_cardiac_timing.py use the TOP = 20 most periodic of the chest bin +-SPREAD = 3 bins x (12 channels + 63 beams)
envelopes; per-beat refined as run_beat_refine.py ('env'). Configurations, listed before the run:
    base      TOP 20, SPREAD 3
    top5      TOP 5             (only the cleanest signals)
    top60     TOP 60            (more averaging)
    spread6   SPREAD 6          (+-28 cm, more of the body)
Rule: the configuration with the lowest median AO jitter over the windows of the 13 H10 sessions is adopted if it
beats base by >= 2 ms. -> results/bpfeat/43_beat_config/
python results/bpfeat/run_beat_config.py <config> [session-name-part ...] | summary"""
import torch  # noqa: F401  (before numpy on this PC)
import gc
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import run_beat_refine as rb  # noqa: E402
import run_cardiac_timing as ct  # noqa: E402
from radarpipe.bpfeat import h10ref  # noqa: E402
from radarpipe.bpstudy import data  # noqa: E402
from radarpipe.spbench import adc  # noqa: E402
from radarpipe.spbench.bench2 import beam_weights  # noqa: E402

OUT = Path("results/bpfeat/43_beat_config")
CONFIGS = {"base": (20, 3), "top5": (5, 3), "top60": (60, 3), "spread6": (20, 6)}


def run_session(folder: Path, cfg: str) -> pd.DataFrame:
    ct.TOP, ct.SPREAD = CONFIGS[cfg]
    data.CHUNK = min(data.CHUNK, 250)
    c = data.cube(folder)
    rF, inv, fs, lam, r = c["rF"], c["invalid"], float(c["fs"]), float(c["lam"]), c["rBins"]
    del c
    W = beam_weights(adc.recording(folder).config, "grid63")
    H = h10ref.beat_times(folder)
    N = int(ct.WIN_S * fs)
    rows = []
    for name, f0, f1 in ct.seated_steps(folder):
        for s0 in range(f0, min(f1, len(rF)) - N + 1, N):
            t = time.time()
            x = rF[s0:s0 + N].copy()
            v = ~inv[s0:s0 + N]
            if v.mean() < 0.9:
                continue
            x[~v] = x[v].mean(0)
            M = rb.window(x, r, lam, fs, W)
            t0 = s0 / fs
            if "env" in M:
                rows.append({"session": folder.name, "config": cfg, "t0_s": t0} | rb.score(t0 + M["env"], H, t0, t0 + ct.WIN_S))
                print(f"  {cfg} {folder.name} t0 {t0:6.0f} jit {rows[-1].get('jit_ms', float('nan')):5.1f}  {time.time() - t:.1f}s",
                      flush=True)
            gc.collect()
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    (OUT / "sessions").mkdir(parents=True, exist_ok=True)
    if argv and argv[0] in CONFIGS:
        cfg, names = argv[0], argv[1:]
        for folder in ct.sessions():
            if not (folder / "h10" / "hr.csv").exists() or (names and not any(a in folder.name for a in names)):
                continue
            f = OUT / "sessions" / f"{cfg}_{folder.name}.csv"
            if not f.exists():
                run_session(folder, cfg).to_csv(f, index=False)
        return 0
    D = pd.concat([pd.read_csv(p) for p in sorted((OUT / "sessions").glob("*.csv")) if p.stat().st_size > 2])
    D.to_csv(OUT / "windows.csv", index=False)
    pd.set_option("display.width", 200)
    print(D.pivot_table(index="session", columns="config", values="jit_ms", aggfunc="median").round(1).to_string())
    print(D.groupby("config")[["jit_ms", "ibi_mae_ms"]].median().round(1).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
