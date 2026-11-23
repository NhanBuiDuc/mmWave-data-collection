"""Recompute everything after a new labelled session was added (results/bpfeat/labelled.py add <folder>, only after
its blind test was scored). Each step computes only what is missing (per-session caches) and then rewrites its
summary, in dependency order: radar timing -> body features -> session ensembles -> the 14+ subject searches and the
physiological models -> the improvement log -> the dashboard tables. --all also reruns the feature families that did
not lower MAE (pulse map, HRV, chest pulse, ...), for the record. The frozen blind-test fit (36_prereg_windkessel) is
NOT refitted here: refit it ('run_prereg_windkessel.py fit') only to freeze the methods for the next new subject.
python results/bpfeat/run_refresh_all.py [--all]"""
import subprocess
import sys
import time
from pathlib import Path

PY = [sys.executable, "-X", "utf8"]
B = "results/bpfeat/"
CORE = [[B + "run_cardiac_timing.py"], [B + "run_cardiac_timing.py", "--refine"], [B + "run_body_feats.py"],
        [B + "run_scg_morph.py"], [B + "run_scg_wave.py", "--align"],
        [B + "run_radar_search14.py"], [B + "run_windkessel.py"], [B + "run_windkessel_hr.py"], [B + "run_hr_popslope.py"],
        [B + "run_windkessel_pp.py"]]
FAMILIES = [[B + "run_pulse_map.py"], [B + "run_pulse_bp.py"], [B + "run_scg_morph.py", "bp"], [B + "run_hrv.py"],
            [B + "run_hrv.py", "bp"], [B + "run_scg_wave.py", "--align", "bp"], [B + "run_chest_pulse.py", "bp"]]
LOG = [[B + "run_improvement_log.py"], [B + "run_dashboard_data.py"]]


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    env = {"PYTHONPATH": "src"}
    import os
    env = dict(os.environ, **env)
    for step in CORE + (FAMILIES if "--all" in argv else []) + LOG:
        t = time.time()
        r = subprocess.run(PY + step, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        print(f"{' '.join(step):60s} {'ok' if r.returncode == 0 else 'FAILED'}  {time.time() - t:6.0f} s", flush=True)
        if r.returncode:
            print(r.stderr[-2000:])
            return r.returncode
    print("refreshed; the dashboard tables are in results/bpfeat/dashboard/ (upload the changed ones)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
