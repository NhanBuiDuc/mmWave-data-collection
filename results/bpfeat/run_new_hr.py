"""Radar-only numbers of new sessions, no BP read: session heart rate E0 / SP5 (bpfeat.session_hr, cached) and the
weak-heartbeat share of the radar step (run_round14_gate.weak_share). Usage: run_new_hr.py <folder> [...]
-> results/bpfeat/new_hr_<first folder>.json"""
import torch  # noqa: F401  (before numpy on this PC)
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from run_round14_gate import weak_share  # noqa: E402

from radarpipe.bpfeat.session_hr import session_hr  # noqa: E402

out = {}
for a in sys.argv[1:]:
    f = Path(a)
    out[f.name] = {"E0": session_hr(f, "E0"), "SP5": session_hr(f, "SP5"), "weak_share": weak_share(f)}
    print(f.name, out[f.name], flush=True)
    Path(f"results/bpfeat/new_hr_{Path(sys.argv[1]).name}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
