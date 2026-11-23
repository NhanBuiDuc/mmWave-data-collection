"""One command for the blind test of a NEW labelled session (never reads its BP): radar diastolic time (run_cardiac_timing
windows -> derive -> summarise, as for the 14) and SP5 heart rate (run_body_feats.features), written to
36_prereg_windkessel/new_features.csv, then the frozen predictions of run_prereg_windkessel.py and of
results/bpdl/blind_dl.py (E5 SBP, E7 DBP: beat set of the session, Erlangen-pretrained CNN, ICG-LVET CNN). Score afterwards with
`python results/bpfeat/run_prereg_windkessel.py score <folder>`.
python results/bpfeat/run_blind_next.py recordings/5min/<date>_<subject>_lan1"""
import torch  # noqa: F401  (before numpy on this PC)
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import run_body_feats as bf  # noqa: E402
import run_cardiac_timing as ct  # noqa: E402
import run_prereg_windkessel as pw  # noqa: E402

from radarpipe.recorder.store import load_session  # noqa: E402


def main(folder: Path):
    f = pw.OUT / "new_features.csv"
    done = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=["session"])
    if folder.name not in set(done.session):
        Wd = ct.run_session(folder)
        assert len(Wd) and "n_good" in Wd, f"no seated radar / rest step with a heartbeat in {folder}/steps.csv"
        Wd = ct.derive(Wd)
        (ct.OUT / "windows").mkdir(parents=True, exist_ok=True)
        Wd.to_csv(ct.OUT / "windows" / f"{folder.name}.csv", index=False)
        k = Wd[Wd.ok]                                                      # as run_cardiac_timing.summarise (its
        row = {"session": folder.name, "subject": load_session(folder).info.get("subject", folder.name),   # validation
               "td_ms": k.td_ms.median(), "hr_bpm": k.hr.median(), "n_ok": len(k),                          # text needs
               "reliable": bool(len(k) >= ct.MIN_OK and len(k) / max(1, len(Wd)) >= ct.MIN_SHARE),        # >1 session)
               "hr_sp5": bf.features(folder)["hr_sp5"]}
        pd.concat([done, pd.DataFrame([row])]).to_csv(f, index=False)
        print(row)
    pw.predict(folder)
    sys.path.insert(0, str(Path(__file__).parents[1] / "bpdl"))           # E5 / E7 (results/bpdl/blind_dl.py, frozen
    import blind_dl                                                        # 10/11) appended to the same predictions file
    blind_dl.predict(folder)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
