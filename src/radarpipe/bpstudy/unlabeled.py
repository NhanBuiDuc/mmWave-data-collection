"""Radar windows without any BP label, for self-supervised pre-training and pseudo-labels: every recording under
recordings/ with 12 virtual channels and at least 30 s, except the seven study sessions (Manh 20261005, Jeff 20261102,
phuoc_thien, Farchan, Leon, Tin, YingLi 20261103, the only ones with real Omron readings). The BP tables of the other sessions hold made-up numbers and are NEVER read;
only adc_data.bin, config_used.cfg and meta.json are. Different cfgs are fine: bpstudy.data puts every recording on the
reference range grid with the cfg gains removed. Written to <study>/unlabeled.npz:
    maps [n, 12, 16, 48], person [n], recording [n], centre_s [n]
`person` only groups windows for the contrastive pre-training (two windows of one person = a positive pair): the
name in front of a Data Recorder folder, the subject of a session folder name, or the recording itself when unknown.
Their H10 heart rate is never used here (bpstudy.sp and bpstudy.quality use it).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from radarpipe.bpstudy import data, maps
from radarpipe.io.recording import Recording

RECORDINGS = Path("recordings")
STUDY_SESSIONS = ("20261005_Manh_lan1", "20261102_Jeff_lan1", "20261103_phuoc_thien_lan1", "20261103_Farchan_lan1", "20261103_Leon_lan1",
                  "20261103_Tin_lan1", "20261103_YingLi_lan1")
MIN_S, CHANNELS = 30.0, 12


def sources(root: Path = RECORDINGS) -> list[tuple[Path, str]]:
    """(folder, person) of every usable recording."""
    out = []
    for adc in sorted(root.rglob("adc_data.bin")):
        f = adc.parent
        if f.name in STUDY_SESSIONS:
            continue
        try:
            rec = Recording.load(f)
        except Exception:
            continue
        cfg = rec.config
        if len(cfg.tx_order) * cfg.num_rx != CHANNELS or rec.num_frames / cfg.frame_rate_hz < MIN_S + 1:
            continue
        name = f.name.lower()
        if "datarec" in f.parts:
            person = name.split("_")[0]
        elif "sessions" in f.parts and name.count("_") >= 2:
            person = name.split("_")[1]                                   # {date}_{subject}_lan{n}
            person = person if person.isalpha() and person not in ("5min", "s001") else f"rec:{f.name}"
        else:
            person = f"rec:{f.parent.name}/{f.name.rsplit('_run', 1)[0]}"  # repeated runs of one bench sitting
        out.append((f, person))
    return out


def build(study: Path, root: Path = RECORDINGS, log=print) -> dict:
    X, person, rec, centre = [], [], [], []
    for f, who in sources(root):
        try:
            W = maps.windows(data.cube(f))
        except Exception as exc:                                         # an unreadable recording is skipped, said
            log(f"skip {f}: {type(exc).__name__}: {exc}")
            continue
        if W["maps"].shape[1] != CHANNELS or not len(W["maps"]):
            continue
        X.append(W["maps"])
        person += [who] * len(W["maps"])
        rec += [str(f)] * len(W["maps"])
        centre.append(W["centre_s"])
        log(f"{f}: {len(W['maps'])} windows, person {who}")
    out = {"maps": np.concatenate(X), "person": np.array(person), "recording": np.array(rec), "centre_s": np.concatenate(centre)}
    np.savez_compressed(study / "unlabeled.npz", **out)
    return out
