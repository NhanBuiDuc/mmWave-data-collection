"""Protocol B1 (plan "b1", protocol b1_nine_positions_v1; report of 2026-11-23): 9 radar positions around 50 cm.

For each position, in an order drawn at random when Start is pressed (seed and order in meta.json): an Omron reading,
during whose wait the radar is put on that position, then 4 minutes of radar; a last Omron reading after the 9th.
No rest step, and never with the set-up check (it accepts one distance range; B1 moves the radar on purpose).
"""
from __future__ import annotations

import random
import re

PLAN = "b1"
PROTOCOL = "b1_nine_positions_v1"
RADAR_S = 240
# X = radar-to-chest distance, Y = left-right offset (+ = the participant's right), cm
POINTS = {"P1": (47.5, -5.0), "P2": (47.5, 0.0), "P3": (47.5, 5.0),
          "P4": (50.0, -5.0), "P5": (50.0, 0.0), "P6": (50.0, 5.0),
          "P7": (52.5, -5.0), "P8": (52.5, 0.0), "P9": (52.5, 5.0)}
_NAME = re.compile(r"· (P[1-9])$")              # a radar step of this protocol is named "Radar <k> · P<i>"


def order(seed: int) -> list[str]:
    """The order of the 9 positions for one participant: every position exactly once, drawn with `seed`
    (kept in meta.json, so the order can be made again)."""
    return random.Random(seed).sample(list(POINTS), len(POINTS))


def point(step) -> str:
    """The position ('P1'..'P9') a radar step records, '' for any other step."""
    found = _NAME.search(step.name) if step.type == "radar" else None
    return found.group(1) if found else ""


def rows(names: dict, positions: list[str] | None = None) -> list[tuple]:
    """The steps as (name, type, duration_s, prompt). `positions` default P1..P9 (only for showing the plan
    before a session)."""
    cuff = ("cuff", 60, names["prompt_cuff"])
    out = []
    for k, p in enumerate(positions or list(POINTS), 1):
        out += [(f"Omron {k}", "cuff", 60, names["prompt_b1_move"].format(point=p)),
                (f"Radar {k} · {p}", "radar", RADAR_S, names["prompt_radar"])]
    out.append((f"Omron {len(out) // 2 + 1}", *cuff))
    return out
