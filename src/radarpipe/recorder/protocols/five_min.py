"""5-minute session (plan "5min", protocol omron_radar5min_v1): an Omron reading, 5 minutes of radar, an Omron reading."""
from __future__ import annotations

PLAN = "5min"
PROTOCOL = "omron_radar5min_v1"
RADAR_S = 300


def rows(names: dict) -> list[tuple]:
    """The three steps as (name, type, duration_s, prompt); `names` is the strings table of the chosen language."""
    cuff = ("cuff", 60, names["prompt_cuff"])
    return [("Omron 1", *cuff), (names["step_radar5"], "radar", RADAR_S, names["prompt_radar"]), ("Omron 2", *cuff)]
