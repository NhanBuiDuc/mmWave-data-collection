"""The two Omron + radar protocols the Recorder offers on its own, one module each.

five_min     Radar BP Recorder, 5-minute session: Omron, 5 minutes of radar, Omron
nine_points  Radar BP Recorder, Protocol B1: 9 radar positions around 50 cm, Omron before each, 4 minutes of radar each
             (nine_points_view: the 3 x 3 picture of the positions)

Nothing here imports plan.py (plan.py imports these and re-exports their names), so a protocol module has no cycle
and can be read, tested and changed on its own. A row is (name, type, duration_s, prompt); the step types are the
plain strings of plan.py ("cuff", "radar").
"""
