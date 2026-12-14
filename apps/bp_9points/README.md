# Radar BP Recorder — Protocol B1, 9 radar positions

`RadarB1.bat` (double-click). Plan `b1`, protocol `b1_nine_positions_v1`: 9 positions around 50 cm
(X = 47.5 / 50 / 52.5 cm × Y = −5 / 0 / +5 cm, + = the participant's right), **4 minutes of radar at each**, in an order drawn
at random when Start is pressed (seed and order in `meta.json`). No rest step, no set-up check (B1 moves the radar on purpose).
For each position the window shows the 9 points (red: now, grey: recorded, white: still to record): put the radar on the red
one, START on the Omron + Space, Space again when the Omron shows its numbers; the radar starts 5 s later. After the 9th
position a last Omron reading (10 readings in all). English texts (`--lang vi`: Vietnamese). Sessions go to `recordings/b1`.

Code: `src/radarpipe/recorder/protocols/nine_points.py` (positions, random order, steps),
`nine_points_view.py` (the 3 × 3 picture); the window, engine and storage are shared with the 5-minute session.
The Signal-to-Model video of one B1 measurement is `tools\RadarS2M.bat` (code in `s2m/`).
