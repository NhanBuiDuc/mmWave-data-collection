# Radar BP Recorder — 5-minute session

`RadarBP5min.bat` (double-click). Plan `5min`, protocol `omron_radar5min_v1`: set-up check, Omron reading 1, **5 minutes of
radar** (200 frames/s, raw ADC), Omron reading 2. Space when START is pressed on the Omron, Space again when it shows its
numbers (write them on paper); the radar starts by itself 5 s later. Type the two readings on the page that opens at the end
(or later with `tools\RadarBPReview.bat`). English texts (`--lang vi`: Vietnamese). Sessions go to `recordings/5min`.

Options (passed to `radarpipe recorder`): `--h10 on` (Polar H10 belt), `--no-position` (no set-up check), `--cfg <file>`.

`RadarBP5min_DEMO.bat` plays a recorded raw-ADC file as if it came from the radar (`demo_recorder.py`), for showing or filming
the program without hardware. Sessions go to `recordings/demo`; do not press "Check devices" / "Reset devices".

Code: the protocol is `src/radarpipe/recorder/protocols/five_min.py` (steps and durations); the window, the engine and the
storage are shared with the 9-point session in `src/radarpipe/recorder/`. Which radar configs may be used:
`recorder_settings.json` (by `config_sha256`).
