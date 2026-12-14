@echo off
rem Radar BP Recorder, Protocol B1 (round 2): double-click to open. 9 radar positions around 50 cm
rem (X = 47.5 / 50 / 52.5 cm x Y = -5 / 0 / +5 cm, + = the participant's right), 4 minutes of radar at each,
rem in an order drawn at random when Start is pressed (seed and order in meta.json). No rest step.
rem For each position: the window shows the 9 points (red: now, grey: recorded, white: still to record);
rem put the radar on the red one, press START on the Omron and Space, Space again when the Omron shows its
rem numbers (write them on paper); the radar starts by itself 5 s after that and records 4 minutes. After the
rem 9th position a last Omron reading (10 in all). When the session has ended, type the 10 readings on the
rem page that opens (or later in RadarBPReview.bat). Other options as for RadarBPRecorder.bat, e.g.
rem   RadarB1.bat --h10 on            the Polar H10 belt beside it (its heart rate, not the radar's)
rem English texts; add --lang vi for Vietnamese.
rem Sessions go to recordings/b1 (the folder can be changed on the set-up page, 'Thu muc luu buoi do').
call "%~dp0..\_env.bat"
"%RADAR_PY%" -X utf8 -m radarpipe recorder --builtin b1 --out recordings/b1 %*
if errorlevel 1 pause
