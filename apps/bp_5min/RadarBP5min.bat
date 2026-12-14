@echo off
rem Radar BP Recorder, 5-minute session: double-click to open. Plan "5min": the set-up check, Omron 1, 5 minutes of
rem radar, Omron 2. Space when START is pressed on the Omron, Space again when it shows its numbers (write them on
rem paper); the radar starts by itself 5 s after that. When the session has ended, type the two readings on the page
rem that opens (or later in RadarBPReview.bat). Other options as for RadarBPRecorder.bat, e.g.
rem   RadarBP5min.bat --h10 on            the Polar H10 belt beside it (its heart rate, not the radar's)
rem   RadarBP5min.bat --no-position       without the set-up check
rem English texts; add --lang vi for Vietnamese.
rem Sessions go to recordings/5min (the folder can be changed on the set-up page, 'Thu muc luu buoi do').
call "%~dp0..\_env.bat"
"%RADAR_PY%" -X utf8 -m radarpipe recorder --builtin 5min --out recordings/5min %*
if errorlevel 1 pause
