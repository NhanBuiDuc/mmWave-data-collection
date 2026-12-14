@echo off
rem DEMO of the 5-minute Radar BP Recorder WITHOUT a radar (for showing / filming the program only).
rem A recorded raw-ADC file is played as if it came from the radar (apps\bp_5min\demo_recorder.py); nothing is measured.
rem Sessions go to recordings\demo. Do not press "Check devices" / "Reset devices": they talk to the real hardware.
rem Options of RadarBP5min.bat work too, e.g.  RadarBP5min_DEMO.bat --no-position   (skip the set-up check)
rem   RadarBP5min_DEMO.bat --builtin b1      the 9-points plan instead
rem   RadarBP5min_DEMO.bat --lang vi         Vietnamese texts (default: English)
call "%~dp0..\_env.bat"
"%RADAR_PY%" -X utf8 apps\bp_5min\demo_recorder.py %*
if errorlevel 1 pause
