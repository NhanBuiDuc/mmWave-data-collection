@echo off
rem Radar BP Review: double-click to open. The sessions of recordings\sessions (newest first); one session on one time
rem axis: chest displacement, radar heart / breathing rate, Polar H10 heart rate (its report delay taken off), the Omron
rem readings at the middle of each measurement, the 5 s between the Omron and the radar. Type or correct the Omron
rem numbers in the table and press Save. Records nothing from the radar; can run while the Recorder is closed or open.
rem   RadarBPReview.bat recordings\sessions\<folder>     open this session first
rem   RadarBPReview.bat --lang vi                       Vietnamese texts (default: English)
rem   RadarBPReview.bat --out D:\data\sessions           list the sessions of another folder
call "%~dp0..\apps\_env.bat"
"%RADAR_PY%" -X utf8 -m radarpipe review %*
if errorlevel 1 pause
