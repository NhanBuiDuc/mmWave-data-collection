@echo off
rem Radar Pose: double-click to open. A 3-D picture of the board, its TX (red) and RX (blue) antennas, the wave to the
rem reflectors around the radar and back, and where the board points (relative to 'Set reference'). Records nothing.
rem   RadarPose.bat --replay recordings\datarec\<folder>     a recording instead of the radar, in a loop
rem   RadarPose.bat --autostart                              start the radar when the window opens
rem   RadarPose.bat --angle-zero recordings\datarec\angle_zero.json    apply an angle zero (default: none)
rem Close the Data Recorder and the Radar BP Recorder first (same COM port, same UDP ports).
cd /d "%~dp0"
set PYTHONPATH=src
"D:\miniconda\envs\ncs2\python.exe" -X utf8 -m radarpipe pose %*
if errorlevel 1 pause
