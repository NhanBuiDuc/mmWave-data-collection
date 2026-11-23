@echo off
rem Radar Data Recorder: double-click to open. Raw ADC to disk with a few pictures, for trying radar configurations.
rem It shows no vital signs and no blood pressure. Any .cfg can be chosen in the window; options are passed on:
rem   DataRecorder.bat --cfg configs\base_line.cfg      the cfg shown first
rem   DataRecorder.bat --out D:\data                    where the recording folders go (default recordings\datarec)
rem   DataRecorder.bat --h10 on                         connect the Polar H10 belt when the window opens (else: the button
rem                                                     'Connect + check H10'). Its heart rate packets go to <recording>\h10
rem                                                     with the PC clock the radar frames carry; it is the belt's heart rate,
rem                                                     not the radar's. Bluetooth must be on. Nothing waits for the belt.
rem Close Radar BP Recorder and every other program that talks to the radar first (same COM port, same UDP ports).
cd /d "%~dp0"
set PYTHONPATH=src
"D:\miniconda\envs\ncs2\python.exe" -X utf8 -m radarpipe datarec %*
if errorlevel 1 pause
