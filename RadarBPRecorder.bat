@echo off
rem Radar BP Recorder: double-click to open. Extra options are passed on, e.g.
rem   RadarBPRecorder.bat --replay recordings\sessions\NAME   look at a recorded session
rem   RadarBPRecorder.bat --lang vi                           Vietnamese texts
rem   RadarBPRecorder.bat --cfg configs\base_line.cfg         the baseline radar config, chirp slope 65 MHz/us
rem   RadarBPRecorder.bat --no-live-qc                        no check of the frames after every radar step
rem   RadarBPRecorder.bat --cfg configs\wave_bp.cfg           the WaveBP config, chirp slope 66.5 MHz/us
rem   RadarBPRecorder.bat --h10 on                            connect the Polar H10 belt when the window opens (else: the button
rem                                                           'Connect + check H10'). Its heart rate packets go to <session>\h10
rem                                                           with the PC clock of frame_clock.csv; it is the belt's heart rate,
rem                                                           not the radar's. Bluetooth must be on. Nothing waits for the belt.
rem Without --cfg the radar runs configs\IWR6843AOP_BP_RawADC_v2_candidate.cfg, raw-ADC config v2 (chirp slope
rem 100.02 MHz/us, 8 Msps, config_sha256 fa96862d...; the default since 2026-10-14). All three: 200 frames per second, 9.8 MB/s.
rem recorder_settings.json (in this folder; another file with --settings) lists the radar configs a session may be
rem recorded with, by config_sha256. A cfg that is not listed, or no readable settings file: nothing is recorded.
rem --replay needs no settings.
cd /d "%~dp0"
set PYTHONPATH=src
"D:\miniconda\envs\ncs2\python.exe" -X utf8 -m radarpipe recorder %*
if errorlevel 1 pause
