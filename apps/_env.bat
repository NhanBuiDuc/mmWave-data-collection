@echo off
rem Shared by every launcher (apps\*\*.bat, tools\*.bat): go to the project folder, set PYTHONPATH and the Python.
rem A launcher starts with:   call "%~dp0..\_env.bat"      (apps\<app>\)   or   call "%~dp0..\apps\_env.bat"   (tools\)
rem Another Python (same packages: PyQt5, pyqtgraph, pyserial, numpy ...): set RADAR_PY=<path>\python.exe before.
cd /d "%~dp0.."
set PYTHONPATH=src
if not defined RADAR_PY set "RADAR_PY=D:\miniconda\envs\ncs2\python.exe"
