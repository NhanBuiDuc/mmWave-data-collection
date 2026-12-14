@echo off
rem Halo HR: ket noi day Polar qua Bluetooth va hien nhip tim. Double-click de mo.
rem Du lieu HR ghi vao thu muc data\ canh file nay.
cd /d "%~dp0"
if exist "D:\miniconda\envs\ncs2\python.exe" (
  "D:\miniconda\envs\ncs2\python.exe" -X utf8 halo_hr.py
) else (
  python -X utf8 halo_hr.py
)
if errorlevel 1 pause
