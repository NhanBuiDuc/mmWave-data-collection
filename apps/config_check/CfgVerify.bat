@echo off
rem Radar Config Check: double-click to open. Which firmware the radar runs, the frame rate (e.g. 200 Hz) and the
rem parameters of the config the board last accepted, in one window. Sub-windows: Send new config (edit a cfg, send it,
rem see every command and the board's reply on COM4), Command console, Checks (wrong values must be refused; frame rate
rem measured on the radar's own clock or with TI's DCA1000 tool).
rem   CfgVerify.bat --cfg configs\wave_bp.cfg                 the cfg offered first
rem   CfgVerify.bat --no-window --cfg <file> --seconds 30     no window: send, measure, print the report (exit 0 = PASS)
rem Results and what the window remembers go to verify\ (not committed).
rem Close the Radar BP Recorders, the Data Recorder and TI tools first (only one program can open COM4 / COM5).
call "%~dp0..\_env.bat"
"%RADAR_PY%" -X utf8 -m radarpipe cfgverify %*
if errorlevel 1 pause
