@echo off
rem Signal to Model walkthrough (05_README_Signal_to_Model.pdf, deployed v8.2): one B1 (9-point) measurement, raw ADC ->
rem SBP / DBP, step by step, rendered with Remotion as ONE MP4 with English voice-over (intro + 9 physics + 3 model steps + summary, each as long
rem as its narration, ~6 min, 1920x1080). The voice is Microsoft Edge neural TTS (edge-tts, needs internet).
rem   RadarS2M.bat                                    plays the MP4 of the last run
rem   RadarS2M.bat run                                Ha, point P5, 30 s from 60 s into the radar step, + all 9 points
rem   RadarS2M.bat run --session <session folder name> --point P2
rem   RadarS2M.bat video                              only re-render the MP4 from the last run
rem Needs the hand-over folder D:\MMWAVE\hand-over\04- Deep Learning Models (code + weights), the radar-gpu environment
rem (numpy, scipy, pandas, torch, matplotlib, edge-tts) and Node.js. About 5 min for the data, ~10 min for the video (CPU).
cd /d "%~dp0.."
set PY=D:\miniconda\envs\radar-gpu\python.exe
if /i "%~1"=="video" goto :video
if /i not "%~1"=="run" goto :play
set ARGS=%*
set ARGS=%ARGS:~3%
"%PY%" -X utf8 -m s2m.pipeline %ARGS% || goto :fail
:video
"%PY%" -X utf8 -m s2m.remotion_data latest || goto :fail
"%PY%" -X utf8 -m s2m.narration || goto :fail
set /p RUN=<s2m\out\latest.txt
pushd s2m\remotion
if not exist node_modules call npm install || (popd & goto :fail)
call npx remotion render Walkthrough "..\out\%RUN%\walkthrough.mp4" --codec=h264 --crf=20 || (popd & goto :fail)
popd
:play
set /p RUN=<s2m\out\latest.txt
start "" "%CD%\s2m\out\%RUN%\walkthrough.mp4"
exit /b 0
:fail
pause
exit /b 1
