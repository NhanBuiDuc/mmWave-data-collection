# apps/ — three programs, one folder each

| Folder | Launcher | What it is | Code it runs |
|---|---|---|---|
| [bp_5min](bp_5min/) | `RadarBP5min.bat` | Omron, **5 minutes** of radar, Omron | `src/radarpipe/recorder` + `recorder/protocols/five_min.py` |
| [bp_9points](bp_9points/) | `RadarB1.bat` | **9 radar positions** (Protocol B1), 4 minutes each, random order | `src/radarpipe/recorder` + `recorder/protocols/nine_points*.py` |
| [config_check](config_check/) | `CfgVerify.bat` | what the PC sends to the radar and what the board answers; firmware, frame rate | `src/radarpipe/cfgverify` |

`_env.bat` is called by every launcher (also those in `../tools`): it goes to the project folder, sets `PYTHONPATH=src` and
`RADAR_PY` (default `D:\miniconda\envs\ncs2\python.exe`; set `RADAR_PY` before to use another Python).

The 5-minute and the 9-point session share the Recorder window, the radar engine, the storage and the safety checks
(`src/radarpipe/recorder`); only the protocol (the steps, the durations, the picture of the positions) differs, and each
protocol is one module in `src/radarpipe/recorder/protocols/`. Other launchers (Data Recorder, generic Recorder, Review,
Pose, Signal-to-Model video) are in [../tools](../tools/).
