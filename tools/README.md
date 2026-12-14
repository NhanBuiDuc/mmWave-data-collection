# tools/ — other launchers

| Launcher | What it opens |
|---|---|
| `RadarBPRecorder.bat` | the Radar BP Recorder with its default plan (and `--replay`, `--cfg`, `--lang vi` …); the 5-minute and 9-point sessions are in `../apps` |
| `RadarBPReview.bat` | Radar BP Review: one session on one time axis, type / correct the Omron numbers |
| `DataRecorder.bat` | Radar Data Recorder: raw ADC to disk with a few pictures, for trying radar configs |
| `RadarPose.bat` | Radar Pose: 3-D picture of the board and where it points |
| `RadarS2M.bat` | Signal-to-Model walkthrough video (`../s2m`, needs the `radar-gpu` environment and Node.js) |

All but `RadarS2M.bat` call `..\apps\_env.bat` (project folder, `PYTHONPATH`, `RADAR_PY`).
