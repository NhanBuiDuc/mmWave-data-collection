# radarpipe — IWR6843AOP + DCA1000: raw ADC capture and step-by-step processing with pictures

Captures raw ADC data from the IWR6843AOPEVM radar (Rev G) through the DCA1000EVM **without mmWave Studio**,
then runs a processing pipeline; **every step saves a PNG picture** and a `summary.json`.

## Layout

```
trial_v1/
  apps/                        3 programs, one folder each (launcher .bat + its own README)
    bp_5min/                   RadarBP5min.bat (+ _DEMO.bat, demo_recorder.py): Omron, 5 minutes of radar, Omron
    bp_9points/                RadarB1.bat: Protocol B1, 9 radar positions, 4 minutes each, random order
    config_check/              CfgVerify.bat: firmware, frame rate, parameters running on the radar, send a config and see the COM4 replies
    _env.bat                   shared: go to the project folder, PYTHONPATH=src, RADAR_PY (python of the ncs2 env)
  tools/                       the other launchers: RadarBPRecorder, RadarBPReview, DataRecorder, RadarPose, RadarS2M
  configs/                     radar configurations (.cfg of the mmWave SDK demo); since 2026-10-07 two files
    base_line.cfg              baseline config, the default cfg: 3 TX x 4 loops, 200 fps, 9.8 MB/s (heart-beat /
                               blood-pressure waves; chirp: 65 MHz/us, 256 samples at 5 Msps)
    wave_bp.cfg                WaveBP config: as base_line.cfg, only the chirp slope differs, 66.5 MHz/us
                               (run with --cfg configs\wave_bp.cfg)
  src/radarpipe/
    config.py                  .cfg -> RadarConfig: every derived quantity (range resolution, v_max, fs ...)
    io/                        hardware and files
      dca1000.py               DCA1000 UDP protocol (commands, receiving packets, assembling by offset)
      radar_cli.py             the demo's UART CLI (send cfg, read version, boot banner)
      capture.py               the procedure that records one recording
      recording.py             recording format + ADC decoding [frame, chirp, rx, sample]
      diagnostics.py           checks of USB, CLI, Ethernet, DCA1000, the 60-pin cable
    dsp/                       pure numpy/scipy functions: no plotting, no I/O
      spectral.py              range FFT, Doppler FFT, static clutter removal, TX separation
      detection.py             2-D CA-CFAR, peak grouping
      angle.py                 2-D virtual array of the AOP, angle FFT, xyz coordinates
      vitals.py                chest bin choice, phase, displacement, filters, rate estimation
    recorder/                  Radar BP Recorder (window, engine, session storage, QC); recorder/protocols/ =
                               five_min.py (5 minutes), nine_points.py + nine_points_view.py (B1, 9 positions)
    cfgverify/                 Radar Config Check (probe COM4, session/tiuart COM5, ti_dca, ti_reference)
    bp/                        blood pressure: signal, beats, features, models, nets, evaluate, workflow
    viz/                       style.py (shared colours) + plots.py / bp_plots.py (one picture per step)
    pipeline/                  stage.py (Stage + run_pipeline) + stages.py (pointcloud, vitals)
                               + bp/ (registry, shared front end, one module per blood-pressure algorithm family)
    cli.py                     commands radarpipe check | record | process | export
  tests/                       unittest with simulated signals whose answer is known
  recordings/                  recordings (created automatically)
  results/                     pictures + CSV + summary.json (created automatically)
```

Each layer only uses the layers above it: `config` → `io` → `dsp` → `viz` → `pipeline` → `cli`.

## Radar configuration since 2026-10-07: two cfg files, `configs\base_line.cfg` (baseline, default) and `configs\wave_bp.cfg` (WaveBP)

The project has two radar configurations. Two text files of the project owner define them:
`D:\mmwave_blood_pressure\reports\baseline_configuration.txt` and
`D:\mmwave_blood_pressure\reports\waveBP_configuration.txt`.

- **Baseline** = `configs\base_line.cfg`, the default cfg of the project: the values most papers on chest-radar blood
  pressure use (slides 3.1–3.9 of `D:\mmwave_blood_pressure\reports\radar_parameter_tables.pdf`), slope
  65 MHz/us. Command line: `profileCfg 0 60 10 6 60 0 0 65 1 256 5000 0 0 158`.
- **WaveBP** = `configs\wave_bp.cfg`: the baseline with exactly one cfg value changed to WaveBP's (slide 4.1 "Radar
  Settings Adapted to WaveBP"), slope 66.5 MHz/us, so the swept bandwidth becomes 3.99 GHz (WaveBP sweeps 4 GHz and does
  not publish a slope). Command line: `profileCfg 0 60 10 6 60 0 0 66.5 1 256 5000 0 0 158`. Every other command
  line of the two files is the same. Not the default: run it with `--cfg configs\wave_bp.cfg`.

`radarpipe recorder` and `radarpipe datarec` use `IWR6843AOP_BP_RawADC_v2_candidate.cfg` when there is no `--cfg`
(since 2026-10-14); `radarpipe collect` uses `base_line.cfg`; `record`, `live` and
`calibrate` take a cfg file through `--cfg`; `scripts\hw_test_lit.py` records with `base_line.cfg` when there is no `--cfg`.

| | `base_line.cfg` (baseline, default) | `wave_bp.cfg` (WaveBP) |
|---|---|---|
| Chirp slope (value in the cfg) | 65 MHz/us | 66.5 MHz/us |
| Swept band | 60.00–63.90 GHz (3.90 GHz) | 60.00–63.99 GHz (3.99 GHz) |
| Sampled band | 60.39–63.72 GHz (3.33 GHz) | 60.40–63.80 GHz (3.40 GHz) |
| One range bin | 4.50 cm | 4.40 cm |
| Maximum range | 11.53 m | 11.27 m |
| IF frequency of the chest at 0.40 / 0.45 / 0.50 m | 173 / 195 / 217 kHz | 177 / 200 / 222 kHz |
| `config_sha256` in the session's `meta.json` | `9935c165…` | `3e88fcf8…` |

Centre of the sampled band and wavelength: baseline 62.05 GHz, 4.831 mm; WaveBP 62.10 GHz, 4.827 mm (2.60 rad of phase
per mm of displacement in both). The same in both configurations: 256 samples at 5 Msps, idle 10 us, ADC start 6 us,
ramp end 60 us, chirp period 70 us, 12 chirps per frame (TX 1, 3, 2 x 4 loops), 200 frames/s, duty 16.8 %,
48 KB/frame, 9.8 MB/s, about 590 MB/minute, RX gain 30 dB, HPF1 175 kHz, HPF2 350 kHz; the chest at 0.40 / 0.45 / 0.50 m
falls in bin 9 / 10 / 11, the chest gate 0.30–0.70 m is bin 7 to 15.

Running the WaveBP configuration:

```powershell
.\tools\RadarBPRecorder.bat --cfg configs\wave_bp.cfg                                # Recorder
& $py -X utf8 -m radarpipe record --cfg configs\wave_bp.cfg --frames 12000     # one 60 s recording
& $py -X utf8 -m radarpipe live --cfg configs\wave_bp.cfg
& $py -X utf8 -m radarpipe calibrate --cfg configs\wave_bp.cfg --distance 0.45
& $py -X utf8 scripts\hw_test_lit.py --cfg wave_bp h1                          # --cfg goes before the test name
```

`waveBP_configuration.txt` also lists the signal processing (section 4.2) and the model and how it is trained (section
"MODEL AND TRAINING"). Those two parts belong to the code, not to the cfg; the change of 2026-10-07 only created the cfg
files, the two parts are not implemented (`src\radarpipe\bp\wavebp.py` and `wavebp_inputs.py` are dated 2026-10-01).

Every number with its source: `docs/blueprint/01_radar_spec_and_parameter_register.md`. The specification
`docs/SPEC_bp_3tx_200fps_lit.md` was written on 2026-10-06 for slope 65 MHz/us (the cfg file was then called
`bp_3tx_200fps_lit.cfg`); its section 1.2 records the decision of 2026-10-07, appendices 3.1–3.9 are the parameter tables
of the papers, section 5 is the six hardware tests H1–H6.

History: the sessions of 2026-10-05 were recorded with the old chirp (166 MHz/us, 128 samples at 6.25 Msps; file
`bp_3tx_200fps.cfg`). On 2026-10-06 the default was `bp_3tx_200fps_lit.cfg` (slope 65 MHz/us, 4.50 cm/bin); its
command lines equal those of today's `base_line.cfg`; no session was recorded with it. On 2026-10-07 five old cfg files were
deleted from `configs\` (moved to the Recycle Bin): `bp_3tx_200fps.cfg` (old chirp), `bp_3tx_200fps_lit.cfg`,
`bp_3tx_500fps.cfg`, `pointcloud_3tx_10fps.cfg`, `vitals_1tx_20fps.cfg`; since then `configs\` has `base_line.cfg` and
`wave_bp.cfg`. Between 16:00 and 16:30 of the same day `configs\` held only one file `base_line.cfg`, which then
carried slope 66.5 MHz/us (file hash then `b3c8e717…`; that content is now `wave_bp.cfg`). `waveBP_configuration.txt`
(version v2, edited 2026-10-08) names `configs/wave_bp.cfg` as its cfg file and its section C is a verbatim copy of that
file. The line "cfg file" at the top of `baseline_configuration.txt` still describes the old state (its cfg file was
deleted); the command lines in its section C equal the command lines of today's `base_line.cfg`.

Baseline against the old chirp of the sessions of 2026-10-05 (`wave_bp.cfg` differs from `base_line.cfg` in the rows of the
table above):

| | `base_line.cfg` | old chirp (sessions of 2026-10-05; no cfg file any more) |
|---|---|---|
| Slope, samples, ADC rate | 65 MHz/us, 256 samples, 5 Msps | 166 MHz/us, 128 samples, 6.25 Msps |
| Swept band | 3.90 GHz (60.00–63.90 GHz) | 3.98 GHz (60.00–63.98 GHz) |
| Sampled band | 3.33 GHz (60.39–63.72 GHz) | 3.40 GHz (60.50–63.90 GHz) |
| Centre of the sampled band, wavelength | 62.05 GHz, 4.831 mm | 62.20 GHz, 4.820 mm |
| One range bin, number of bins, maximum range | 4.50 cm, 256 bins, 11.53 m | 4.41 cm, 128 bins, 5.64 m |
| Chirp period, duty | 70 us, 16.8 % | 31 us, 7.4 % |
| Data | 48 KB/frame, 9.8 MB/s, about 590 MB/minute | 24 KB/frame, 4.9 MB/s, about 295 MB/minute |
| IF frequency of the chest at 0.40 / 0.45 / 0.50 m | 173 / 195 / 217 kHz | 443 / 498 / 554 kHz |
| `config_sha256` in the session's `meta.json` | `9935c165…` | `715ea60b…` |

- Radar-to-chest distance: 40–50 cm, nominal 45 cm, measured with a laser ruler. With all three chirps (baseline, WaveBP,
  old chirp) the chest at 0.40 / 0.45 / 0.50 m falls in bin 9 / 10 / 11.
- The four sessions of 2026-10-05 were recorded with the old chirp and are replayed with the `config_used.cfg` inside the
  session folder itself; replay needs no file in `configs\`.
- The board calibration (`radarpipe calibrate`) belongs to the chirp profile used when measuring: a recording made with
  `base_line.cfg` is calibrated with `base_line.cfg`, one made with `wave_bp.cfg` with `wave_bp.cfg`; a calibration made with
  another profile belongs to that profile. `calibration.json` is a single file for both configurations (fields
  `range_bias_m`, `phase_deg`, `note`; none says which profile it was measured with).
- `config_sha256` in the session's `meta.json` (Recorder) tells which configuration the session was recorded with. Three
  known values:
  - `715ea60b4bc14772f4cc1f1b42f332d7317d0c3c3b5c25c7d31beff89faad2f8`: old chirp, the four sessions of 2026-10-05;
  - `9935c165521ff091abaf45de783085bebd9d1b4ca834d1fdabae6a603de1258d`: `base_line.cfg` (baseline; also the value of
    `bp_3tx_200fps_lit.cfg` of 2026-10-06, because the command lines are the same);
  - `3e88fcf81907d2275140d1e1b566ead516557e74f22f77d8992ca2c2b66b0576`: `wave_bp.cfg` (WaveBP).

  As of 2026-10-07 no session had been recorded with either new configuration. This is the hash of the command lines sent
  to the radar (the content of `config_used.cfg` with LF line ends; the file on disk uses CRLF, so the hash of the file
  itself is another number), not the hash of the file in `configs\` (the hash of the file `base_line.cfg` is `e5605a5b…`,
  of `wave_bp.cfg` `38fd1fc4…`). Sessions of different configurations must not be trained together
  (`train_RF-BP\train_quick.py` stops before training when it meets two configurations; with `--mix-configs` it trains
  them together but exports no model), and a model trained on the sessions of one configuration refuses to run on the
  sessions of another (`train_RF-BP` compares the model's `radar_cfg_sha256` with the session's `config_sha256`).
- As of 2026-10-07 no hardware test (H1–H6 of the specification) had been run for either configuration, and nothing had
  been recorded with `base_line.cfg` or `wave_bp.cfg`: frame loss at 9.8 MB/s, ADC saturation at 0.40 m and the chest SNR
  against the old chirp are all unmeasured. The IF of the chest at 0.40–0.50 m (baseline 173–217 kHz, WaveBP 177–222 kHz)
  lies below the HPF2 corner of 350 kHz; the loss of about 2.6 dB (slide 3.5) is an estimate for the baseline IF of
  173–217 kHz, not measured, and not recomputed for the WaveBP IF.
- The six hardware tests are run with `scripts\hw_test_lit.py` (radar and DCA1000 connected, `radarpipe check` passing,
  Recorder not open), one test at a time. The option `--cfg base_line|wave_bp` (default `base_line`), placed before the
  test name, chooses the configuration that is recorded. Each test prints its number, writes
  `results\cfg_lit\<cfg>\<test>_<time>.json` and stores the recording in `recordings\cfg_lit\<cfg>\` (`<cfg>` is `base_line`
  or `wave_bp`), so the results of the two configurations are kept apart:

  ```powershell
  $env:PYTHONPATH = "src"
  & $py -X utf8 scripts\hw_test_lit.py h1                    # start-up 5 times
  & $py -X utf8 scripts\hw_test_lit.py h2                    # frame loss: 3 x 60 s (1.8 GB)
  & $py -X utf8 scripts\hw_test_lit.py h3 --distance 0.45    # metal plate / corner reflector, distance measured with the laser
  & $py -X utf8 scripts\hw_test_lit.py h4                    # person sitting at 0.40 m; 30 dB then 40 dB
  & $py -X utf8 scripts\hw_test_lit.py h5 --pr 72            # same person at 0.45 m: old chirp, cfg under test, old, cfg under test
  & $py -X utf8 scripts\hw_test_lit.py h6 --distance 1.00    # board calibration, writes calibration.json
  & $py -X utf8 scripts\hw_test_lit.py report                # report table as in section 6 of the specification
  & $py -X utf8 scripts\hw_test_lit.py --cfg wave_bp h1      # the same tests for wave_bp.cfg
  & $py -X utf8 scripts\hw_test_lit.py --cfg wave_bp report  # report table of wave_bp.cfg
  ```

  Test H5 is an A/B comparison with the old chirp: the script builds the old chirp in memory from the cfg under test
  (replacing the `profileCfg` line with `profileCfg 0 60 7 3 24 0 0 166 1 128 6250 0 0 158`); there is no cfg file of the old
  chirp. Test H2 measures the capture loop of this very script. To see the lost frames of a session recorded with the
  Recorder run `h2 --replay <session folder>`. Without passing H2 no person is recorded (specification).

## Hardware set-up (verified)

- The radar runs the **xWR68xx MMW Demo** firmware (the stock demo; it has the `lvdsStreamCfg` command). TI's vital-signs
  firmware does **not** output ADC over LVDS.
- Switches of the red board (AOP Rev G): **S1.1, S1.3, S1.4, S2.1, S3 = OFF** (functional mode, UART to the CP2105 COM ports).
- DCA1000: SW3 = DC_JACK5V_IN (5 V/3 A supply), SW2.5 = SW_CONFIG, SW2.6 = the side without lettering (GND).
- PC: IP `192.168.33.30/24` on the Ethernet card; the Ethernet network must be **Private** and allow UDP from
  `192.168.33.180` to ports 4096/4098 (the DCA1000 answers from source port 1024; the Public profile blocks it).
  After unplugging/plugging the network cable Windows may put it back to Public: `Set-NetConnectionProfile -InterfaceAlias Ethernet -NetworkCategory Private` (Admin).

## Config Verify: is the radar really running the cfg that was sent? (`apps\config_check\CfgVerify.bat`)

The evidence comes from the firmware and from TI's code, not from radarpipe's own calculation. Only the radar must be
connected by USB (COM4/COM5), no DCA1000 needed. Close the Recorder, the Data Recorder and TI tools before running.

**The window** (details in `apps/config_check/README.md`): it starts empty; the buttons *Load firmware from radar* and *Load config from radar* show only what the radar itself reports (firmware, sensor state, frame rate from the raw-data bursts and from the chip clock). The tools are sub-windows:
*Send new config* (edit a cfg, send it with exactly the Recorder's code `RadarCLI.send_config`, and see every command, its bytes,
the board's answer on COM4 and the time), *Command console* (one command by hand: `version`, `queryDemoStatus`, ...) and *Checks*
(wrong values must be refused, frame rate measured, comparison with TI's code). The board answers every command: `Done`
(accepted), `not recognized` (wrong command name), `Error: Invalid usage` (wrong number of parameters). Physical values are checked
when `sensorStart` configures the RF part: *Test wrong values* sends a frame of 0.5 ms (shorter than 12 chirps) and a frequency of
50 GHz; both are accepted line by line but `sensorStart` returns `Error -1`, which means the board reads and checks the numbers
(measured 2026-12-14). At 200 frames/s the CLI no longer answers after `sensorStart` because the firmware is busy processing
(~7 ms/frame); the ADC stream keeps running, and TI's DCA1000 tool counted 199.8–200.4 frames/s with 0 packets lost.

1. **Analyse the cfg**: computed from the numbers in the cfg: frame rate (`frameCfg`, 5th field = period in ms),
   chirp time, LVDS data rate, and a check against the chip / SDK limits (`scripts/cfg_limits.py`).
2. **Compare with TI's code**: runs TI Industrial Visualizer's own function `UARTParser.sendCfg`
   (`C:\ti\radar_toolbox_*\...\common\gui_parser.py`, read at run time, not copied) on the same cfg file, then compares byte
   by byte with what radarpipe's `RadarCLI.send_config` writes. For v2, wave_bp and base_line the two are identical.
3. **Send the cfg + measure on the radar**: sends with `RadarCLI.send_config` (the code the Recorder uses), records the
   firmware's reply to every command, then reads the frame header that the MMW Demo 03.06 writes to COM5 (921600 baud)
   for every frame, even with `guiMonitor` all off. The header has `frameNumber` (counts the RF frame-start interrupts)
   and `timeCpuCycles` (cycle counter of the 200 MHz R4F). The frame period is therefore measured on the **chip's own
   clock**. PASS when it differs from the cfg by at most 0.5 %.
4. **TI's DCA1000 CLI**: records the raw data with TI's own tool and counts the frames from the number of bytes (any frame rate).

Results are stored in `verify\<date_time>_<cfg>\`: `report.txt`, `cli_transcript.txt`, `commands_sent.cfg`, `frames.csv`
and `uart_data.bin` (raw data of COM5).

```
apps\config_check\CfgVerify.bat --no-window --cfg configs\wave_bp.cfg --seconds 30
```

## Reset when the radar / DCA1000 does not run

```powershell
& $py -X utf8 -m radarpipe reset --check          # kill processes holding the ports, reset FPGA + radar, check
& $py -X utf8 -m radarpipe reset --admin --check  # as above; if the network is Public, raise UAC and run scripts\reset_admin.ps1
```
Permanent fix for "the network goes back to Public every time it is replugged" (run **once**, needs Admin; `-Undo` reverts it):
`powershell -ExecutionPolicy Bypass -File scripts\make_unidentified_private.ps1`

## Install / run

```powershell
cd D:\MMWAVE\blood_pressure_source\trial_v1
$env:PYTHONPATH = "src"                       # or: pip install -e .
$py = "D:\miniconda\envs\ncs2\python.exe"

& $py -X utf8 -m radarpipe check --reset-test                     # check the whole connection chain
& $py -X utf8 -m radarpipe record --cfg configs\base_line.cfg --frames 12000   # 60 s at 200 frames/s, about 590 MB
& $py -X utf8 -m radarpipe process recordings\<name> --pipeline vitals --range-min 0.3 --range-max 1.2
& $py -X utf8 -m radarpipe process recordings\<name> --pipeline pointcloud
& $py -X utf8 -m radarpipe export recordings\<name> --adc-csv adc.csv
```

The two pipelines `pointcloud` and `vitals` still process existing recordings (`radarpipe process <recording> --pipeline ...`);
every recording carries its own `config_used.cfg`. The two cfg files that used to be recorded separately for these pipelines
(3 TX, 96 chirps/frame, 10 fps and 1 TX, 16 chirps/frame, 20 fps) were deleted on 2026-10-07; the test suite builds those two
configurations in memory (`tests/synthetic.py`). Nothing has been recorded with `base_line.cfg` or `wave_bp.cfg`, so there is
no result of these two pipelines on data of those two configurations yet.

Breathing / heart rate measurement: sit still, chest facing the radar, 0.4–0.5 m away, record **60 s** (with `base_line.cfg` or
`wave_bp.cfg`, both 200 frames/s: `--frames 12000`). The `vitals` pipeline by default only looks for the chest in 0.30–0.70 m (since
2026-10-06; before that 0.3–1.5 m); if you sit further away run `process` with `--range-max`.

## Pipelines and the picture of each step

| # | pointcloud | vitals |
|---|---|---|
| 1 | Raw ADC: I/Q of one chirp, value distribution (saturation check) | same |
| 2 | Range FFT: range profile | same |
| 3 | Range–time map | same |
| 4 | Static clutter removal (subtract the mean per TX) | Chest bin choice (largest variation over time) |
| 5 | Range–Doppler map | Complex I/Q signal + phase before/after unwrap |
| 6 | 2-D CFAR + number of points per frame | Chest displacement (mm) |
| 7 | Range–azimuth map (AOP virtual array) | Filtered breathing / heart components |
| 8 | Point cloud (top view, side view) | Spectrum + breathing/heart rate + confidence |

Numeric results: `points.csv` (pointcloud) or `vitals.csv` (vitals), plus `summary.json`.

## Adding a new step

Write a pure processing function in `dsp/`, a plotting function in `viz/plots.py`, then declare a `Stage` and insert it in the
pipeline list in `pipeline/stages.py`:

```python
def _my_step(ctx) -> dict:                 # only reads ctx, returns new keys
    return {"my_output": my_dsp_function(ctx["range_cube"])}

MY_STAGE = Stage("my_step", "Description", _my_step, plots.my_step, lambda c: {"scalar": ...})
VITALS = [*VITALS, MY_STAGE]               # or make a new pipeline in PIPELINES
```

## Recording format

`recordings/<date_time>/` holds `adc_data.bin` (int16 LVDS stream as mmWave Studio / `readDCA1000` write it),
`config_used.cfg` (the commands sent, the only source of every parameter) and `meta.json` (capture statistics).
Old recordings in `D:\MMWAVE\sdk_explore\raw_data` use the same format and can be processed directly.

I/Q order: the demo sets `adcbufCfg ... SampleSwap=1` (Q first, then I); the decoder reads this parameter itself.

## Tests

```powershell
& $py -X utf8 -m unittest discover -s tests -t .
```

The tests generate simulated FMCW signals (distance, velocity, angle, breathing 15/min, heart rate 72/min), encode them in the
exact DCA1000 format, then run both pipelines end to end and compare with the known answer.

## Current limits

- The sign of the angle (left/right, up/down) is not calibrated with a reference target (corner reflector).
- No Doppler phase compensation for TDM-MIMO when computing the angle of a fast-moving target.
- No motion gating of noisy segments and no rate estimation by autocorrelation yet.
- Blood pressure: see the section below — the code exists, but **every algorithm needs cuff readings for calibration / training**.

## Architecture and design patterns

| Pattern | Where | Extend by |
|---|---|---|
| **Pipeline / Stage** (data, no inheritance) | `pipeline/stage.py`, `stages.py`, `pipeline/bp/` | write one `run(ctx) -> dict` function + one plotting function, insert `Stage(...)` in the list |
| **Registry** of algorithms | `pipeline.bp.ALGORITHMS` (each `Algorithm` carries its own default parameters) | add one `Algorithm(...)`; the CLI, `bp-eval` and live see it |
| **Strategy + Registry** of BP estimators | `bp/estimators.py`, `@estimator("kind")` | add one function for a new model kind; ESTIMATE/live are unchanged |
| **Command registry** | `cli.py`, `@command(name, help, arguments)` | add one command function; heavy imports sit inside the command so `--help` is instant |
| **Protocol** of frame sources | `live/stream.FrameSource` (radar, replay, test double) | write a class with `config/queue/start/stop/finished` |
| **Memoisation** | `dsp/filters._butter` (filter design), `pipeline/bp/front._channels_of` (range FFT per file) | — |

Performance: range/Doppler FFT use multithreaded `scipy.fft`; decoding + FFT go in blocks of 2000 frames (60 s × 500 Hz does not
need 1.5 GB of RAM); running several algorithms on the same recording decodes it only once; WaveBP trains on the GPU
(`radar-gpu` environment, torch CUDA — does not touch `ncs2`/OpenVINO).

One place for each job: filtering/resampling/derivatives in `dsp/filters.py`; breathing + heart rate in
`dsp/vitals.breathing_and_heart` (shared by the vitals pipeline and live); the body-position signal in
`dsp/slowtime.site_signal`; motion power in `dsp/slowtime.moving_power` (offline and live localisation). General DSP (virtual channels, DC removal, phase → displacement, periodicity) is in `dsp/slowtime.py`; `bp/signal.py` only re-exports and keeps the BP-specific part (Site, VMD, integrated spectrum). `live` no longer depends on the `bp` package for DSP.

## Live 3D (real time)

```powershell
& $py -X utf8 -m radarpipe live --cfg configs\base_line.cfg                 # live radar
& $py -X utf8 -m radarpipe live --cfg configs\base_line.cfg --save          # ... and save it as a recording
& $py -X utf8 -m radarpipe live --replay recordings\<name>                   # replay a recording (no radar needed)
& $py -X utf8 -m radarpipe live --replay recordings\<name> --headless        # print to the console every second
```

**Device check:** `live --cfg` runs `radarpipe check` first (DCA1000 USB, radar COM, Ethernet, DCA1000 answering). On a FAIL
it stops without opening a window (`--no-check` skips it). If no frame arrives for more than 2 s while running (cable pulled,
power off) the interface shows **NO DATA** and clears the person/vitals/BP instead of freezing on the old picture.

A PyQt5 + pyqtgraph (OpenGL) window: a room box (`--room x0,x1,y0,y1,z0,z1`), the radar at the origin, a field of view of ±60°, and a
panel on the right: Presence (EMPTY / PRESENT in place / PRESENT walking), **Movement** (label STILL / SLIGHT / MODERATE /
STRONG + mm/s), distance (nearest surface and body centre), angle, left/right, breathing rate, heart rate, blood pressure. Under
the 3-D view: a graph of the **movement level over the last minute** (log axis, with threshold lines) and the motion power per
range. When Movement is MODERATE or above the interface reminds that vital signs and BP need a still body. Field of view: the
complex 1x ADC uses **all N bins** → 0–11.5 m with `base_line.cfg` (256 bins; 0–11.3 m with `wave_bp.cfg`, also 256 bins; the old
chirp of the sessions of 2026-10-05 has 128 bins: 0–5.6 m, formerly cut to 2.8 m); `--range-max` defaults to 4 m.

Person detection + tracking (`live/tracking.py`, ideas from TI people tracking, mmCounter, the UWB clutter survey):

| Step | How | Why |
|---|---|---|
| Background | EMA ~1 s per (channel, bin), initialised = **mean of the first 1 s** (no detection while learning) | when a person leaves, the old place fades within ~1 s; no "ghost" at the start-up place |
| Points | CA-CFAR over range on \|x − background\|², + a threshold over the median `--snr-db`; strong peaks (≥ 15 dB above the threshold) also use SO-CFAR so a hand in front of the chest is not masked by the chest; bins whose present power is < background (a person just left) are dropped | reacts at once to movement, separates hand and chest |
| Distance | parabolic interpolation around the peak (bin 4.5 cm with `base_line.cfg`, 4.4 cm with `wave_bp.cfg` and the old chirp → ~1 cm); reports both the **nearest surface** (the nearest peak within 10 dB of the strongest peak of the cluster) and the body centre; `--range-min` defaults to 0.05 m | moving 10–20 cm closer is still read correctly |
| Movement level | RMS velocity of the body surface (mm/s) over the last 1 s, from the phase of the bins around the person; if the whole person moves > 0.25 m/s the track speed is used. Levels: STILL < 6, SLIGHT < 20, MODERATE < 80, STRONG ≥ 80 mm/s (`tracking.MOTION_LEVELS`) | independent of distance and reflectivity; measured on real recordings: sitting and breathing 2–4, fidgeting 10–60, typing 25–65 mm/s |
| Angle | coarse from the antenna pairs of the same TX, then refined with all 12 virtual elements (`dsp/angle.array_direction`) | halves the noise error on simulated data |
| Cluster | DBSCAN (eps 0.5 m) | one person = many bins |
| Track | constant-velocity Kalman (x, y), Mahalanobis gating, confirmed after 5/8 updates, speed ≤ 3 m/s, decelerates (does not drift) when detection is lost | follows a walking person, filters flickering multipath |
| Delete | detection lost > 1.2 s (or half the track age if young); a person sitting still is kept if the bin has a breathing rhythm 0.1–0.6 Hz and the track has ≥ 20 detections | leaves → disappears fast, sits still → does not disappear |
| Events | power of the first 9 cm rising > 6 dB = **radar touched/covered**; most strong reflections shifting together by > 1 m = **radar turned** → background is learned again | no ghosts all over the room after the radar is bumped |

The main person (vitals/BP) = the track with the most detections since it was born.
Code: `live/stream.py` (continuous DCA1000, frame assembly from UDP offset / replay), `live/engine.py` (processing),
`live/viewer.py` (interface). Needs `pyqtgraph==0.13.3` + `PyOpenGL` (pyqtgraph 0.14 pulls numpy 2, which breaks OpenVINO).

Blood pressure in live: if `models/wavebp_erlangen.pt` exists it runs WaveBP every 5 s on the last 30 s, shows SBP/DBP, the
median of recent values and the predicted BP waveform. `--cuff 120/80` = a 1-point calibration with one cuff reading at the start
(recommended: a population model cannot be personalised). The human figure is an **illustration** placed at the measured chest
position (standing/sitting inferred from the height above the floor `--room ... z0`); the radar does not measure posture.

Limits: the radar sees *where something moves* (chest, arms), not the shape of the person; a person standing still is kept
thanks to breathing, a still object is not. The front and the back of the board give the same angle. Multipath through a strong
static object may briefly show "2 people" for < 1 s.

## Angle and range calibration (do it once after the radar is fixed in place)

The antenna geometry in the code matches TI's configuration, but every board has its own phase offset per antenna and a fixed
delay in range. On this board two recordings pointed straight at a person both read azimuth −10° … −17° instead of 0°: a
systematic offset the algorithm cannot remove by itself. The procedure is the same as TI's `compRangeBiasAndRxChanPhase`:

```powershell
# sit still, chest exactly at the middle of the antenna face, measure antenna -> chest with a laser ruler (e.g. 0.45 m)
& $py -X utf8 -m radarpipe calibrate --cfg configs\base_line.cfg --distance 0.45
& $py -X utf8 -m radarpipe calibrate --clear        # remove the calibration
```

The calibration belongs to the chirp profile used when measuring; it had not been done for `base_line.cfg` nor for
`wave_bp.cfg` as of 2026-10-07 (test H6 in `docs/SPEC_bp_3tx_200fps_lit.md`, the target is a corner reflector).

It writes `calibration.json` (12-element phase compensation + range offset); every later command loads it automatically. It is
only saved when the target is strong enough (≥ 15 dB) and a clear reflector (coherence ≥ 0.8). The sign of left/right and
up/down still needs confirming by standing clearly to one side once.

## TFDA (Taiwan) dossier and risk controls

Intended classification: **E.1130 non-invasive blood pressure measurement system, Class II**; software risk level **Moderate**
(IEC 62304 Class B). The software dossier following the guidance on medical-device software validation is in `docs/tfda/` (start
with `docs/tfda/README.md`). Status: the software **cannot be registered yet**, the blood-pressure function is `investigational`;
what is still missing (clinical study ISO 81060-2, quality system QSD / ISO 13485, IEC 60601-1 / -1-2, NCC LP0002 ...) is in
`docs/tfda/15_gap_analysis.md`.

| Control in the software | Command / where implemented |
|---|---|
| BP is shown only when the body is still, at the right body position, the signal is present and the model is unmodified | `live/engine._bp_invalid`, `integrity.py` |
| Model integrity (SHA-256 in `models/manifest.json`; a modified file is refused) | `radarpipe model-register <file> --note ...` |
| Hash-chained audit log (`logs/audit-YYYYMMDD.jsonl`) | `radarpipe audit-verify <log>`; `live --subject <code>`, `--no-audit` |
| Only well-formed UDP packets from the DCA1000 are accepted; models are loaded with weights only | `io/dca1000.read_data_packet`, `bp/estimators.load_model` |
| Notice "INVESTIGATIONAL - not for diagnosis" + version on every screen | `labeling.py` |

| Verification tool | Command |
|---|---|
| Regenerate SRS, hazard analysis, traceability matrix, test results, SBOM (runs the whole test suite) | `radarpipe dossier --out docs/tfda` |
| Score real recordings against the operator's measurements (distance, angle, movement level, heart/breathing rate) | `radarpipe bench sheet.csv --out report.md` |
| Check a clinical data set against ISO 81060-2, then compute criteria 1 and 2 | `radarpipe bp-validate pairs.csv` |

## Models trained on public data

| Script | Data | Result on unseen people (cross-validation by person) |
|---|---|---|
| `scripts/train_trccbp_public.py` | TRCCBP (31 people, UWB, cuff) | SBP MAE 11.0 vs 10.9 for "guess the mean" → **learns nothing about the individual** |
| `scripts/train_wavebp.py` | Erlangen phase 1 (30 people, 24 GHz, continuous BP; I/Q six-port de-biased by ellipse fit since 2026-09-30, the current model was trained before that → retrain with `--fresh`) | uncalibrated: SBP MAE 16.8 vs 16.0 "guess the mean", DBP 11.2 vs 11.8; + offset from the cuff: 12.0 / 8.2 vs **11.2 / 8.3 when only repeating the cuff number (B0)**; tracks within-person change: SBP r −0.11, DBP r +0.30 → no better than the baseline |

Datasets are downloaded to `D:\mmwave_blood_pressure\datasets` (`download.sh`, resumable).

**Resume when training WaveBP** (computer sleeps, closed by mistake, error): run *the same command again*, it continues where it stopped.

```
models/wavebp_run/
  run.json      configuration of the run (fold, epoch, stride ...) — a different configuration is refused, --fresh starts over
  fold<i>.ckpt  training state after EVERY epoch: weights, Adam, LR schedule, RNG (saved write-to-temp-then-rename)
  fold<i>.npz   a finished fold: predictions on the test people → the whole fold is skipped next time
  final.ckpt    final model on all people
```
When the loss becomes NaN/Inf it stops at once and says so (the last checkpoint is still usable).

## Is the radar pointing at the chest or the wrist?

`bp/site_type.py`: 5 physical rules (distance, breathing amplitude, heart amplitude, breathing/heart ratio, rise time of the
beat), each gives a signed score (+ chest / − wrist), summed → CHEST / WRIST / unknown with a confidence and the evidence. It runs
in the shared front part of every BP pipeline (picture `site_type.png`) and in the live app ("Radar is looking at"). Each algorithm
declares the site of its original paper (`bp-list`, 2nd column); running at the wrong site → a warning, live pauses BP. Tried on
real recordings: chest 98 % / 96 %; simulated wrist 99 %.

| Site | Algorithms |
|---|---|
| chest | bp-wavebp, bp-rfbp, bp-trccbp, bp-dualstage, bp-timing |
| wrist | bp-morphology (Vysotskaya, Singh, mmBP) |
| both (PTT) | bp-ptt |

BP code: `pipeline/bp/` (front.py, estimate.py, registry.py, ptt.py, morphology.py, timing.py, networks.py);

## Blood pressure (bp-*)

Collected from 19 papers in `D:\mmwave_blood_pressure\papers`. The common flow:

```
ADC 200 Hz (base_line.cfg) -> range FFT -> 12 virtual channels (3 TX x 4 RX)
  -> locate the person (motion energy over range + direction from the 12-element virtual array)
  -> choose the body bin (most periodic in the heart-rate band, PolyPulse/airBP)
  -> combine the 12 channels (eigenvector) -> remove DC by circle fit (Taubin) -> displacement (mm)
  -> [the own branch of each algorithm] -> features / network input
  -> ESTIMATE: outputs SBP/DBP only when a model calibrated for exactly that person exists
```

| Algorithm | Paper | min fs | Own branch | Model |
|---|---|---|---|---|
| `bp-ptt` | PolyPulse 2026, Singh 2023 | 200 Hz | chest SCG (2nd derivative) + wrist pulse foot (tangent), finds AO broad/refined (only windows whose peak lies inside and PTT is stable) | default DBP = a·PTT + b (PolyPulse); optional ln PTT, 1/PTT, 1/PTT², Poon-Zhang 1 point |
| `bp-morphology` | Vysotskaya 2023, Singh 2023, mmBP 2022 | 100 Hz | 0.75–5 Hz, foot-to-foot beat split, SQI template r ≥ 0.8 | SUT, DT, SW/DW, half-peak area, HR |
| `bp-timing` | CardiacDuration 2025 | 100 Hz | velocity 8–30 Hz → integrated spectrum 5–30 Hz → S1/S2 | systolic/diastolic time, PW25, HR |
| `bp-trccbp` | TRCCBP 2023 | 20 Hz | VMD K=7, single beat r > 0.6, pad 30 samples | CNN-GRU-attention |
| `bp-rfbp` | RF-BP 2024 | 100 Hz | static gate ACF > 0.6, AMPD, distance SQI + PCA ≥ 0.8, ±4 s window | multi-scale CNN + channel attention |
| `bp-dualstage` | DualStageBP 2025 | 100 Hz | 0.5–15 Hz, 150 Hz, 2 s window + 2nd derivative | ResNet + cross-fusion + Transformer |

Regression models: the slope is learned from **within-person changes** of the other people, the intercept comes from the person's
own calibration cuff measurement. Deep networks: trained leave-one-subject-out, plus the calibration offset. Evaluation
(`bp/evaluate.py`): ISO 81060-2 criteria 1 and 2, BHS, IEEE 1708, PTE (+ a pass flag at 0.85), tracking r, and always against the
baselines **B0** (repeat the calibration cuff value), **B1** (population mean), **B2** (calibration + HR); skill is computed on the
**same measurements** that both have. `bp_change`: only the measurements that deviate ≥ 10 mmHg from the calibration mean (error + the
fraction of correct increase/decrease direction). Below 90 % coverage the criteria are marked "not applicable". An algorithm is only
meaningful when it beats B0 and B2 after the blood pressure has changed.

The formulas of every paper and where they are in the code: the "Key formulas" tab of the document
https://claude.ai/code/artifact/0385bd07-9d97-48c1-8ac2-58b96c86a477

### Data-collection procedure to get blood-pressure numbers

1. A validated upper-arm blood-pressure monitor. Each cuff measurement = one radar recording of 30–60 s:
   `radarpipe record --cfg configs\base_line.cfg --frames 12000` (60 s, 200 Hz, about 590 MB).
   For `bp-ptt` put the radar under the wrist, tilted towards the chest (PolyPulse arrangement); the 500 frames/s cfg that used
   to serve this arrangement was deleted on 2026-10-07, `bp-ptt` needs at least 200 Hz (table above).
2. Write a table `sessions.csv`:
   ```
   recording,subject,sbp,dbp,role,condition
   recordings/20261001_101500,S01,118,76,cal,rest
   recordings/20261001_102000,S01,131,83,test,handgrip
   ```
   `cal` = used for calibration (2 measurements at rest), `test` = only for testing (after exertion, the next day ...).
   Aim for ≥ 10 people, each with ≥ 8 test measurements and blood-pressure changes ≥ 20 mmHg.
3. `radarpipe bp-eval sessions.csv --algorithm bp-morphology` → `results/evaluation/<alg>/`
   (report.json, predictions.csv, evaluation.png).
4. `radarpipe bp-fit sessions.csv --algorithm bp-morphology --subject S01 --out models/S01.json`,
   then `radarpipe process <rec> --pipeline bp-morphology --bp-model models/S01.json`.

`radarpipe bp-list` lists the algorithms. To add a new algorithm: write the function in `bp/`, declare the Stages after `FRONT` and end
with `ESTIMATE` in a new module of `pipeline/bp/`, then `register(Algorithm(...))`.

### Known limits

- The demo radar hangs when a frame has < 4 chirp loops; 200 Hz and 500 Hz with 4 loops have run (0 bytes lost) with the old
  chirp 166 MHz/us (4.9 MB/s and 12 MB/s; the two cfg files of 200 and 500 frames/s of the old chirp were deleted on
  2026-10-07). `base_line.cfg` and `wave_bp.cfg` (both 9.8 MB/s) had not run on hardware as of 2026-10-07.
- Angle: the direction is taken from the antenna pairs of the same TX (independent of the uncalibrated TX phase offset); **whether
  +az is the left or the right of the board is not confirmed** — sit clearly to one side and record 10 s to find out.
- The PTT landmark has a fixed offset (~20 ms on simulated signals); per-person calibration removes it, and changes of PTT are kept
  correctly (test `TransitTrackingTest`).
- The HSMM/U-Net of CardiacDuration needs ECG for training; here an unsupervised S1/S2 rule replaces it.
- WaveBP (continuous blood-pressure waveform) and airBP (masked autoencoder) need a continuous blood-pressure device
  (CNAP/Finapres) — not implemented.

## Radar BP Recorder (collecting data by a session plan)

A windowed application that runs a session plan: the left column lists the steps, the radar records continuously in the background,
at an Omron step press Space twice (the Omron numbers are written on paper and typed in after the end); every mark is tied to the
radar frame number. **It does not estimate and does not show blood pressure.** Code in `src/radarpipe/recorder/` (plan, store,
process, engine, system, explorer, app, strings). The interface is in English; add `--lang vi` for Vietnamese.

```powershell
.\tools\RadarBPRecorder.bat                                   # or double-click this file (the radar runs the raw-ADC config v2)
.\tools\RadarBPRecorder.bat --lang vi --h10 on                # Vietnamese, connect the Polar H10 belt when the window opens
.\tools\RadarBPRecorder.bat --cfg configs\wave_bp.cfg         # the radar runs the WaveBP config (slope 66.5 MHz/us)
.\tools\RadarBPRecorder.bat --replay recordings\sessions\<name>  # look at a recorded session (following that session's config_used.cfg)
.\tools\RadarBPRecorder.bat --plan plan.csv --folder "{date}_{subject}_lan{n}"
.\apps\bp_5min\RadarBP5min.bat                                       # 5-minute version: Omron 1 → 5 minutes of radar → Omron 2 (English; `--lang vi`: Vietnamese)
.\apps\bp_9points\RadarB1.bat                                           # round 2, Protocol B1: 9 radar positions in random order (English; `--lang vi`: Vietnamese)
.\tools\RadarBPReview.bat                                     # look at a session on one time axis, enter / correct the Omron numbers
```

- **Omron measurement (since 2026-10-29):** the 1st Space = the moment START is pressed on the Omron (`cuff_start`), the 2nd Space = the
  moment the Omron shows its numbers (`cuff_end`); the numbers are written on paper and the Omron step ends at once. If the next step
  is a radar step the radar **starts recording by itself exactly 5 seconds after the 2nd Space** (`plan.CUFF_GUARD_S`, equal to
  `CUFF_GUARD_S` of `train_RF-BP/make_labels.py`; the screen counts 5-4-3-2-1), no Space needed. If the Omron reports an error press R
  (measure again) before the 2nd Space. When the session ends, the page "Enter the Omron numbers written on paper" shows one line
  SYS / DIA / PR for each measurement; press "Save Omron numbers". `bp_readings.csv` has a row for every measurement from the 2nd
  Space on (numbers empty); on saving the numbers and the column `entered` (time of entry) are filled; the frames of the two Spaces do not
  change. Closing the window while a measurement still has no numbers makes the program ask again; numbers can also be entered later in
  RadarBPReview. The column `note` has `radar_hr=..` (radar heart rate when the Omron had its numbers). `meta.json`: `operator`,
  `omron_entry`, `omron_guard_s`. The old way (type the numbers right at the 2nd Space, the radar waits for Space): `--omron-now`.
- **5-minute version** (`apps\bp_5min\RadarBP5min.bat` = `--builtin 5min`, protocol `omron_radar5min_v1`): position check
  → Omron 1 → 5 minutes of radar → Omron 2. No rest step before Omron 1. The box "Data collector" on the set-up page
  (remembers the last name; `--operator`) is written into `session.json` and `meta.json`.
  Note for `make_labels.py`: the midpoint of the 5-minute radar segment is about 175 s from the time of the Omron 1 number and about
  170 s + the waiting time before the 2nd START from that of Omron 2; `MAX_GAP_S` = 180 s, so press START for Omron 2 within 10 seconds
  after the radar stops, otherwise the radar segment only gets a label on one side (tier B).
- **Protocol B1, round 2** (`apps\bp_9points\RadarB1.bat` = `--builtin b1 --out recordings/b1`, protocol
  `b1_nine_positions_v1`, report of 2026-11-23): 9 radar positions X = 47.5 / 50 / 52.5 cm × Y = −5 / 0 / +5 cm
  (`plan.B1_POINTS`, positive Y = the right side of the person measured). Pressing Start draws a random order of the 9 positions
  (`plan.b1_order(seed)`; `meta.json` → `b1`: `seed`, `order`, `points_cm`). No rest step, no position check. For each position: the step
  "Omron k" shows the 9-point grid (red: the position to record, grey: recorded, white: still to record) → put the radar on the red
  point → Omron as in the 5-minute version (Space, Space, the radar starts by itself 5 s later) → "Radar k · P<i>" 4 minutes
  (`plan.B1_RADAR_S`). After the 9th position comes Omron 10: 10 Omron measurements in total, 19 steps. The plan list on the left only
  shows a position when its turn comes (P? before that). The time to move the radar lies between radar k and Omron k+1: move it fast
  (under ~40 s) so that the "after" label of radar segment k stays within the `MAX_GAP_S` = 180 s of `make_labels.py`.
- **RadarBPReview** (`radarpipe review`, `recorder/review.py`, `recorder/timeline.py`): a list of sessions (a session still missing Omron
  numbers is coloured orange), information on the person measured / collector / configuration / lost frames / H10, a table of the Omron
  measurements (START, numbers shown, time of the reading = time numbers shown − max(Space→Space, 40 s)/2 as in `make_labels.py`,
  editable SYS / DIA / PR, delay Omron → radar and radar → Omron), the radar segments with QC. On the right one time axis (seconds from
  radar frame 0): chest displacement; radar heart rate (20 s window every 5 s), Polar H10 heart rate (its report delay of 2.3 s taken
  off) and Omron PR; Omron SYS / DIA at the time of the reading; radar breathing rate. Orange area = an Omron measurement, grey = the 5 s
  wait, blue = a radar segment. The radar part is computed once from `adc_data.bin` and kept in
  `<session>/derived/review/timeline.npz`. Editing numbers here does not recompute the heart-rate QC (`qc_segments.csv`).

- **Before measuring:** "Check devices" (USB, radar COM, Ethernet Private, DCA1000, and 3 seconds of real radar frames: all frames must
  arrive, 0 bytes missing). "Set network Private" runs
  `Set-NetConnectionProfile -InterfaceAlias Ethernet -NetworkCategory Private` through a UAC dialog, to be used after every replug of
  the cable. "Reset devices" = `radarpipe reset` followed by a new check.
  "Boost 100%" forbids loading Lenovo's Network Boost driver (`sc config FBNetFilter start= disabled`, then `sc stop`) and retries the
  data stream. "Disable UDP coalescing" runs `netsh int udp set global uro=disabled`.
  These three buttons are in the row "Windows (Admin)" and all ask for permission through a UAC dialog.
- **Position check (step 1 "Position" of the built-in plans):** after F5 the radar runs and the screen shows three live numbers:
  the distance to the chest (must be within 40–50 cm), and the horizontal and vertical angle of the chest relative to straight ahead of
  the radar (each angle must be within ±3°). A green number is OK, red is not yet. Only when all three stay green for 3 seconds does
  the button "Begin (Space)" become clickable and the measurement plan starts (the Rest step).
  If the radar stops sending data for more than 1.5 seconds the screen goes back to "chest not seen" and Space does not pass;
  while paused (Pause) Space and Skip have no effect.
  The limits can be changed with `--distance-cm 40 50` (in cm, within 30–70 cm, the two numbers at least 2 cm apart)
  and `--angle-deg 3` (0.5–90°); an invalid number makes the program say so and not open. `--no-position` removes this step. A plan read
  from `--plan` only has this step when the file has a line of type `position`; `quick_test_demo` does not have it.
  - The angle is only computed when the radar board has a **zero mark**. A board without one shows the two angle numbers in yellow:
    put the radar perpendicular to the chest (check with a ruler), press "Set as straight ahead" and confirm; the measured direction
    is saved as 0° in `calibration.json` and used for later sessions (every `radarpipe` command run from this folder loads this file;
    pressing again replaces the old mark, the old one is not kept). The button can be pressed at any time while the chest is seen; if it
    was pressed but the mark was not yet taken before leaving this step it is dropped, not taken in a later step. The software cannot
    know whether the radar was really perpendicular when the mark was set.
  - The angle is the direction of the moving part of the chest, computed over the last 5 seconds. This exact piece of code was rerun on
    the session 20261005_Manh_lan1 (old chirp; zero mark set at the 10th second of each segment, 6 segments): after the mark was set the
    angle numbers still fluctuated (standard deviation 1.5–3.9° in the still-sitting segments), both angles were within ±3° for
    6–70 % of the time depending on the segment, all three numbers green 0–47 %; the Begin button became clickable after 6–96 seconds in 4
    segments, never in 2 segments (in one the person sat at 55 cm, in one the person changed place after the mark was set). Not tried
    on a real radar, and no session has been recorded with `base_line.cfg` or `wave_bp.cfg`.
  - "Skip" at this step: if all three numbers pass it is the same as Space; if not it asks again "start measuring anyway?" with the
    reason, and on agreement `events.csv` records `position_override`.
    A normal pass records `position_ok`. `meta.json` has a section `position` (the numbers at the start, passed or not),
    `session.json` has `position_limits`. The radar has been recording in the background since this step.
  - The distance is read at one moving peak within 0.30–0.70 m (the chest is only searched in this range): the strongest peak within
    ±18 cm around the chest cell being tracked; when the person has left that area the strongest peak nearest the radar is taken.
    Interpolated within the range cell (4.5 cm with `base_line.cfg`, 4.4 cm with `wave_bp.cfg`), computed over the last 2 seconds, so the
    number changes over about 2 seconds after the person moves. The shown number is rounded to 0.1 cm and compared with the limit exactly as shown.
    If nothing moves more than 10 dB above the background (no person) the screen says "chest not seen" and the button that sets the zero
    mark cannot be pressed.
  - The "distance" warning is not active during this step. After this step it compares the centre of the chest cell being tracked with
    the centre of the chest cell at the time of passing the step (a difference over 5 cm warns); without this step it compares with the
    number typed by hand.
- **The recording screen only has numbers** (ADC level, lost frames, range bin, chest motion, rates). The pictures of each processing
  step are in the **Pipeline explorer (F7)** window, 7 steps: Raw ADC, Range FFT, Target selection, Phase / I-Q, Chest displacement,
  Vital signs, BP estimation (step 7 does not estimate, it only lists the Omron numbers). Only the step that is open is computed and
  drawn; with the window closed it costs no CPU. The chest is tracked during the position check, the radar recording step and the Omron
  step (during the rest step the number boxes show "--"). The explanatory text in this window takes its numbers from the cfg of the
  session being viewed (number of samples, cm per cell, wavelength).
- **Ending the session:** the button "End session (F8)" exists at every step. At the end of the plan the screen shows
  "End and save the session" and "Keep recording"; if nothing is pressed the radar stops by itself after 30 seconds and the session is
  saved by itself (the line `auto_end` in `events.csv`).
- **Another person or object in the measurement area** (`process.Processor._watch`): the person measured is the *nearest* strongly
  moving object within 0.30–0.70 m (`process.GATE_M`, written into `meta.json` under `chest_gate_m`; before 2026-10-06 it was
  0.2–1.5 m) and is kept as long as it stays there. Another object that moves outside ±18 cm around the chest, at least −6 dB relative
  to the person measured, and not "in rhythm" with the person measured (correlation below 0.7; a reflection of the person measured
  itself is in rhythm) is reported after 1 second: a red band on the screen during the radar recording steps, the box "Others in
  range", and two lines `intruder_start` / `intruder_end` with frame numbers in `events.csv` (also written at the Omron step).
  It only warns and marks, it does not filter or discard data. The new threshold was tuned on one real session
  (20261005_Manh_lan1) that has no right/wrong labels; it needs further testing by letting a person walk into the measurement area.
- **Keys:** F5 start · Space does the work of the step · Enter saves the Omron numbers (only with `--omron-now`) · R measure again · → skip ·
  ← go back · P pause · F6 note · F7 pipeline explorer · F8 end · Ctrl+O open a recording.
  The three buttons Back / Pause / Skip are under every step.
- **The session folder** `recordings\sessions\<name by the pattern>`: `adc_data.bin`, `config_used.cfg`,
  `meta.json` (these three files are an ordinary radarpipe recording), `frame_clock.csv`, `frame_times.f64`,
  `session.json`, `plan.csv`, `steps.csv`, `events.csv`, `bp_readings.csv`, and `h10/` when there is a Polar H10 belt.
  The name pattern: `{date}` `{time}` `{subject}` `{n}` (which number, increments by itself).
- **Radar frame clock** (as in the Data Recorder, since 2026-10-29): `frame_clock.csv` records for every frame the PC clock
  (`time.perf_counter()`) when the first UDP packet of the frame arrived; the `frame_clock` section of `meta.json` is the fitted line
  (PC time of frame 0, frame period measured with the PC clock). `frame_times.f64` is still written for older readers, but it is
  `time.time()` at the moment of writing to disk (a 15.6 ms step on Windows), do not use it to synchronise with other devices.
  Sessions recorded before this date have no `frame_clock.csv`.
- **Polar H10 belt** (as in the Data Recorder): the row "Polar H10 belt" on the set-up page has the buttons
  "Connect + check H10" (connects Bluetooth, then checks the heart-rate packets for 10 seconds) and "Disconnect H10". While connected
  the session has `h10/` (heart-rate packets of the belt, on the same PC clock as `frame_clock.csv`); a few seconds after the end
  there is also `h10/hr.csv` and `h10/sync.json`. The top bar shows the **belt's** heart rate, not what the radar measures. The session
  does not wait for the belt and is not refused because of it; the lines about the belt are in `events.csv` (type `h10`),
  `meta.json` section `h10`. `--h10 on|off|last` (default `last`: as when the window was closed the last time). Not yet tried with a
  real belt in the BP Recorder.
- **Reading with Python:** `from radarpipe.recorder import load_session; s = load_session(path)` then
  `s.readings`, `s.events`, `s.steps`, `s.adc(start, stop)` (ADC `[frame, chirp, rx, sample]`).
- **If the data-stream test fails yet a part of the frames is still received** (measured 2026-10-05, the old `radarpipe record`
  command lost data in the same way): in every second of the clock the program received exactly 1 MiB of radar data (1 048 190,
  1 039 394, 1 056 986 bytes in consecutive seconds) and was then blocked until the next second, while the radar sends 4.9 MB/s (old
  chirp of 2026-10-05; `base_line.cfg` and `wave_bp.cfg` send 9.8 MB/s). The IP layer of Windows received all packets, the UDP
  socket only got a quarter of them and no UDP error was counted, i.e. a filter in between drops packets. The only such filter running
  is `FBNetFilter`, the driver of **Lenovo Vantage > Legion Edge > Network Boost** (it was on, priority list: Edge, LINE, TeamViewer,
  Steam). Fix: turn off Network Boost in Lenovo Vantage, or press "Boost 100%". Ruled out: turning off UDP coalescing (URO) changed
  nothing; ExpressVPN's filter sits below the IP layer so it is not where packets are lost. A recording with missing bytes is not usable.

Credits and licences: see `NOTICE`.
