# Blueprint 01 - Radar specification and parameter register

Purpose: one place where every number of the measurement chain is written down with its
physical meaning, where it comes from, and how well it is justified. Status column:

* **device** - fixed by the hardware or its data sheet;
* **derived** - follows from other entries by the formula given;
* **paper** - taken from a publication (named);
* **adapted to WaveBP** - moved away from the common value of the papers towards WaveBP (one
  entry: the slope of the second configuration, `wave_bp.cfg`, section 2.1);
* **benchmark** - chosen because it gave the lowest error on a data set with a reference;
* **unvalidated** - chosen by engineering judgement; no sensitivity study exists yet.

An "unvalidated" entry is an open item, not a recommendation. Radarpipe 0.3.6. From 2026-10-07
the project has two radar configurations, two cfg files, defined by the owner's two text files
`D:\mmwave_blood_pressure\reports\baseline_configuration.txt` and
`D:\mmwave_blood_pressure\reports\waveBP_configuration.txt`:

* **baseline** - `configs/base_line.cfg`, the default of the project (`radarpipe recorder` and
  `radarpipe collect` take it when no `--cfg` is given; `record`, `live` and `calibrate` are
  given a cfg with `--cfg`): the values most chest-radar blood-pressure papers share, slides 3.1
  to 3.9 of the slide deck `radar_parameter_tables`
  (`D:\mmwave_blood_pressure\reports\radar_parameter_tables.pdf`); chirp slope 65 MHz/us.
* **WaveBP** - `configs/wave_bp.cfg`, used with `--cfg configs\wave_bp.cfg`: the baseline with
  the one cfg value adapted to WaveBP, the chirp slope 66.5 MHz/us (slide 4.1 "Radar Settings
  Adapted to WaveBP"; sweep 3.99 GHz, WaveBP sweeps 4 GHz). Section 2.1 lists what differs.

How a parameter is decided (rule of the owner, 2026-10-07): first the common value of the papers,
which is the baseline; then the values adapted to WaveBP, which are listed. In the cfg the
adaptation is the slope only. The rest of the adaptation is signal processing and the model
(sections 4.2 and "MODEL AND TRAINING" of `waveBP_configuration.txt`): they belong to the code,
not to the cfg, and were not implemented in code as of 2026-10-07
(`src/radarpipe/bp/wavebp.py` and `wavebp_inputs.py` are dated 2026-10-01). Slide 4.3 (WaveBP
settings not adapted) holds no cfg value.

The tables of sections 1 to 3 give the baseline. The paper counts quoted in the Status column
("3 of 5 papers") and the hardware tests H1 to H6 named below are those of
`docs/SPEC_bp_3tx_200fps_lit.md` (appendix tables 3.1 to 3.9 and section 5), a specification
written on 2026-10-06 for the slope of 65 MHz/us; its section 1.2 records the decision of
2026-10-07. None of these tests had been run on 2026-10-07 for either configuration, and no
recording made with `base_line.cfg` or with `wave_bp.cfg` existed.

History of the configuration. Until 2026-10-05: chirp of 166 MHz/us, 128 samples at 6.25 Msps,
4.41 cm per bin, 4.9 MB/s (cfg file `bp_3tx_200fps.cfg`); the sessions of 2026-10-05 were
recorded with it, they replay from their own `config_used.cfg`, and hardware test H5 builds this
chirp in memory for its A/B comparison. 2026-10-06: `bp_3tx_200fps_lit.cfg`, slope 65 MHz/us,
4.50 cm per bin; its command lines are exactly those of today's `base_line.cfg`; no session was
recorded with it. 2026-10-07: these two cfg files and the three cfg files of other set-ups
(500 frames/s, point cloud at 10 frames/s, vital signs at 20 frames/s) were removed; since then
`configs/` holds `base_line.cfg` and `wave_bp.cfg`. The `config_sha256` in `meta.json` of a
Recorder session tells the three chirps apart: `715ea60b...` (old chirp, the four sessions of
2026-10-05), `9935c165...` (`base_line.cfg`), `3e88fcf8...` (`wave_bp.cfg`).

## 1. Radar hardware

| Item | Value | Status |
|---|---|---|
| Sensor | TI IWR6843AOP (antenna on package) on IWR6843AOPEVM Rev G, ES 2.0, xWR68xx MMW Demo 03.06.00.00 (SDK 3.6 LTS) | device |
| Capture | TI DCA1000EVM, FPGA 2.9, raw ADC over LVDS (up to 600 Mbit/s) and Ethernet (UDP); about 325 Mbit/s at the 25 us packet delay in use | device |
| Frequency band | 60-64 GHz; at most 4 GHz of continuous sweep and a slope of 250 MHz/us | device |
| Antennas | 3 TX, 4 RX, 12 virtual channels (TDM-MIMO, TX order 1, 3, 2); field of view 120 x 120 degrees | device |
| Virtual array | 12 elements on a 4 x 4 grid, 4 cells empty (L-shape) | device |
| Angular resolution | about 29 degrees in azimuth and elevation | derived from the 4-element aperture of the 4 x 4 grid, not measured |
| TX output power | 10 dBm; 6-bit phase shifter per TX (cfg: back-off 0 dB, phase shifter 0) | device; not measured |
| ADC | 12-bit, stored in 16-bit words; at most 12.5 Msps complex 1x (25 Msps real); IF bandwidth at most 10 MHz | device |
| High-pass filters of the receiver | HPF1: 175 / 235 / 350 / 700 kHz; HPF2: 350 / 700 / 1400 / 2800 kHz | device |
| Firmware constraint | chirp loops per frame >= 4 and a multiple of 4 (the demo hangs after sensorStart otherwise) | device |
| Angle / range calibration of the board | **not done** (`radarpipe calibrate`); it has to be made with the profile in use (`base_line.cfg` or `wave_bp.cfg`), a calibration made with another profile belongs to that profile | open item (hardware test H6) |

## 2. Chirp and frame

The values of the baseline, `configs/base_line.cfg` (the default). The rows that differ in the
WaveBP configuration are in section 2.1.

| Parameter | Value | Formula / meaning | Status |
|---|---|---|---|
| Start frequency f0 | 60.0 GHz | lower edge of the chip's band | device setting (60 GHz band: 6 of 19 papers; 77 GHz band: 13 of 19; 60.25 GHz in TI's IWR6843AOP vital-signs config) |
| Slope S | 65 MHz/us | the chip sets slope code 1795 = 64.997 MHz/us (0.005 % less); every number below uses 65 as written in the cfg, as `RadarConfig` does | paper (median of 7 papers; MMECG, RFcardi-CFT, radarODE; TI vital-signs config) |
| Idle time | 10 us | pause between two ramps | paper (3 of 5 papers; range 5-10 us) |
| ADC start / ramp end | 6 us / 60 us | swept band = S x 60 us = 3.90 GHz (60.00-63.90 GHz), ending 100 MHz below the 64 GHz band edge; ADC start + sampling window = 57.2 us, inside the ramp | paper (6 us: RFcardi-CFT, radarODE, TI vital-signs config, range 2-6 us; 60 us: 3 of 4 papers, range 35-60 us) |
| ADC rate, samples | 5.0 Msps complex 1x, 256 complex samples | sampling window 51.2 us | paper (5 Msps: median of 7 papers, range 2-8; 256 samples: 5 of 7 papers, the others 128; window 32-51 us in 5 papers, 50 us in the TI vital-signs config) |
| Sampled bandwidth B | 3.33 GHz (60.39-63.72 GHz) | S x 256 / 5.0 Msps = 3.328 GHz | derived (papers: 3.3-4.0 GHz in 10 of 11) |
| Centre of the sampled band | 62.05 GHz, wavelength 4.831 mm | f0 + S x (ADC start + half the window) | derived |
| Range resolution | 4.50 cm | c / (2 B) | derived (papers: 3.75-4.5 cm) |
| Maximum range | 11.53 m | 256 bins x 4.504 cm | derived |
| Beat frequency (IF) of the chest | 173 / 195 / 217 kHz at 0.40 / 0.45 / 0.50 m; 304 kHz at 0.70 m | 2 S R / c | derived |
| RX gain | 30 dB (rxGain 158) | | paper (2 of the 3 papers that report it: 10_Comprehensive, radarODE; 40 dB in the TI vital-signs config; 50 dB in mmBP at the wrist); ADC saturation at 0.40 m not checked (hardware test H4) |
| HPF1 corner | 175 kHz (lowest option) | first high-pass filter of the receiver | paper (TI IWR6843AOP vital-signs config; no blood-pressure paper reports it) |
| HPF2 corner / SNR of the chest | 350 kHz (lowest option) | the chest IF (173-217 kHz at 0.40-0.50 m) lies below this corner; cost about 2.6 dB against a steeper chirp (estimate, slide 3.5; not measured) | unvalidated until hardware test H5 (the corner equals the TI vital-signs config; no paper reports it) |
| Chirp period | 70 us (idle 10 us + ramp 60 us) | | derived |
| Chirps per frame | 12 (3 TX x 4 loops) | loops of one TX are averaged coherently | paper (12 chirps: ArrayPulse, Pardi; 4 loops: ArrayPulse, 1-2 loops in others); 4 is also the smallest number the firmware runs |
| Frame period | 5 ms = 200 frames/s | slow-time sampling rate of the chest motion | paper (5 ms: ArrayPulse, MMECG, RFcardi-CFT, Yu; 200 Hz in 8 of 18 papers, 13 of 18 within 100-250 Hz; WaveBP used 500; pulse shape needs about 15 Hz) |
| Duty cycle | 16.8 % | 12 x 70 us / 5 ms = 840 us of chirps per frame | derived (papers: 420-480 us per frame, RFcardi-CFT, ArrayPulse) |
| Data rate | 49 152 bytes/frame = 9.83 MB/s (78.6 Mbit/s) | 256 samples x 4 RX x 12 chirps x 4 bytes; 24 % of the DCA1000 capacity; about 590 MB per minute, about 14 GB per 24-minute session | derived; frame loss at this rate not tested (hardware test H2) |
| Phase per mm of chest motion | 2.60 rad (149 degrees) | 4 pi d / wavelength | derived |
| Unambiguous surface speed | +-0.24 m/s between frames | wavelength / 4 per frame | derived |
| Unambiguous speed inside a frame | +-5.75 m/s | wavelength / 4 per 210 us (3 chirps: the next chirp of the same TX) | derived |
| Distance radar to chest (placement, not in the cfg) | 0.40-0.50 m, nominal 0.45 m, measured with a laser | chest in range bins 9 to 11 | paper (50 cm in 4 papers; shared range 30-55 cm) |

For comparison, phase per mm at other carriers: 24 GHz 1.0 rad, 77 GHz 3.2 rad, 122 GHz 5.1 rad.
The chain therefore works in displacement (mm), which does not depend on the carrier.

### 2.1 Second configuration: WaveBP (`configs/wave_bp.cfg`)

The baseline with one cfg value changed, the chirp slope:
`profileCfg 0 60 10 6 60 0 0 66.5 1 256 5000 0 0 158` (baseline:
`profileCfg 0 60 10 6 60 0 0 65 1 256 5000 0 0 158`). Every other command line is the same in
both files. The rows of section 2 that change with the slope:

| Parameter | Baseline (`base_line.cfg`, the default) | WaveBP (`wave_bp.cfg`) | Status of the WaveBP value |
|---|---|---|---|
| Chirp slope (cfg) | 65 MHz/us (chip: slope code 1795 = 64.997 MHz/us) | 66.5 MHz/us (chip: slope code 1836 = 66.481 MHz/us, 0.03 % less) | adapted to WaveBP (slide 4.1; WaveBP sweeps 4 GHz, its slope is not reported) |
| Sweep | 60.00-63.90 GHz (3.90 GHz), ends 100 MHz below 64 GHz | 60.00-63.99 GHz (3.99 GHz), ends 10 MHz below 64 GHz (11 MHz with the slope the chip sets) | derived (WaveBP: 4 GHz) |
| Sampled band | 60.39-63.72 GHz (3.33 GHz) | 60.40-63.80 GHz (3.40 GHz; S x 256 / 5.0 Msps = 3.405 GHz) | derived |
| Range resolution / bin | 4.50 cm | 4.40 cm | derived |
| Maximum range | 11.53 m | 11.27 m (256 bins x 4.4025 cm) | derived |
| Chest IF at 0.40 / 0.45 / 0.50 m | 173 / 195 / 217 kHz | 177 / 200 / 222 kHz | derived |
| `config_sha256` (in `meta.json` of a Recorder session) | `9935c165521ff091abaf45de783085bebd9d1b4ca834d1fdabae6a603de1258d` | `3e88fcf81907d2275140d1e1b566ead516557e74f22f77d8992ca2c2b66b0576` | |

Also following the slope: centre of the sampled band 62.10 GHz and wavelength 4.827 mm with
`wave_bp.cfg` (baseline 62.05 GHz, 4.831 mm); chest IF at 0.70 m 311 kHz (baseline 304 kHz). The
2.6 dB of the HPF2 row is an estimate for the IF of the baseline; it has not been recomputed for
the IF of `wave_bp.cfg`. The same in both configurations: every other row of section 2 (phase
per mm 2.60 rad, chirp period, frame rate, duty cycle, data rate, RX gain, both HPF corners) and
the bin numbers of section 3: a chest at 0.40 / 0.45 / 0.50 m lies in range bin 9 / 10 / 11, the
gate 0.30-0.70 m is bins 7 to 15, the guard of 0.18 m is 4 bins, the CFAR minimum of 0.35 m is
bin 8.

How the WaveBP configuration is run (the Recorder, `radarpipe collect` and `hw_test_lit.py` take
the baseline when `--cfg` is left out; `record`, `live` and `calibrate` have no default cfg):

```
RadarBPRecorder.bat --cfg configs\wave_bp.cfg
python -X utf8 -m radarpipe record --cfg configs\wave_bp.cfg --frames 12000
python -X utf8 scripts\hw_test_lit.py --cfg wave_bp h1
```

In `scripts\hw_test_lit.py` the option `--cfg base_line|wave_bp` (default `base_line`) goes
before the test name; results go to `results\cfg_lit\<cfg>\` and captures to
`recordings\cfg_lit\<cfg>\`, so the results of the two configurations are kept apart. Which
sessions carry which `config_sha256`: `README.md`, section on the radar configuration.

## 3. Signal chain (in processing order)

| Step | Parameter | Value | Meaning | Status |
|---|---|---|---|---|
| Range FFT | bins, window | 256 (one per ADC sample), as implemented in `dsp/spectral.py` | one complex value per range bin and chirp | unvalidated |
| Virtual channels | mean over the 4 loops of each TX | | 12 channels per frame | unvalidated |
| Background | fast / slow time constant | 1 s / 20 s | static clutter estimate | unvalidated |
| Detection | range gate | 0.05-4.0 m | | unvalidated |
| Detection | CFAR guard / training / Pfa | 2 / 6 / 0.001 | cell-averaging CFAR on moving power | unvalidated |
| Detection | floor above the median bin | 8 dB | | unvalidated |
| Detection | minimum range of the offline point-cloud CFAR (`dsp/detection.py`) | 0.35 m (bin 8) | nearer bins hold the TX-to-RX leakage | unvalidated |
| Tracking | cluster radius, confirm, drop | 0.5 m, 5 of 8 updates, 1.2 s | | unvalidated |
| Body bin | bin of the tracked person | | where the displacement is taken | unvalidated (other papers select by periodicity or by a search) |
| Body bin | chest gate of the Recorder (`recorder/process.py`, `GATE_M`) | 0.30-0.70 m (bins 7 to 15) | the only ranges where the Recorder looks for the chest; stored as `chest_gate_m` in `meta.json` of the session | unvalidated (follows the 0.40-0.50 m placement; 0.2-1.5 m before 2026-10-06) |
| Body bin | own-body guard of the Recorder (`GUARD_M`) | 0.18 m (4 bins) | a mover this close to the chest bin is the subject; one farther away can be reported as somebody else | unvalidated |
| Body bin | body range of the offline `vitals` pipeline (`pipeline/stages.py`) | 0.30-0.70 m (bins 7 to 15) | default of `--range-min` / `--range-max` for the chest-bin search | unvalidated (0.3-1.5 m before 2026-10-06) |
| Channel combining | principal eigenvector of the moving part | | weights the 12 channels | unvalidated |
| DC removal | Taubin circle fit | | removes static reflections before the phase | paper (Vysotskaya 2023, Singh 2023); geometric fit not tested |
| Demodulation | unwrapped arctangent, linear detrend | | displacement in mm | standard |
| Movement gate | still < 6, slight < 20, moderate < 80 mm/s | BP withheld from "moderate" | unvalidated |
| Data-loss gate | 2 % of bytes over 3 s | rates and BP withheld | unvalidated |
| Breathing rate | band 0.1-0.5 Hz, 20 s window, spectral peak | | unvalidated |
| Heart rate | band 0.8-2.0 Hz live (0.8-3.0 for the benchmark) | | benchmark (Zenodo 60 GHz, ECG reference) |
| Heart rate | per-channel velocity spectra of 3 bins, 8 s windows, 1 s hop, 2nd-harmonic weight 0.5, Viterbi jump cost 15 /Hz | | benchmark (10 frames/s data; no reference at 200 frames/s) |

## 4. Blood-pressure model in the demo (to be replaced, see Blueprint 02)

| Item | Value | Status |
|---|---|---|
| Architecture | WaveBP mmFormer, width 192, 6 Transformer layers, 4.77 M parameters | paper (reduced: paper 256 x 12) |
| Training data | Erlangen, 24 GHz CW, 30 subjects supine (20 train / 10 held out) | mismatch with the device: carrier, CW vs FMCW, posture |
| Input | displacement and its 2nd derivative, 125 Hz, 1024 samples, band 0.5-15 Hz | unvalidated on the device |
| Error on unseen people | SBP 19.2 / DBP 13.6 mmHg mean absolute; always-the-mean: 17.9 / 13.9 | measured: no skill |
| Reporting | reading = 30 s of valid estimates; average = up to 3 readings in 10 min | unvalidated |

## 5. What is not known about this device

1. Accuracy of the displacement in mm (no test against a mechanical target with known motion).
2. Accuracy of beat timing and heart rate at 200 frames/s (no simultaneous ECG / PPG recording).
3. Whether the chest pulse shape repeats between sessions and distances.
4. Any blood-pressure error (no recording with a reference reading exists yet).
5. Sensitivity of the result to every "unvalidated" entry above.
