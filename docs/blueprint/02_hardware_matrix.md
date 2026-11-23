# Blueprint 02 - Hardware matrix

## A. Current radar (reference device)

The values of the baseline configuration, `configs/base_line.cfg`; the rows that differ in the
WaveBP configuration, `configs/wave_bp.cfg`, are in table A.1.

| Category | Parameter | Value |
|---|---|---|
| Sensor | Device | TI IWR6843AOP (antenna-on-package), ES 2.0 |
| Sensor | Firmware | mmWave SDK 03.06.00.00 |
| Sensor | Configuration | two cfg files from 2026-10-07: `configs/base_line.cfg` (baseline, the default) and `configs/wave_bp.cfg` (WaveBP, slope 66.5 MHz/us, with `--cfg configs\wave_bp.cfg`); history: `bp_3tx_200fps_lit.cfg` of 2026-10-06 had the command lines of today's `base_line.cfg`, before that a chirp of 166 MHz/us; those cfg files were removed on 2026-10-07 |
| Capture | Raw-data board | TI DCA1000EVM, FPGA 2.9, LVDS to Ethernet (UDP) |
| RF | Radar type | FMCW |
| RF | Start frequency | 60.0 GHz |
| RF | Swept band | 60.00-63.90 GHz (3.90 GHz) |
| RF | Sampled bandwidth | 3.33 GHz (60.39-63.72 GHz) |
| RF | Centre of sampled band / wavelength | 62.05 GHz / 4.831 mm |
| RF | Chirp slope | 65 MHz/us (common value of the papers) |
| Antennas | TX / RX | 3 / 4 |
| Antennas | MIMO mode | TDM, TX order 1-3-2, 12 virtual channels |
| Antennas | Virtual array | 12 elements on a 4 x 4 grid, 4 cells empty (L-shape) |
| Antennas | Angular resolution | about 29 deg azimuth and elevation (derived, not measured) |
| ADC | Sample rate | 5.0 Msps, complex 1x (I/Q), 12-bit ADC stored in 16-bit words |
| ADC | Samples per chirp | 256 (sampling window 51.2 us) |
| Receiver | RX gain / HPF1 / HPF2 | 30 dB / 175 kHz / 350 kHz |
| Receiver | Beat frequency (IF) of the chest | 173-217 kHz at 0.40-0.50 m, below the HPF2 corner; loss of SNR not measured |
| Timing | Chirp period | 70 us (idle 10 us, ramp 60 us) |
| Timing | Chirps per frame | 12 (3 TX x 4 loops) |
| Timing | Frame rate (slow-time sampling) | 200 frames/s |
| Timing | Transmit duty cycle | 16.8 % |
| Range | Resolution | 4.50 cm |
| Range | Maximum | 11.53 m |
| Motion | Phase per 1 mm displacement | 2.60 rad (149 deg) |
| Motion | Unambiguous surface speed (frame to frame) | +-0.24 m/s |
| Data | Frame size / data rate | 49 152 bytes / 9.83 MB/s (78.6 Mbit/s) |
| Network | PC / DCA1000 address, ports | 192.168.33.30 / 192.168.33.180, UDP 4096 and 4098 |
| Setup | Body site, posture, distance | chest, seated, 0.40-0.50 m (nominal 0.45 m, measured with a laser) |
| Status | Board angle / range calibration | not done (to be made with the configuration in use, `base_line.cfg` or `wave_bp.cfg`) |
| Status | TX output power | not measured (data sheet 10 dBm, configured back-off 0 dB) |

### A.1 The two configurations: baseline against WaveBP

`wave_bp.cfg` is `base_line.cfg` with one cfg value changed, the chirp slope (adapted to WaveBP,
which sweeps 4 GHz and does not report its slope). The rows of table A that change with the
slope are in the table below and in the line under it; every other row of table A is the same
in both. As of 2026-10-07 no session has been recorded with either configuration and the
hardware tests H1 to H6 have not been run for either.

| Parameter | Baseline, `configs/base_line.cfg` (the default) | WaveBP, `configs/wave_bp.cfg` |
|---|---|---|
| Chirp slope (cfg) | 65 MHz/us | 66.5 MHz/us |
| Sweep | 60.00-63.90 GHz (3.90 GHz) | 60.00-63.99 GHz (3.99 GHz) |
| Sampled band | 60.39-63.72 GHz (3.33 GHz) | 60.40-63.80 GHz (3.40 GHz) |
| Range resolution / bin | 4.50 cm | 4.40 cm |
| Max range | 11.53 m | 11.27 m |
| Chest IF at 0.40 / 0.45 / 0.50 m | 173 / 195 / 217 kHz | 177 / 200 / 222 kHz |
| `config_sha256` (in `meta.json` of a Recorder session) | `9935c165521ff091abaf45de783085bebd9d1b4ca834d1fdabae6a603de1258d` | `3e88fcf81907d2275140d1e1b566ead516557e74f22f77d8992ca2c2b66b0576` |

Centre of the sampled band / wavelength with `wave_bp.cfg`: 62.10 GHz / 4.827 mm.

How the WaveBP configuration is run (`radarpipe recorder`, `radarpipe collect` and
`scripts\hw_test_lit.py` take `base_line.cfg` when `--cfg` is left out):

```
RadarBPRecorder.bat --cfg configs\wave_bp.cfg
python -X utf8 -m radarpipe record --cfg configs\wave_bp.cfg --frames 12000
python -X utf8 scripts\hw_test_lit.py --cfg wave_bp h1
```

In `scripts\hw_test_lit.py` the option `--cfg base_line|wave_bp` goes before the test name;
results go to `results\cfg_lit\<cfg>\`, captures to `recordings\cfg_lit\<cfg>\`.

## B. Current radar against the hardware of the papers and public data sets

"n/s" = not stated in the source I read; "n/v" = not verified by me (title or abstract only).

| | **This project** | WaveBP (Hu 2024) | Erlangen data set (Schellenberger 2020) | Zenodo 110-subject data set (2026) | Vysotskaya 2023 | RF-BP (Wang 2024) | mmRBP (Liu 2025) | 120 GHz data set (Wu 2026) |
|---|---|---|---|---|---|---|---|---|
| Radar device | TI IWR6843AOP | TI IWR1443BOOST | six-port lab radar | TI IWR6843ISK / ISK-ODS | Infineon 60 GHz, model n/v | Novelda X4M05 | TI IWR1642 | custom |
| Capture | DCA1000, raw ADC | DCA1000, raw ADC | raw I/Q | range FFT stored | n/v | n/v | n/s | raw |
| Radar type | FMCW | FMCW | CW | FMCW | FMCW | IR-UWB | FMCW | FMCW |
| Carrier | 60-64 GHz | 77 GHz | 24 GHz | 60.25 GHz | 60 GHz | n/v | 77 GHz | about 120 GHz |
| Bandwidth | 3.33 GHz sampled (3.90 GHz swept); with `wave_bp.cfg` 3.40 GHz (3.99 GHz) | 4 GHz | none | 0.48 GHz | n/v | n/v | n/s | n/v |
| Range resolution | 4.5 cm; with `wave_bp.cfg` 4.4 cm | 3.75 cm (derived) | no range bins | 31 cm | n/v | n/v | n/s | n/v |
| TX x RX | 3 x 4, TDM | 3 x 4, two TX fired together | 1 x 1 | 2 x 4 | n/v | 1 x 1 | 2 x 4 | n/v |
| Slow-time rate | 200 Hz | 500 Hz | 2000 Hz | 10 Hz | n/v | 200 Hz | 100 Hz | about 333 Hz |
| Samples per chirp | 256 | 256 | - | 64 | n/v | - | n/s | n/v |
| Body site | chest | chest | chest | chest | n/v | chest | wrist | chest |
| Posture | seated | seated | supine | seated and lying | n/v | n/v | n/s | n/v |
| Distance | 0.40-0.50 m | about 0.3 m | about 0.4 m | n/v | n/v | 0.3-0.6 m | 0.15 m | about 0.6 m |
| BP reference | none yet (Omron planned) | CNAP continuous | continuous, 200 Hz | one cuff reading per person | CNAP continuous | cuff | cuff | cuff after each recording |
| Other references | none yet | ECG, PPG | ECG, ICG | ECG, accelerometer | n/v | n/v | contact pulse sensor | ECG, PPG, respiration |
| Subjects | 0 with a BP label | 43 | 30 | 110 | 55 | 70 | 15 | 24 |
| Data public | - | no | yes | yes | no | n/v | no | yes (login) |
| Same radar family as this project | - | no (77 GHz TI) | no | **yes** | carrier only | no | no (77 GHz TI) | no |

Reading the matrix: the only public data from the same radar family (Zenodo) has a slow-time
rate of 10 Hz and one blood-pressure reading per person, so it cannot train a pulse-shape model;
the only public data with continuous blood pressure (Erlangen) comes from a 24 GHz CW radar
without range bins. No public data set matches this device in carrier, radar type, slow-time
rate and blood-pressure reference at the same time.
