# 02 Software Description (醫療器材軟體之描述)

## What the software does

`radarpipe` receives raw ADC samples of a 60 GHz FMCW radar and reports, for one adult in front
of the radar:

| Function | Output | Requirement |
|---|---|---|
| Presence and tracking | empty / present in place / present walking; position in a 3-D view | SRS-DET-001, -002, -003, -005 |
| Distance and direction | nearest surface and body centre (m); azimuth, elevation (deg) | SRS-DET-004, -006, -009 |
| Movement level | body-surface speed (mm/s); still / slight / moderate / strong; one-minute graph | SRS-DET-007 |
| Sensor disturbance | "something covers the radar", "the radar moved" | SRS-DET-008 |
| Breathing rate, heart rate | per minute, with a confidence | SRS-VIT-001 |
| Body site | chest / wrist / unclear, with the evidence | SRS-VIT-002 |
| Blood pressure | SBP / DBP (mmHg), predicted waveform, trend; withheld when the conditions are not met | SRS-BP-001 to -005 |
| Evidence | recordings, per-stage figures, audit log, accuracy evaluation | SRS-BP-006, -007, SRS-SEC-003 |

## Operating environment

| Item | Value |
|---|---|
| Programming language | Python 3.10 (no compiled code of our own) |
| Hardware platform | PC, x86-64, 8 GB RAM or more; optional NVIDIA GPU for model training only |
| Operating system | Microsoft Windows 10 / 11 (64 bit) |
| Sensor | TI IWR6843AOPEVM radar (60-64 GHz, 3 TX, 4 RX) + TI DCA1000EVM capture card |
| Interfaces | USB serial (radar command port, 115200 baud); Ethernet point to point, UDP 4096 (control) and 4098 (raw data) from 192.168.33.180 to 192.168.33.30 |
| User interface | Command line (`radarpipe ...`) and one window (PyQt5 / pyqtgraph) |
| Storage | Local files only: recordings, results, models, `calibration.json`, `logs/audit-*.jsonl` |
| Network | None beyond the point-to-point radar link; no internet access, no remote service |

## Off-the-shelf (OTS) software

| Component | Role | Version control |
|---|---|---|
| TI mmWave SDK out-of-box demo 03.06.00.00 (radar firmware) | Generates chirps, streams ADC samples over LVDS; unmodified | Firmware banner read and logged at every start |
| DCA1000EVM FPGA 2.9 | LVDS to UDP | Version read at every start |
| numpy, scipy | Numerics | Listed with versions in the SBOM (13b) |
| PyTorch | Neural-network inference and training | SBOM |
| PyQt5, pyqtgraph, PyOpenGL, matplotlib | Display, figures | SBOM |
| pyserial | Radar command port | SBOM |
| h5py | Reading public training data (not used at run time) | SBOM |

## Algorithms in one paragraph

Range FFT of every chirp; TDM-MIMO virtual channels; an exponentially averaged background removes
static clutter; CA-CFAR (smallest-of variant for strong peaks) finds moving range bins; the
direction comes from the 12-element virtual array; points are clustered and followed by a
constant-velocity Kalman tracker. For the tracked bin, the channels are combined along the
principal eigenvector, the static reflection is removed by a circle fit and the unwrapped phase
gives the displacement (lambda / 4 pi per radian). Breathing and heart rate are spectral peaks of
that displacement. Blood pressure comes from a registered algorithm (document 12); the default is
WaveBP, a U-Net + Transformer network that maps 8.2 s of displacement to an arterial pressure
waveform. Details: document 06.
