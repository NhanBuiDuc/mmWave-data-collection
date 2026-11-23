# 08 Software Development Environment (軟體開發環境)

Summary of the life-cycle plan, configuration management and maintenance required for a Moderate
level of concern (IEC 62304 Class B).

## Life cycle

| Activity (IEC 62304) | How it is done here | Record |
|---|---|---|
| 5.1 Development planning | This document; layers and units in document 05 | docs/tfda |
| 5.2 Requirements analysis | Requirements as data with acceptance criteria | `regulatory/requirements.py`, document 04 |
| 5.3 Architectural design | Units, data flow, states, threads | document 05 |
| 5.4 Detailed design | Design per requirement | document 06 |
| 5.5 Unit implementation and verification | One test class per unit; simulated signals with known answers | `tests/` |
| 5.6 Integration testing | Pipelines and the live engine run end to end on simulated radar cubes and on recordings | `tests/test_live.py`, `tests/test_safety.py` |
| 5.7 System testing | Bench protocols with the real device | document 09, `radarpipe bench` |
| 5.8 Release | Version bump, regenerated dossier, registered model digests | documents 09b, 10, `models/manifest.json` |
| 6 Maintenance | Problem reports become anomalies (document 11); every change re-runs the suite | below |
| 7 Risk management | Hazards as data tied to requirements | `regulatory/hazards.py`, document 03 |
| 8 Configuration management | below | |
| 9 Problem resolution | Reproduce with a recording, add a failing test, fix, regenerate the dossier | document 11 |

## Configuration management

| Item | Identification | Control |
|---|---|---|
| Source code | `radarpipe.__version__` (also in `pyproject.toml`), shown on every screen and audit record | **Open item:** the project folder is not yet under a version-control system. A registration requires one (Git with reviewed merges) under the manufacturer's ISO 13485 procedures. |
| Model files | SHA-256 in `models/manifest.json`; verified at every start | `radarpipe model-register`; a modified model is refused |
| Board calibration | `calibration.json` with its source recording | `radarpipe calibrate`; state logged at session start |
| Radar configuration | `.cfg` profile copied into every recording | `configs/` |
| Third-party software | Name, version, licence, source | `sbom.json`, document 13b; pins: numpy 1.24.4, pyqtgraph 0.13.3 |
| Radar firmware | Boot banner (mmWave SDK demo 03.06.00.00) read at start | logged per recording |
| Training runs | Run directory with settings, per-epoch checkpoints, held-out curve | `models/wavebp_run*/` |
| Training data | Public data sets with their sources; processing version tag in the cache name | `bp/datasets.py` |

## Tools

| Tool | Version | Use |
|---|---|---|
| Python | 3.10 | Implementation and tests |
| unittest (standard library) | - | Unit, integration and regression tests |
| PyTorch | see SBOM | Model training and inference |
| Conda environments `ncs2` (run time) and `radar-gpu` (training) | - | Reproducible environments |

## Coding rules (summary)

Pure functions in `dsp` and `bp`; units in names (`_m`, `_s`, `_hz`, `_mm`, `_db`); one
implementation per quantity (range axis, displacement, CFAR threshold); no mutable default
arguments; device and file access only in `io` and `live`; every exception that would end a
thread is logged with its reason.

## Maintenance

A change is released when (1) the test suite passes, (2) `radarpipe dossier` regenerates the
traceability and verification results without a failing or unmapped safety requirement, (3) the
revision history and the anomaly list are updated, (4) changed models are re-registered after
their evaluation. Security updates of third-party components follow the plan in document 13.
