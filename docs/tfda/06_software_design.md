# 06 Software Design Specification (軟體設計規格, SDS)

How each requirement of document 04 is implemented. File paths are relative to `src/radarpipe/`.

## Data acquisition

| Requirement | Design | Implementation |
|---|---|---|
| SRS-DAT-001 | `RadarConfig.from_file` parses `channelCfg`, `profileCfg`, `chirpCfg`, `frameCfg`, `adcbufCfg`; properties derive range resolution c fs / (2 S N), number of range bins (N for complex 1x sampling), frame rate, wavelength; `range_axis_m`, `range_bin`, `bin_gate` are the only range-to-bin conversions | `config.py` |
| SRS-DAT-002 | 2-lane LVDS interleaving undone for either I/Q order (`adcbufCfg` sample swap) | `io/recording.py` |
| SRS-DAT-003 | Ring of 64 frames indexed by byte offset; a per-byte "received" mask makes duplicates harmless; a jump beyond the ring clears the skipped slots; a frame is emitted when data two frames ahead has arrived | `live/stream.py` `FrameAssembler` |
| SRS-DAT-004 | The engine thread measures the time since the last frame; after `LiveParams.no_data_s` (2 s) it publishes a snapshot with `no_data_s` set and all person data removed | `live/engine.py` `_no_data` |
| SRS-DAT-005 | `diagnostics.run_all` checks FTDI and CP2105 USB devices, the radar CLI `version` reply, the Ethernet adapter (link, address, network category) and the DCA1000 system-alive reply; `cli._live` refuses to start on any FAIL | `io/diagnostics.py`, `cli.py` |

## Detection

| Requirement | Design | Implementation |
|---|---|---|
| SRS-DET-001, -002 | Background = exponential moving average per (channel, bin), time constant 1 s, initialised from the mean of a 1 s learning period. Motion power = mean abs(x - background)^2 over 0.25 s. Detection = CA-CFAR along range (guard 2, train 6, Pfa 1e-3) and >= 8 dB above the median bin; smallest-of CFAR in addition for cells >= 15 dB above that floor; cells whose current power fell 3 dB below the background are rejected (someone left). Confirmation after 5 hits in 8 updates; removal after 1.2 s without a hit (or half the track's age) | `live/tracking.py` `Background`, `detect`, `Tracker` |
| SRS-DET-003 | A confirmed track with >= 20 hits and no current detection is kept while the 0.1-0.6 Hz displacement of its bin is periodic (autocorrelation peak >= 0.3) | `tracking.breathing_score`, `Tracker._keep` |
| SRS-DET-004 | Range of a peak = vertex of the parabola through the peak and its neighbours in dB (`spectral.interpolate_peak`), minus the calibrated range bias. Nearest surface = closest range-profile peak within 10 dB of the cluster's strongest | `tracking.detect`, `tracking.cluster` |
| SRS-DET-005 | Points within 0.5 m form a cluster; constant-velocity Kalman filter in (x, y) with range sigma 0.06 m and cross-range sigma r tan(25 deg); Mahalanobis gate chi2 = 13.8; greedy assignment; speed cap 3 m/s; coasting velocity decays with 0.3 s; positions kept within +-75 deg of boresight | `tracking.Tracker` |
| SRS-DET-006 | Principal eigenvector of the bin's channel covariance = array response. Coarse direction from phase differences of neighbouring antennas of the same TX; refined by maximising the 12-element beamformer within +-1.2 rad of it (two nested grids, final step 0.01 rad). kx = pi sin(az) cos(el), ky = pi sin(el) | `dsp/angle.py` `array_direction` |
| SRS-DET-007 | Per bin around the track: eigen-combine, circle-fit, unwrap; v = d(phase)/dt lambda / (4 pi); RMS over 1 s, power-weighted over +-2 bins; the track speed replaces it above 0.25 m/s; smoothed with weight 0.4 per update | `tracking.surface_speed_mm_s`, `motion_speed`, `motion_level` |
| SRS-DET-008 | Near flag: power of the bins <= 9 cm more than 6 dB above their 20 s average. Radar moved: >= 60 % of the strong static reflectors change by their own power and the changed ones span >= 1 m of range; then the background is re-learnt and tracks restart | `tracking.near_radar`, `scene_changed` |
| SRS-DET-009 | From one target on boresight: correction of element i = minus the phase of its principal-vector entry relative to element 0; range bias = interpolated peak range minus the measured distance; stored in `calibration.json`, applied in `angle.virtual_array` and to reported ranges | `calibration.py`, `cli._calibrate` |

## Vital signs and body site

| Requirement | Design | Implementation |
|---|---|---|
| SRS-VIT-001 | Displacement of the tracked bin (eigen-combining, Taubin circle fit, unwrapped phase times lambda / 4 pi, linear detrend). Band-pass 0.1-0.5 Hz and 0.8-2.0 Hz (Butterworth, zero phase). Rate = largest spectral peak; the heart peak skips 2x and 3x the breathing rate. Confidence = energy near the peak / rest of the band | `dsp/slowtime.py`, `dsp/vitals.py` |
| SRS-VIT-002 | Five rules scored with weight * tanh((value - centre) / scale): range, breathing amplitude, cardiac amplitude, breathing-to-cardiac ratio, rise fraction of the pulse; decision with a margin, evidence listed | `bp/site_type.py` |

## Blood pressure

| Requirement | Design | Implementation |
|---|---|---|
| SRS-BP-001 | Algorithms are registered with their body site, stages and model kind; the estimator for the model's kind returns SBP, DBP and a label | `pipeline/bp/*`, `bp/estimators.py`, `bp/wavebp.py`, `bp/nets.py` |
| SRS-BP-002 | `--cuff SBP/DBP` validated (two numbers, 60 <= DBP < SBP <= 260); the first estimate is matched to it, later ones keep the offset | `cli._parse_cuff`, `engine._bp_level` |
| SRS-BP-003 | `registry.site_mismatch(algorithm, decision)`; a mismatch clears the value and shows the reason | `pipeline/bp/registry.py`, `engine._bp_invalid` |
| SRS-BP-004 | Movement level moderate or strong clears the value and shows the reason | `engine._bp_invalid` |
| SRS-BP-005 | The model label states population / calibrated and the error on unseen people; `--level prior` labels the value as a population prior with its typical error | `bp/estimators.model_label`, `bp/prior.describe` |
| SRS-BP-006 | Error = estimate - reference. Criterion 1: abs(mean) <= 5, SD <= 8. Criterion 2: SD of subject means <= sigma solving P(abs(e) <= 10) = 0.85. BHS, IEEE 1708, PTE, BP-change metrics, skill on shared rows; leave-one-subject-out with calibration readings kept out of the score | `bp/evaluate.py`, `bp/workflow.py` |
| SRS-BP-007 | Counts subjects, pairs, pairs per subject, sex shares and the six BP-distribution shares against ISO 81060-2 | `bp/clinical.py`, `cli._bp_validate` |
| SRS-BP-008 | Checkpoint after every epoch (weights, optimiser, schedule, RNG, epoch) written atomically, with a signature of data size, settings and model | `bp/wavebp.train` |

## Security, evidence, labelling

| Requirement | Design | Implementation |
|---|---|---|
| SRS-SEC-001 | `recvfrom`; a datagram is used only if the sender is 192.168.33.180, it is longer than the 10-byte header, its payload is non-empty, even and <= 1470 bytes | `io/dca1000.read_data_packet` |
| SRS-SEC-002 | SHA-256 of the model file compared with `models/manifest.json`: verified / unlisted (marked UNVERIFIED) / modified (refused, exit code 3) | `integrity.py`, `cli._live` |
| SRS-SEC-003 | JSON lines; every record holds the SHA-256 of the previous line; `audit-verify` walks the chain | `audit.py` |
| SRS-SEC-004 | Recording meta, audit log and session CSV hold a subject code only | record formats |
| SRS-SEC-005 | Installed distributions of the listed components with version, licence, source, package URL | `regulatory/dossier.sbom` |
| SRS-LBL-001 | One notice string and one identification function used by the console, the window and the audit log | `labeling.py` |
