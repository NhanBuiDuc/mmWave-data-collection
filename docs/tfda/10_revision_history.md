# 10 Revision Level History (修訂歷史紀錄)

| Version | Date | Changes | Relation to the previous version |
|---|---|---|---|
| 0.1.0 | 2026-09-28 | Raw-ADC capture through the DCA1000, per-stage processing with figures, point cloud and vital-sign pipelines; seven blood-pressure algorithms from the literature with evaluation and baselines; live 3-D view | first version |
| 0.2.0 | 2026-09-30 | Live tracking rewritten (background, CFAR, Kalman tracker, breathing hold, sensor-disturbance events); all usable range bins of complex sampling; device check before a live session and NO DATA watchdog; chest / wrist site detection; formulas re-checked against the papers (PTT search, pulse-wave inflection, evaluation metrics, DualStage and RF-BP networks); ellipse correction for the Erlangen data | detection reliability and algorithm corrections |
| 0.3.0 | 2026-10-01 | Distance: sub-bin interpolation, nearest surface, smallest-of CFAR for strong peaks; direction from the full 12-element array; board calibration; movement level with graph; frame-reassembly defects fixed (duplicates, skipped slots); generic slow-time DSP moved to `dsp/slowtime.py`; risk controls: BP withheld on movement and wrong body site, model integrity, audit log, UDP input validation, product notice; ISO 81060-2 data-set check, bench scoring, generated dossier | first version with the TFDA dossier |
| 0.3.1 | 2026-10-01 | Performance: vital signs and BP moved to their own thread (the tracking loop no longer waits for them); BP pipeline uses the tracked position instead of searching again; direction search separable with cached array geometry; movement measure batched; the window redraws only for a new snapshot. Per-update time on a recording: median 63 -> 17 ms, worst 1202 -> 32 ms. Radar boot retried once; vital signs held during movement; models loaded weights-only | same functions and outputs; **current** |

Released models (see `models/manifest.json` for the digests):

| Model | Trained on | Status |
|---|---|---|
| `wavebp_erlangen.pt` | Erlangen phase 1 (30 subjects), 3 folds by subject, 8 epochs | population model, not better than baselines on unseen people; investigational |
| `wavebp_erlangen_v2.pt` (default since 2026-10-01) | Erlangen phase 1 with ellipse correction; one fold (20 training subjects), checkpoint at epoch 49 of 100; mmFormer 192 x 6 with positional encoding | held-out 10 subjects: uncalibrated SBP / DBP MAE 19.2 / 13.5 (mean predictor 17.9 / 13.9), with cuff offset 10.9 / 8.7 (carry calibration 10.1 / 8.9): not better than baselines or than the previous model; investigational |
| `trccbp_public.pt` | TRCCBP public set | no skill on unseen subjects; kept for comparison only |
| `bp_prior_zenodo.json` | Zenodo 16760684 participants (110 people) | optional population prior for the level; not a measurement |

The 100-epoch run (`models/wavebp_run_100`) continues; its held-out curve shows over-fitting from about
epoch 10 (training loss 78 -> 2.6, held-out error unchanged).

## 0.3.2 (2026-10-01)

* New command `radarpipe collect` and module `bp/session.py` (SRS-BP-009): a radar recording
  bracketed by two reference readings, mean reference, rejection of unstable references
  (> 12 / 8 mmHg), of movement, absence, a second person and incomplete recordings; rejected
  pairs stay in the session sheet with the reason; subject codes only; audit event
  `paired_measurement`.
* New document 16 (measurement setup and paired data collection).
* No change to detection, tracking or the BP estimate.

## 0.3.3 (2026-10-01)

* New static security check (`regulatory/static_check.py`, SRS-SEC-006, document 13c, generated).
* Fixed its four findings: the DCA1000 command and data sockets listened on every network
  interface and now listen only on the radar interface (192.168.33.30); training checkpoints
  are loaded with `weights_only=True`.
* Risk of the change: a PC whose Ethernet adapter does not have the static address now gets a
  clear error at start instead of silence. To be confirmed on the device with `radarpipe check`
  and one live session.

## 0.3.4 (2026-10-01)

* Found on the device: 77 % of the radar's UDP data did not reach the application (the Ethernet
  adapter counted every packet; the application received exactly about 1 MiB per second in a
  0.23 s burst each second). Cause outside radarpipe and not yet identified (anomaly A-10).
  Before this release such data were zero-filled and processed as valid: hazard H-06 was rated
  as controlled although it was not.
* New risk control SRS-DAT-006: the share of lost bytes is measured over 3 s; above 2 % breathing
  rate, heart rate and blood pressure are withheld, the share is displayed, and the events
  `data_loss` / `data_loss_end` are written to the audit log.

## 0.3.5 (2026-10-01)

* Paired data collection follows physiological states (baseline, early recovery, late recovery)
  instead of fixed durations (document 16, section 5).
* SRS-BP-009 changed: readings are timed; in recovery the reference is interpolated in time at
  the middle of the recording and the pair is no longer rejected for the difference of the two
  readings (that difference is the expected fall of BP); the 12 / 8 mmHg limit applies at rest
  only. New sheet columns: reading times, spread, kind of label, minutes after the exercise.
  A sheet written by an earlier version is not extended.
* New draft documents 17 (Chinese label and instructions for use) and 18 (usability engineering
  plan). Neither is reviewed; no usability evaluation has been done.

## 0.3.6 (2026-10-02)

* Heart rate (live view and offline summary) now comes from `dsp/heart_rate.py`: short-time
  velocity spectra of every virtual channel of the body's three range bins, summed, with the
  rate tracked over the 40 s history (Viterbi) instead of the largest peak of one spectrum.
  Verification on public data with an ECG reference (`scripts/bench_vitals_public.py`, 60 GHz
  IWR6843, 10 frames/s; method chosen on participants 1-55, numbers below from participants
  56-110, 887 windows): mean absolute error 15.5 -> 12.5 /min, median error 10.8 -> 5.7 /min,
  within 5 /min 33 % -> 48 %. After exercise the error stays large (within 5 /min in about a
  third of the windows). No reference exists for this project's own 200 frames/s recordings;
  there the new and the old estimator agree (55-63 /min at rest).
* Rejected by the same benchmark and not shipped: second-derivative spectra (128-170 /min on
  resting 200 frames/s recordings), notches at breathing harmonics, range bin chosen by
  autocorrelation, harmonic-constrained multivariate VMD.
* `radarpipe collect` stores the BP model's own estimate for the recording (radar only, no
  reference reading used) and its error against the reference; `radarpipe bp-error` summarises
  the error over a session sheet and compares it with always saying the mean reference.
* Performance of the live path: the plotting library is no longer imported by it (1.1 s stall at
  the first update), the ring buffer hands out only the range bins a consumer needs (a 50 MB
  copy per second before), the background is updated per block in closed form.
* One training loop (`bp/training.py`) for all BP networks; checkpoint format unchanged.
* New reader for public recordings (`io/public_data.py`); third-party pickles are loaded with
  an unpickler that accepts numpy arrays only.
* Live view: the heart rate uses the resting band (48-120 /min; the live view measures a seated
  person at rest). With the wide band a first session on the device showed the rate jumping to
  the 2nd harmonic (about 70 <-> 140-155 /min) while the person moved; no reference exists for
  those data. Held-out benchmark at rest with the live settings: within 5 /min in 62 % (sitting)
  and 74 % (lying) of the windows, against 32 % and 50 % for the single spectrum.
* Blood pressure is reported like an upper-arm monitor (`bp/readings.py`): one reading = mean of
  the model estimates of 30 s of uninterrupted valid conditions, discarded when the person
  moves; average = mean of up to 3 readings within 10 minutes. The "median of the last 6
  estimates" is gone. Audit event `bp_reading`.
* Live window: the plots of chest displacement, BP waveform, BP trend and power along range were
  removed, with the data the engine prepared for them; values are shown as numbers.
* `radarpipe collect` accepts the monitor's pulse rate as a third number (SBP/DBP/PR) and stores
  radar heart rate minus pulse rate with every pair. The live window and the headless output
  mark the blood-pressure value as experimental.
