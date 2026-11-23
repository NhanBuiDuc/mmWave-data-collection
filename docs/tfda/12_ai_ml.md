# 12 AI/ML technical items (人工智慧/機器學習技術之醫療器材軟體查驗登記技術指引, 109.9)

## 三(一) Software overview

Blood pressure is estimated by a machine-learning model from the radar displacement signal. The
algorithm is **locked** (閉鎖式): the model file is fixed at release, identified by its SHA-256
digest (SRS-SEC-002) and never changes during use. No adaptive (演進式) learning; a new model is a
new release with a new evaluation. Product form: quantitative measurement, not CADe / CADx /
triage.

Target performance (to be demonstrated, document 14): mean error within +-5 mmHg and standard
deviation <= 8 mmHg against the reference (ISO 81060-2 criterion 1), and criterion 2 per subject.
**Current performance does not meet this target** (section 七).

## 三(二) Algorithm architecture

| Item | Description |
|---|---|
| Detection principle | Chest-wall displacement from the radar phase carries the cardiac and respiratory motion; the model maps it to the arterial pressure waveform |
| Model | WaveBP "mmFormer" (Hu et al., IMWUT 2024): 1x1 input convolution; 4-level U-Net encoder with (1 x 11) convolutions, InstanceNorm, LeakyReLU(0.3), widths 16, 32, 64, 128, stride-2 down-sampling; attention shortcut per level; Transformer bottleneck (released model: width 128, 4 layers, 8 heads; run in progress: 192, 6 layers, positional encoding); transposed-convolution decoder with skip connections; 5 output heads ("experts") by AHA blood-pressure category |
| Input | 2 channels x 1024 samples at 125 Hz (8.19 s): displacement band-passed 0.5-15 Hz and its second derivative, each normalised to zero mean and unit SD per window |
| Output | Arterial pressure waveform, 1024 samples (mmHg); SBP / DBP = median of the beat maxima / minima of the central part (1 s trimmed at each end) |
| Loss | mean squared error + 100 x (1 - Pearson correlation) |
| Training | Adam, learning rate 2e-4 with cosine decay to 1/20, batch 32, random sign-flip of the input; checkpoint per epoch |
| Other algorithms in the software | Regression on pulse transit time, pulse-wave morphology and cardiac timing; TRCCBP, RF-BP, DualStage networks. None has a released model for use; documented in the project README |

## 四 Data

| Item | Training data of the released model |
|---|---|
| Source | Erlangen "phase 1" data set, Schellenberger et al., Scientific Data 2020 (CC BY 4.0) |
| Population and clinical meaning | 30 healthy volunteers (14 M, 16 F), about 31 +- 10 years, **supine** on a tilt table; scenarios resting, Valsalva, apnoea, tilt up, tilt down |
| Acquisition | 24 GHz continuous-wave six-port radar aimed at the chest at about 40 cm, I/Q at 2000 Hz; reference: Task Force Monitor continuous finger pressure (CNAP) at 200 Hz, synchronised by the data set's authors |
| Amount | 135 recordings, 24.0 h; 10 130 valid non-overlapping windows; 26 912 training windows per fold at stride 256 |
| Reference values | SBP 112.4 +- 19.4 mmHg (60-171), DBP 77.9 +- 14.6 (32-134); per-subject mean SBP 112.2 +- 16.0; AHA categories of the windows: hypotension 16 %, normal 39 %, elevated 1 %, stage 1 24 %, stage 2 21 % |
| Processing | Ellipse or circle correction of the I/Q (whichever leaves the more constant radius), phase to displacement, resampling; windows with missing, out-of-range or flat reference pressure removed; processing version tag in the cache name |
| Sampling bias | Young, healthy, supine, one site, one radar type, finger-cuff reference. **Not representative of the intended population** (seated adults of all ages incl. hypertensive; 60 GHz FMCW radar) |
| Split | By subject: test subjects never appear in training (3 folds of 10 subjects for the released model). The first 3 windows of a test subject are calibration windows and are excluded from every score |
| Data not used for training | Zenodo 16760684 (110 people, 10 Hz radar, one cuff value each): only for the optional level prior. PolyPulse example (1 person), Erlangen heart-sound set (no pressure) |

## 五 Use environment and information security

Environment limits: one adult, seated or lying still, chest facing the antenna at 0.3-1.0 m, no
other moving person within the field of view; operator trained in aiming and calibration. The
software has no wireless or internet function; the wired radar link is covered in document 13.

## 六 Functional verification and presentation of results

Software validation documents 1-11 are in this folder. Presentation of the output:

1. How the result is shown: SBP / DBP in mmHg with the median of the last estimates, the
   predicted waveform, a trend plot, and one line naming the model, how the level was obtained
   and the measured error on unseen people.
2. Limits shown with the result: "INVESTIGATIONAL - not for diagnosis. Confirm blood pressure
   with a validated cuff device." No value is shown for a moving body, a non-matching body site,
   a lost signal or a modified model.
3. Follow-up advice: confirm with a validated cuff device; seek professional help for a clinical
   decision (to be worded in the Traditional Chinese instructions for use).

## 七 Clinical performance

Evidence so far (held-out subjects of the training data set; not a clinical investigation):

| Method | SBP MAE | DBP MAE | Within-subject tracking r (SBP / DBP) |
|---|---|---|---|
| Model, no calibration | 16.8 | 11.2 | -0.11 / +0.30 |
| Predict the training mean | 16.0 | 11.8 | - |
| Model + calibration offset | 12.0 | 8.2 | -0.11 / +0.30 |
| Repeat the calibration value | 11.2 | 8.3 | - |

The model does not beat either baseline, so **no clinical performance claim can be made**. The
compatible equipment for any future claim must equal the equipment of the validation data: the
training data came from a different radar (24 GHz CW) and posture than the product (60 GHz FMCW,
seated), which the guidance requires to be consistent or scientifically justified. The clinical
performance study is specified in document 14 (intended use, objectives, population, operators,
data collection, statistics).
