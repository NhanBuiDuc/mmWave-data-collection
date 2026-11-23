# Blueprint 03 - Which model to start from (decision record, 2026-10-05)

Goal: SBP and DBP of a seated adult from the chest radar alone, for people the model has never
seen, with no reference reading at use time. Own data: 60 s radar recordings labelled by an
Omron upper-arm monitor; no ECG, PPG or continuous monitor in the training data.

How this record was made: 15 radar blood-pressure papers were read in full by one reader each,
then each reading was attacked by a second reviewer (is the test split by subject? is anything
about the test person used? does it beat a trivial baseline?). Three judges ranked the papers
from different angles, a synthesis was written, and two critics tried to refute it; one of them
ran the proposed chain on this project's own 60 GHz recordings. Raw material:
`evidence/baseline_review_2026-10-05.json`. Two claims of that material were re-run by hand
and are marked "(re-run)".

## 1. What the 15 papers prove about the goal

Claim strength: 5 = clean evidence of SBP/DBP skill on unseen people without calibration, 0 = none.
Replicability: 5 = every step applies to this radar (60 GHz FMCW, chest, 200 frames/s) with
Omron values as the only label.

| Paper | Radar, site | Label | Why the headline number does not transfer | Claim | Repl. |
|---|---|---|---|---|---|
| airBP 2023 | FMCW 57-63 GHz, wrist at 12 cm | Omron wrist | wrist only (fails from 27 cm); needs age/sex/height/weight; best of 10 variants scored on the test folds | 2 | 3 |
| RF-BP 2024 | IR-UWB 7.3 GHz, chest seated 0.3-0.6 m | Omron upper arm | split stated by subject but not verifiable; not reproduced here (section 2) | 1.5 | 4.5 |
| TRCCBP 2023 | IR-UWB 7.29 GHz, 20 frames/s, chest seated | cuff | headline on seen people; unseen evidence is 3 + 5 people | 1 | 4 |
| WaveBP 2024 | FMCW 77 GHz, chest seated 0.3 m | continuous monitor | needs the test person's BP category, a continuous BP waveform, ECG and PPG | 1 | 1 |
| mmBP 2022 | FMCW 77 GHz, wrist at about 5 cm | Omron upper arm | wrist; split claim contradicted by its own figures | 1 | 2 |
| Radar-iPPG 2026 | 24 GHz, back, seated | continuous monitor | needs a camera and 10 % of the test person's labelled data | 1 | 1.5 |
| DualStageBP 2025 | 24 GHz CW (Erlangen), supine | continuous monitor | windows of the same people in training and test | 0.5 | 3 |
| CardiacDuration 2025 | 24 GHz CW, supine | continuous monitor | split of the BP numbers cannot be determined; needs ECG to train | 0.5 | 2.5 |
| mmRBP 2025 | FMCW 77 GHz, wrist at 15 cm | cuff | 80/20 split of samples; needs a contact pulse sensor to train | 0.5 | 2 |
| Singh 2023 | 2 x FMCW 77/79 GHz, chest + wrist | Omron | 5 people, all seen; needs two radars and arm length | 0.5 | 1.5 |
| Vysotskaya 2023 | FMCW 58-63.5 GHz, wrist at 3 mm | continuous monitor | beats shuffled across people; scaled with the person's own cuff reading | 0 | 2.5 |
| PolyPulse 2026 / Zhu 2025 | FMCW 77-81 GHz cascade, several sites | Omron | a personal line fitted on 3 readings of the test person; contact sensors to train | 0 | 0.5 |
| ArrayPulse 2024 | FMCW 77 GHz cascade | none | no blood pressure in the paper | 0 | 1 |
| Shetty 2025 | 120 GHz, chest | cuff | no split, estimator undefined | 0 | 2.5 |

No paper reports the error of "always predict the mean", and none shows calibration-free skill
on unseen people at the chest. No published accuracy figure is a target for this project.

## 2. Reproductions on public data (Erlangen: 24 GHz CW, 30 people, split by subject, no calibration)

Mean absolute error in mmHg, SBP / DBP; "mean" = always predict the training mean.

| Model | Model | Mean | Note |
|---|---|---|---|
| WaveBP architecture | 19.2 / 13.6 | 17.9 / 13.9 | 10 held-out people |
| mmRBP network | 16.4 / 12.4 | 16.0 / 11.8 | 3 folds |
| RF-BP, gate as in the paper | 18.0 / 14.9 | 16.3 / 12.6 | 5 folds, 3421 training windows |
| RF-BP, stationarity gate off | 20.8 / 16.2 | 17.4 / 13.5 | 5 folds, 12 988 training windows (the paper speaks of about 12 000) |

The RF-BP paper reports 5.5 mmHg SBP on this data set; its label range there is narrower than
the full set, so the comparable figure is the ratio to the constant predictor: paper about
0.65, reproduction 1.1 to 1.2. These tests have about 30 subjects: they exclude a large skill,
not a skill of 5 to 10 %.

## 3. Decision

**Model A is not a network from a paper.** It is:

1. this project's front end (range FFT, 12 virtual channels, tracked chest bin, combining, circle
   fit, displacement in mm);
2. the measurement situation of RF-BP, the only chest paper with Omron labels and radar-only
   training (seated, 0.4-0.6 m, 200 frames/s, 60 s recordings);
3. **one row of a few numbers per recording** (heart rate, its variability, and beat-shape
   numbers, see section 4), never windows or beats as separate samples;
4. **ridge regression** (one setting), one model for SBP and one for DBP;
5. evaluation by leave-one-subject-out, always printed next to trivial baselines computed in the
   same folds: the best constant, demographics only, heart rate only, demographics + heart rate.

Why a small model: the unit of evidence is the person. 30 to 40 people give 30 to 40
independent units however many windows are cut; four published networks trained here showed no
skill; a 4 to 9 number model has coefficients that can be inspected and defended one by one, and
an idea from another paper becomes one more column whose effect can be measured.

"Frankenstein" order (each item is added alone and kept only if it lowers the error on unseen
people against the previous stage and the baselines):

| # | Add | From |
|---|---|---|
| 1 | age, sex, height, weight as a separately reported model | airBP, Vysotskaya, BP3 |
| 2 | signal-quality index and recording-length sweep (diagnostic) | airBP, TRCCBP, mmBP |
| 3 | choose the range bin / beam by heartbeat regularity instead of power | airBP, mmRBP, PolyPulse |
| 4 | wider band (0.5-15 Hz) and 1st / 2nd derivative of the beat | DualStageBP, RF-BP |
| 5 | systolic / diastolic time from the 8-30 Hz vibration envelope | CardiacDuration |
| 6 | RF-BP's network, run once in its frozen configuration | RF-BP |
| 7 | several range bins / beams as network input, beam augmentation | WaveBP, PolyPulse |
| 8 | pre-training (masked reconstruction on own unlabelled data; Erlangen) | airBP, WaveBP |

Items 6 to 8 are run only if a smaller stage has shown skill.

## 4. What the critics broke, and what follows

The evaluation frame (one row per recording, split by subject, baselines, frozen parameters,
labels kept apart until the parameters are signed) survived both critics. The signal part did
not survive as first written:

1. **The averaged beat is not yet a beat shape (re-run).** On the clean 20 s of recording
   `20260928_184032` the template obtained by aligning beats on their own maxima correlates 0.99
   with the autocorrelation function of the signal, and 300 phase-scrambled copies of the same
   signal (same spectrum, no beat shape) give templates and width features that cannot be told
   from the real ones. Width and upstroke features taken this way describe the power spectrum,
   not the heartbeat. One person, one recording: a first reading, not a pilot.
2. **RF-BP's stationarity gate does not transfer (re-run for Erlangen).** It rejects 74 % of the
   Erlangen segments and, according to the critic's run, both halves of this project's best
   recording (0.24 and 0.29 against a threshold of 0.6). It measures how regular breathing is,
   not how still the person is. The existing surface-speed measure is the candidate gate.
3. **Heart rate leaks into "shape".** A fixed 0.8-10 Hz filter makes normalised shape numbers a
   function of heart rate, so a linear heart-rate baseline is too weak a control; after exercise
   the band is also dominated by breathing harmonics.
4. **30 to 40 people can only show a very large effect.** With the planned rule the chance to
   declare skill is below 50 % unless the radar explains about half of the between-person
   variance. The calibration-free question is a between-person question: more people with a
   short rest-only visit help, more recordings per person do not. A permutation test (labels
   shuffled across people, whole pipeline re-run) has two to five times the power of an interval
   on per-subject errors.

Consequences adopted:

* A label-free **measurement-validation stage comes before any feature is frozen** (section 5).
* Shape features enter Model A only if they differ from the phase-scrambled null and repeat
  when the same person is re-seated and re-measured on another day. The candidate that avoids
  peak alignment is a heart-rate-synchronous harmonic fit (amplitudes of the first harmonics of
  the heart rate, fitted together with breathing harmonics); it is this project's construction
  and is tested in the same stage.
* Baselines are strengthened: best constant (mean and median), flexible heart rate, breathing
  rate and depth, state and time since exercise, demographics. "The radar measures blood
  pressure" means radar + demographics + heart rate beats demographics + heart rate, at rest.
* The first campaign is planned as wide and shallow if people can be recruited: many people,
  rest only, two recordings each; recovery after exercise as a smaller, secondary study.

## 5. Checks before the first subject (none needs a blood-pressure label)

| Check | What it decides |
|---|---|
| Phase-scramble null on every pilot recording | which features carry beat shape at all |
| Same person re-seated 5 times, distance 0.4 / 0.5 / 0.6 m, radar height +-5 cm, second day | whether a feature belongs to the person or to the set-up |
| Reflector on an actuator: 0.1-0.3 mm at 1-2 Hz on top of a 4-10 mm "breathing" stroke | sign, linearity, leakage of breathing into the pulse band |
| Per range bin and beam: strength of the heart-rate harmonics above the floor | combiner and aiming procedure |
| Gate comparison: autocorrelation value vs surface speed vs excursion | the gate that is frozen |
| Heart-rate tracker per 20 s against a borrowed pulse or ECG sensor, pilot only | whether beat length can be trusted, also while the rate falls after exercise |
| Omron only: 4-5 readings at rest in 10 people; one reading per 60-90 s for 10 min after the exercise | label noise, how fast BP falls, whether recovery recordings can be labelled |
| Power calculation with the frozen code on the 110-person public set | how many people the campaign needs |
| Contact upper bound on Erlangen: ECG / impedance timing against resting BP, by subject | whether a chest-only signal can carry the information at all |

## 6. Decisions for the team

1. May the user enter age, sex, height and weight? (Recommended: yes; without it the between-person
   level has no known source in a chest signal.)
2. How many people can be recruited for a 10-minute rest-only visit? This number, not the model,
   sets what the first campaign can show.
3. Can a pulse or ECG sensor be borrowed for the pilot only? It is not used in training or in the
   product.
4. Frame rate for the campaign: 200 frames/s, or 500 frames/s stored and reduced for analysis
   (needed only for item 5 of the add-on list). It cannot be changed after the first subject.
5. One primary result, fixed in writing before the labels are joined to the radar data:
   rest-only SBP, error relative to the best constant, permutation test.
