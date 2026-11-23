# 16 Measurement setup and paired data collection (operator instructions, draft)

Draft of the operator part of the instructions for use and of the data-collection procedure
referenced by document 14, section 5. English draft; the Traditional Chinese version is open
(gap G-7). The procedure is implemented by `radarpipe collect` (requirement SRS-BP-009).

## 1. Equipment

| Item | Requirement |
|---|---|
| Radar | IWR6843AOPEVM + DCA1000EVM, `radarpipe check` all PASS, board calibrated (`radarpipe calibrate`) with the radar profile in use: `configs/base_line.cfg` (the baseline configuration, the default) or `configs/wave_bp.cfg` (the WaveBP configuration, chirp slope 66.5 instead of 65 MHz/us, chosen with `--cfg configs/wave_bp.cfg`); from 2026-10-07 these are the two cfg files of the project. A calibration made with another profile belongs to that profile and is not reused |
| Mount | Tripod or fixed stand; the radar must not move during a session |
| Distance meter | Laser distance meter for the distance radar to chest (section 2) |
| Reference | Validated automatic upper-arm sphygmomanometer (e.g. Omron), cuff size matched to the arm circumference, within its calibration period. For the clinical investigation of document 14 the reference is dual-observer auscultation instead; an automatic device is acceptable for development data only |
| Chair | Back rest, arm rest or side table at heart height, feet reach the floor |

## 2. Geometry

| Quantity | Chest (product configuration) | Wrist (development only) |
|---|---|---|
| Posture | Seated, back supported, legs uncrossed | same |
| Distance radar to body | 0.40 to 0.50 m, nominal 0.45 m, measured with a laser from the antenna face to the sternum | 0.05 to 0.12 m |
| Radar height | At sternum level | Above the radial artery, antenna facing down |
| Direction | Antenna face perpendicular to the sternum (0 degrees), person on boresight (within 10 degrees) | Forearm on a table, palm up |
| Line of sight | Nothing between radar and chest: no table edge, arm, phone or thick jacket | Cuff on the other arm |
| Clothing | Everyday light clothing, no metal zip over the chest | - |
| Cuff arm | Away from the radar beam | the other arm (see Line of sight) |
| Surroundings | No moving object (fan, curtain) and no other person within 2 m of the beam | same |
| Radar segment length | 60 s | same |

`radarpipe collect` records with `configs/base_line.cfg` (the baseline configuration), the default
of `--cfg`; with `--cfg configs/wave_bp.cfg` it records with the WaveBP configuration. With the
4.50 cm per range bin of `base_line.cfg` and with the 4.40 cm of `wave_bp.cfg` a chest at
0.40 / 0.45 / 0.50 m lies in range bin 9 / 10 / 11. The Radar BP Recorder (`radarpipe recorder`)
looks for the chest between 0.30 and 0.70 m only and its position check accepts 40 to 50 cm
(`--distance-cm`).

Published set-ups this follows: RF-BP (seated at a desk, 0.3 to 0.6 m), Erlangen (about 0.4 m),
hBP-Fi (seated, AAMI / ESH / ISO posture, 0.5 m), mmBP (wrist 5 cm), airBP (wrist 12 cm).
Chest values of the papers behind the table above (`docs/SPEC_bp_3tx_200fps_lit.md`, appendix
table 3.7): 50 cm is the distance most often repeated (4 papers), 30 to 55 cm the shared range;
seated in WaveBP, PolyPulse, RF-BP and Kumar; radar at chest level in WaveBP and Lu; 0 degrees in
WaveBP (tested to +-45 degrees); daily attire in WaveBP; recordings of 40 s (RF-BP) to 3-5 min
(WaveBP).

## 3. Subject preparation

No caffeine, smoking or exercise in the 30 minutes before; empty bladder; seated rest of 5
minutes; back supported, feet flat, legs uncrossed; cuff on the bare upper arm with its middle at
heart level; arm supported; no talking and no movement during a reading or a recording.

## 4. One paired measurement

```
radarpipe collect --subject S012 --role test --condition rest --device "Omron HEM-7156"
```

1. Reference reading R1 (typed in as SBP/DBP).
2. Radar recording, 60 s, cuff NOT inflating (inflation moves the arm and the trunk).
3. Reference reading R2 immediately after the recording.
4. The software stores the time of each reading and of the middle of the recording.
   * `--condition rest`: the reference is the mean of R1 and R2.
   * `--condition recovery`: blood pressure is falling, so the reference is the value interpolated
     in time at the middle of the recording; the difference R1 - R2 is stored as the uncertainty
     of the label (`sbp_spread`, `dbp_spread`) and `--exercise-stop HH:MM:SS` adds the minutes
     after the end of the exercise.

   The pair is rejected when
   * at rest only: R1 and R2 differ by more than 12 mmHg systolic or 8 mmHg diastolic,
   * the person moved more than slightly, was detected in less than 90 % of the recording, or a
     second person was in the beam,
   * frames or bytes of the recording are missing.
5. A rejected pair stays in the session sheet with its reason and is repeated after 1 minute.

Exit code 0 = accepted, 3 = rejected, 1 = device check failed.

## 5. A session per subject

The session is built from physiological states, not from durations: every recording answers
"which haemodynamic state is captured". The radar never records during the exercise (trunk
movement hides the pulse) and never while the cuff inflates. The cuff stays on the left arm for
the whole session; the chair position is marked on the floor.

| State | What it captures | Definition that can be checked |
|---|---|---|
| S0 baseline | stable resting BP, the person's own level | 5 min seated; two consecutive readings within 10 mmHg systolic, otherwise 2 more minutes of rest |
| S1 exercise | no data; raises heart rate and BP | step test 3 min at 24 steps/min; heart rate at the end at least 30 /min above baseline |
| S2 early recovery | raised systolic BP, falling fast | recording centred about 1.7 min after the stop |
| S3 late recovery | BP back near or below baseline | recordings centred about 3.7, 5.7 and 7.7 min after the stop |

Clock of one session (negative times count down to the start of the exercise, positive times
count from its end; a reading takes about 45 s):

| Time | Action | `collect` call | Reference |
|---|---|---|---|
| -12:00 to -7:00 | seated rest, no talking | | |
| -7:00 | reading B0 | | discarded (the first reading is usually higher) |
| -5:30 | reading B1 | `--role cal --condition rest` | |
| -4:30 to -3:30 | radar 60 s | | mean of B1, B2 |
| -3:20 | reading B2 | `--role test --condition rest --before B2` | |
| -2:20 to -1:20 | radar 60 s | | mean of B2, B3 |
| -1:10 | reading B3 | | |
| exercise | step test 3 min, heart rate noted at the end | | |
| 0:00 | stop: the clock restarts here; seated within 15 s | | |
| 0:20 | reading R1 | `--condition recovery --exercise-stop ...` | |
| 1:10 to 2:10 | radar 60 s (S2) | | interpolated R1-R2 |
| 2:20 | reading R2 | next call with `--before R2` | |
| 3:10 to 4:10 | radar 60 s (S3) | | interpolated R2-R3 |
| 4:20 | reading R3 | | |
| 5:10 to 6:10 | radar 60 s (S3) | | interpolated R3-R4 |
| 6:20 | reading R4 | | |
| 7:10 to 8:10 | radar 60 s (S3) | | interpolated R4-R5 |
| 8:20 | reading R5 | | |

A reading given with `--before` on the command line is timed at the moment the command starts:
start the command right after the reading, or type the reading at the prompt.

Six recordings per session. A second session on another day, without a new calibration,
measures how long a calibration stays valid. The recovery recordings give references away from
the calibration value; without them a method that only repeats the calibration value looks
accurate (documents 12 and 14).

Limits of this plan: the times follow general BP-measurement guidance (5 min rest, 1 to 2 min
between readings) and published exercise-recovery practice, and are **not taken from a
standard**; an oscillometric cuff is less accurate after exercise, so S2 labels are noisier
than S0 labels; heavy breathing lowers the radar pulse quality in S2 (the recording is kept
and marked, not dropped in advance). Persons with cardiovascular disease or uncontrolled
hypertension are not enrolled; the exercise stops on dizziness or chest pain. Ethics approval
and informed consent are the investigator's responsibility (document 14).

## 6. Records

| Record | Content | Location |
|---|---|---|
| Session sheet | one row per attempt: recording, subject code, reference, both readings with their times and difference, kind of label, minutes after the exercise, role, condition, accepted, reason, distance, movement, presence, heart rate | `recordings/session.csv` |
| Raw data | ADC file + metadata of every recording | `recordings/<name>/` |
| Audit log | event `paired_measurement` per attempt, hash chained | `logs/audit-YYYYMMDD.jsonl` |

Subjects are identified by a code only; the key linking codes to persons is kept by the
investigator outside this system.

## 7. Open points

* Chinese instructions for use and the final label (G-7).
* Usability evaluation of aiming and of this procedure with intended users (G-6).
* An automatic cuff is not the ISO 81060-2 reference; accuracy claims need document 14.
