# 18 Usability engineering plan (IEC 62366-1) - plan and use-related risk analysis

Status: plan written; **no evaluation with users has been carried out** (gap G-6). The
evaluations need intended users and the manufacturer's quality system.

## 1. Use specification

| Item | Content |
|---|---|
| Intended medical indication | Spot estimation of blood pressure and vital signs of a seated adult at rest (investigational) |
| Intended users | Trained operator (nurse, technician, researcher); the measured person only sits still |
| Use environment | Indoor room, table or tripod, PC next to the radar; no second person in the beam |
| Operating principle | 60 GHz radar measures chest movement; software shows presence, distance, movement, rates, BP estimate |
| User interface | Live window (3-D view, value panel, movement and range plots, status line), command line, session sheet |

## 2. User interface characteristics related to safety and use-related hazards

| ID | Use scenario | Possible use error | Hazard (document 03) | Control in the user interface | Verified by |
|---|---|---|---|---|---|
| U-01 | Aiming the radar | Radar points beside the chest or at another person | H-04, H-13 | Person box, distance and direction shown; BP paused on a body-site mismatch | SRS-BP-003 tests; summative S-1 |
| U-02 | Starting a session | Starting with a disconnected or half-connected device | H-05 | Device check blocks the start; NO DATA after 2 s | SRS-DAT-004, SRS-DAT-005 tests |
| U-03 | Reading the BP value | Reading a population estimate as the person's own BP | H-01, H-14 | Label of the level source beside the value; investigational notice on every screen | SRS-BP-005, SRS-LBL-001 tests; summative S-2 |
| U-04 | Entering the cuff value | Typing SBP and DBP swapped or of another person | H-08 | Format and range check (SBP > DBP); value echoed; audit record | `_parse_cuff`, `session.parse_reading` tests; summative S-3 |
| U-05 | Subject moves or talks | Operator records a value during movement | H-02 | Movement level and plot; value withheld from "moderate" upward | SRS-BP-004 tests; summative S-4 |
| U-06 | Degraded data link | Operator does not notice lost radar data | H-06 | DATA LOSS message; rates and BP withheld above 2 % | SRS-DAT-006 test; summative S-5 |
| U-07 | Identifying the subject | Typing a name instead of a code | H-11 | Names refused by `collect`; code only | SRS-BP-009 test |
| U-08 | Showing a recording | Replay mistaken for a live measurement | H-05 | Source line shows REPLAY and the file name | summative S-6 |
| U-09 | Paired data collection | Inflating the cuff during the radar recording; skipping the second reading | H-01 | Step-by-step prompts; pair rejected when readings disagree or the subject moved | SRS-BP-009 tests; summative S-7 |

## 3. Hazard-related use scenarios selected for summative evaluation

S-1 aim at a seated person at 0.5 m and obtain a value; S-2 state whose blood pressure the
displayed number describes and whether it may be used for diagnosis; S-3 enter a cuff reading;
S-4 react to "the body is moving"; S-5 react to DATA LOSS; S-6 tell a replay from a live
session; S-7 complete one paired measurement with `radarpipe collect`.

## 4. Formative evaluation (to do)

| Round | Method | Participants | Output |
|---|---|---|---|
| F-1 | Cognitive walkthrough of the live window and of document 17 | 3 intended users | List of misunderstandings; changes to wording and layout |
| F-2 | Simulated use with a volunteer subject, think-aloud | 5 intended users | Use errors and close calls per scenario; design changes |

## 5. Summative evaluation (to do)

At least 15 intended users per user group, each performing S-1 to S-7 without help after the
training described in the instructions for use. Acceptance: no use error in S-2, S-5 and S-6
that could lead to harm without being noticed; every other use error analysed for root cause
and residual risk. Records: protocol, raw observations, analysis, residual-risk statement in
the risk management file.

## 6. Known usability weaknesses today (inputs to F-1)

* All messages are in English; the intended market reads Traditional Chinese (document 17 is a
  draft translation, the interface is not translated).
* The command line is the only way to enter a cuff reading or start a paired measurement.
* The direction readout has an uncorrected offset until the board is calibrated (H-13).
* Heart rate can jump by 20 to 30 /min during slight movement (anomaly A-09).
