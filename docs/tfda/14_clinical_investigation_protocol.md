# 14 Clinical investigation protocol (臨床性能驗證研究草案) - outline

Required before any accuracy claim. Not started. This outline follows the seven points of TFDA's
AI/ML guidance, section 七, and ISO 81060-2:2018 + Amd 1:2020; it must be completed by the
sponsor and approved by an IRB before enrolment.

## 1. Intended use and claim

Contactless estimation of systolic and diastolic blood pressure of a seated adult at rest, chest
0.3-1.0 m from the radar, after one calibration with a cuff measurement. Spot measurement, not
continuous monitoring. Not for neonates, children, pregnancy, arrhythmia or critical care unless
studied separately (special populations need >= 35 subjects each, pregnancy >= 45).

## 2. Objectives

Primary: ISO 81060-2 criteria 1 and 2 for SBP and DBP. Secondary, because the device is cuffless
and calibrated (ISO 81060-3 / IEEE 1708a / ESH 2023 considerations): accuracy on readings >= 10
mmHg away from the calibration value, direction agreement of changes, accuracy before
re-calibration (stability), skill against "repeat the calibration value".

## 3. Population

| Requirement (ISO 81060-2) | Value | Checked by |
|---|---|---|
| Subjects | >= 85, 3 valid paired determinations each (>= 255 pairs) | `radarpipe bp-validate` |
| Sex | >= 30 % male and >= 30 % female | same |
| Systolic reference | >= 5 % of readings <= 100, >= 5 % >= 160, >= 20 % >= 140 mmHg | same |
| Diastolic reference | >= 5 % of readings <= 60, >= 5 % >= 100, >= 20 % >= 85 mmHg | same |
| Other | age and body size spread; hypertensive and treated subjects included | protocol |

## 4. Operators

Two trained observers for the reference (blinded to each other and to the device); one operator
for the radar, trained in aiming, calibration and the stillness requirement.

## 5. Data collection

1. Seated rest 5 min. Radar aimed at the chest, `radarpipe check`, board calibrated.
2. Reference: dual-observer auscultation with a calibrated sphygmomanometer (observers within 4
   mmHg, else repeat). Because the radar needs no cuff, the simultaneous same-arm scheme is
   possible: reference and radar recording at the same time.
3. Calibration reading R0 with the radar recording C0 (role `cal`).
4. Three or more test pairs (reference Rk with radar recording Tk, 60 s each, role `test`).
5. For the change objective: at least one pair after a BP-raising manoeuvre (isometric handgrip
   or mild exercise) and one after recovery; a repeat visit on another day without
   re-calibration for stability.
6. Each recording: `radarpipe record --cfg configs/base_line.cfg --frames 12000`; subject
   CODE only; the audit log is kept as source data.

Session sheet for the evaluation (`radarpipe bp-eval` / `bp-validate`):
`recording,subject,sbp,dbp,role,condition` and, for the protocol check,
`subject,sex,sbp_ref,dbp_ref,sbp_test,dbp_test`.

## 6. Statistics

Error = device - reference. Criterion 1: abs(mean) <= 5 and SD <= 8 mmHg over all pairs.
Criterion 2: SD of the per-subject mean errors <= the limit for the observed mean (6.95 at 0,
4.81 at 5 mmHg). Reported in addition: MAE with IEEE 1708 grade, BHS percentages, Bland-Altman
limits, error versus reference slope, the change metrics of `bp/evaluate.change_metrics`, and the
skill against the calibration-only baseline on the same readings. Subjects of the investigation
must not have contributed to model training. Coverage (share of attempts with a value) is
reported; a criterion is "not applicable" below 90 %.

## 7. Results

None. The model's present performance on held-out public data (document 12, section 七) makes a
pass unlikely; the investigation should start only after a model beats the calibration-only
baseline on independent data.
