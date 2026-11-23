# 15 Gap analysis: what a TFDA registration still needs

**The software dossier is complete; the product is not registrable.** A Class II registration
(E.1130 noninvasive blood pressure measurement system) needs evidence that code cannot produce.
The blood-pressure function therefore stays `investigational` (`labeling.REGULATORY_STATUS`).

## Done in this project (software scope)

| Requirement | Evidence |
|---|---|
| Software validation documents 1-11 (醫療器材軟體確效指引), Moderate level of concern | documents 01-11; requirements, hazards and traceability generated from the code and checked by tests |
| Risk controls in software | BP withheld on movement, wrong body site, lost signal, modified model; NO DATA watchdog; device check; input validation; cuff-input validation |
| AI/ML items: architecture, locked algorithm, data description, split by subject, output limits | document 12 |
| Cybersecurity premarket items: design, threat model, tests, traceability, SBOM, labelling, maintenance plan | documents 13, 13b |
| Tools for the remaining evidence | `radarpipe bench` (detection bench tests), `radarpipe bp-validate` (ISO 81060-2 data-set check and criteria), `radarpipe bp-eval`, audit log |
| Automated verification | regenerated in document 09b |

## Open: blocks a registration

| # | Gap | Why the software cannot close it | Owner | Hazard |
|---|---|---|---|---|
| G-1 | **Clinical accuracy is not shown.** The model is no better than the baselines on held-out data | Needs a better model first, then a clinical investigation with >= 85 subjects, dual-observer reference and IRB approval (document 14) | sponsor, clinical site | H-01 |
| G-2 | **No quality management system.** Class II needs QSD approval (ISO 13485-based) of the manufacturer | Organisational: procedures for design control, change control, CAPA, complaints, supplier control | manufacturer | H-16 |
| G-3 | **Hardware is two evaluation boards** (IWR6843AOPEVM + DCA1000EVM) and a PC, not a medical electrical device | Needs a product design, then IEC 60601-1 (safety), IEC 60601-1-2 (EMC) and, for a sphygmomanometer claim, the applicable parts of IEC 80601-2-30 test reports from an accredited laboratory | manufacturer, test laboratory | H-15 |
| G-4 | **No radio approval.** A 57-64 GHz transmitter needs NCC type approval under LP0002, tested in Taiwan | Laboratory measurement of the final hardware | manufacturer, NCC laboratory | H-15 |
| G-5 | Bench protocols BT-01 to BT-06 not executed with reference instruments | Needs an operator, a tape measure, a protractor, a pulse oximeter and people | operator | H-13, A-02, A-07 |
| G-6 | Usability engineering (IEC 62366-1) of aiming, calibration and reading | Needs formative and summative evaluation with users Plan and use-related risk analysis written (document 18); evaluations not done. | manufacturer | H-08 |
| G-7 | Labelling and instructions for use in Traditional Chinese; Taiwan license holder / agent | Regulatory documents and a legal entity Machine-written draft exists (document 17); needs professional review and the manufacturer's data. | manufacturer | - |
| G-8 | Source code not under version control; no independent review records | Process, under G-2 | manufacturer | H-16 |
| G-9 | Vulnerability scan and penetration test of the release (static analysis done since 0.3.3, document 13c) | To be run at release with the manufacturer's tools | manufacturer | - |
| G-10 | Training data come from another radar and posture than the product | New data from the product itself with a continuous or cuff reference; the wrist data set of IEEE DataPort for a wrist model. Tool and procedure ready since 0.3.2 (`radarpipe collect`, document 16); no data collected yet | project | H-01 |

## Order of work

1. G-10 and a model that beats the calibration-only baseline on independent subjects.
2. G-5 bench tests, including the calibration of direction signs.
3. G-2 / G-8 quality system and version control (needed before design verification counts).
4. G-3 / G-4 product hardware and its laboratory tests.
5. G-6 usability, G-7 labelling.
6. G-1 clinical investigation, then the submission.

Until step 6 passes, any use is research use; the notice on every screen says so.
