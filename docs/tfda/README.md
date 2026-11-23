# TFDA software dossier for radarpipe

Status: **not registrable yet.** The software part of the dossier is complete and verified; four
hazards are open because their evidence can only come from outside the software (clinical
investigation, quality system, electrical safety and EMC tests, radio approval). See
[15_gap_analysis.md](15_gap_analysis.md).

Basis: TFDA 醫療器材軟體確效指引 (106.12.15, FDA器字第1061607211號), 人工智慧/機器學習技術之醫療器材軟體查驗登記技術指引
(109.9), 適用於製造廠之醫療器材網路安全指引 / Guidance for Industry on Management of Cybersecurity in Medical
Devices (April 2021), IEC 62304:2006/Amd 1:2015, ISO 14971, ISO 81060-2:2018 + Amd 1:2020.

| # | TFDA document | File | How it is kept current |
|---|---|---|---|
| 1 | 風險等級 Level of Concern | [01_level_of_concern.md](01_level_of_concern.md) | written |
| 2 | 軟體描述 Software Description | [02_software_description.md](02_software_description.md) | written |
| 3 | 危害分析 Device Hazard Analysis | [03_hazard_analysis.md](03_hazard_analysis.md) | generated from `regulatory/hazards.py` |
| 4 | 要求規格 SRS | [04_software_requirements.md](04_software_requirements.md) | generated from `regulatory/requirements.py` |
| 5 | 設計架構圖 Architecture Design Chart | [05_architecture.md](05_architecture.md) | written |
| 6 | 設計規格 SDS | [06_software_design.md](06_software_design.md) | written |
| 7 | 追溯性分析 Traceability Analysis | [07_traceability.md](07_traceability.md) | generated, checked by `tests/test_regulatory.py` |
| 8 | 開發環境 Development Environment | [08_development_environment.md](08_development_environment.md) | written |
| 9 | 查證與確認 V&V | [09_verification_validation.md](09_verification_validation.md), [09b_verification_results.md](09b_verification_results.md) | plan written, results generated from a test run |
| 10 | 修訂歷史 Revision Level History | [10_revision_history.md](10_revision_history.md) | written per release |
| 11 | 未解決的異常 Unresolved Anomalies | [11_unresolved_anomalies.md](11_unresolved_anomalies.md) | written per release |
| + | AI/ML technical guidance items | [12_ai_ml.md](12_ai_ml.md) | written |
| + | Cybersecurity premarket items | [13_cybersecurity.md](13_cybersecurity.md), [13b_sbom.md](13b_sbom.md), `sbom.json` | written; SBOM generated |
| + | Clinical investigation protocol | [14_clinical_investigation_protocol.md](14_clinical_investigation_protocol.md) | written |
| + | Measurement setup and paired data collection (operator instructions, draft) | [16_measurement_setup.md](16_measurement_setup.md) | written; Chinese version open |
| + | Chinese label and instructions for use | [17_ifu_label_zh_draft.md](17_ifu_label_zh_draft.md) | draft, not reviewed; manufacturer fields empty |
| + | Usability engineering plan (IEC 62366-1) | [18_usability_engineering_plan.md](18_usability_engineering_plan.md) | plan and use-related risk analysis written; no evaluation done |
| + | Chinese label and instructions for use | [17_ifu_label_zh_draft.md](17_ifu_label_zh_draft.md) | draft, not reviewed; manufacturer fields empty |
| + | Usability engineering plan (IEC 62366-1) | [18_usability_engineering_plan.md](18_usability_engineering_plan.md) | plan and use-related risk analysis written; no evaluation done |
| + | Gap analysis to a registration | [15_gap_analysis.md](15_gap_analysis.md) | written |

Regenerate the generated documents (runs the whole test suite):

```
python -m radarpipe dossier --out docs/tfda
```
