# 01 Level of Concern (醫療器材軟體之風險等級)

**Result: Moderate (中等風險等級).** To be confirmed by the manufacturer's regulatory affairs before
submission; the dossier is prepared to the Moderate document set.

## Device and classification

Radar-based contactless estimation of blood pressure with heart rate and breathing rate. Product
code in the Regulations Governing the Classification of Medical Devices (醫療器材分類分級管理辦法,
Annex to Article 4): **E.1130 Noninvasive blood pressure measurement system (非侵入式血壓測量系統), Class
II**. The presence, distance and movement functions support the measurement and carry no medical
claim of their own.

## Determination (questions of the guidance, section 1)

Major level of concern: any "yes" makes the software Major.

| Question | Answer | Reason |
|---|---|---|
| a. Blood establishment computer software? | No | |
| b. Used with a drug or biologic? | No | |
| c. Accessory to a Major level device? | No | |
| d(a). Controls a life-supporting or life-sustaining function? | No | Measurement only |
| d(b). Controls delivery of hazardous energy? | No | The radar is a low-power 60 GHz sensor (about 12 dBm per transmitter); the software does not control a therapy |
| d(c). Controls a treatment that could cause serious injury? | No | |
| d(d). Provides information that directly drives a treatment decision that could cause serious injury? | No | Intended for spot checks and trend observation, confirmed by a cuff device before any decision (labelling, SRS-LBL-001). It would become Yes for a claim of stand-alone diagnosis or of titrating medication. |
| d(e). Vital-sign monitoring and alarms where life may be at risk and intervention is needed? | No | No alarm function, not for critical care |

Moderate level of concern: any "yes" makes the software Moderate.

| Question | Answer | Reason |
|---|---|---|
| a. Accessory to a Moderate level device? | No | |
| b. Could a failure cause minor injury before mitigation? | **Yes** | A wrong blood-pressure value can delay or mislead care (hazards H-01 to H-03) |
| c. Could a failure lead to a wrong diagnosis or delayed care resulting in minor injury? | **Yes** | Same |

## Consequence

Moderate requires all eleven documents in complete form: complete SRS, architecture chart with
functional units, SDS, traceability analysis, development-environment summary with configuration
management and maintenance, V&V at unit, integration and system level with protocols, criteria
and results, revision history and the list of unresolved anomalies.

IEC 62304 software safety class under the same reasoning: **Class B**.
