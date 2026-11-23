"""Device hazard analysis as data (ISO 14971; TFDA software validation guidance, item 3).

Each hazard: the hazardous situation, its cause, the harm, severity and probability before
control, the risk controls (requirement ids implemented in the software, or measures outside
it), and the residual risk. Severity uses the scale of TFDA's cybersecurity guidance
(negligible / minor / serious / critical / catastrophic); probability is qualitative.

A hazard whose controls lie outside the software (clinical validation, electrical safety, radio
approval) is listed with `external` and stays OPEN until that evidence exists: the software
cannot close it.
"""
from __future__ import annotations

from dataclasses import dataclass

NEGLIGIBLE, MINOR, SERIOUS, CRITICAL, CATASTROPHIC = "negligible", "minor", "serious", "critical", "catastrophic"
LOW, MEDIUM, HIGH = "low", "medium", "high"
ACCEPTABLE, OPEN = "acceptable", "OPEN"


@dataclass(frozen=True)
class Hazard:
    id: str
    situation: str
    cause: str
    harm: str
    severity: str
    probability: str                 # before risk control
    controls: tuple[str, ...]        # requirement ids
    residual_probability: str
    residual: str                    # acceptable | OPEN
    external: str = ""               # evidence needed outside the software


HAZARDS: tuple[Hazard, ...] = (
    Hazard("H-01", "A blood-pressure value that is wrong for the person is taken as a measurement",
           "The model was trained on a population and has no information about an unseen person's level; "
           "accuracy is not clinically validated",
           "Hypertension or hypotension is missed or wrongly assumed; treatment delayed or unnecessary",
           SERIOUS, HIGH, ("SRS-BP-005", "SRS-LBL-001", "SRS-BP-006", "SRS-BP-007", "SRS-BP-009"), HIGH, OPEN,
           "Clinical investigation per ISO 81060-2 (>= 85 subjects) passing criteria 1 and 2; until then the "
           "software stays 'investigational' and must not be used for decisions"),
    Hazard("H-02", "A value is computed while the body is moving",
           "Motion artefacts dominate the chest or pulse signal", "As H-01", SERIOUS, HIGH,
           ("SRS-BP-004", "SRS-DET-007"), LOW, ACCEPTABLE),
    Hazard("H-03", "A chest model runs on a wrist signal, or the reverse",
           "The radar is aimed at another body site than the algorithm was made for", "As H-01", SERIOUS, MEDIUM,
           ("SRS-BP-003", "SRS-VIT-002"), LOW, ACCEPTABLE),
    Hazard("H-04", "Values of another person or of a reflection are attributed to the subject",
           "Several people or multipath in the field of view", "As H-01", SERIOUS, MEDIUM,
           ("SRS-DET-001", "SRS-DET-002", "SRS-DET-005"), LOW, ACCEPTABLE,
           "Instructions for use: one person in the field of view"),
    Hazard("H-05", "Old values stay on screen after the signal is lost",
           "Cable pulled, radar or DCA1000 without power, stream stopped", "Decision on outdated values", MINOR, MEDIUM,
           ("SRS-DAT-004", "SRS-DAT-005"), LOW, ACCEPTABLE),
    Hazard("H-06", "Corrupted radar data are processed as valid",
           "Lost, duplicated or reordered UDP packets", "Wrong vital signs or blood pressure", MINOR, MEDIUM,
           ("SRS-DAT-003", "SRS-DAT-002", "SRS-DAT-006"), LOW, ACCEPTABLE),
    Hazard("H-07", "A wrong, corrupted or replaced model produces the values",
           "File damaged, overwritten by a training run, or exchanged", "As H-01", SERIOUS, LOW,
           ("SRS-SEC-002", "SRS-BP-008"), LOW, ACCEPTABLE),
    Hazard("H-08", "Calibration to a wrong cuff value shifts every estimate",
           "Typing error or a cuff reading taken under other conditions", "As H-01", SERIOUS, MEDIUM,
           ("SRS-BP-002", "SRS-SEC-003"), MEDIUM, OPEN,
           "Usability evaluation (IEC 62366-1) of the calibration step; instructions for use"),
    Hazard("H-09", "Forged or malformed network data reach the signal chain",
           "Another host on the Ethernet segment sends to the open data port", "Wrong output or loss of function",
           MINOR, LOW, ("SRS-SEC-001", "SRS-SEC-006"), LOW, ACCEPTABLE,
           "Point-to-point Ethernet link between DCA1000 and PC (instructions for use)"),
    Hazard("H-10", "Measurement records are altered afterwards", "Manual edit of result files",
           "Loss of evidence; wrong data in a clinical investigation", MINOR, LOW, ("SRS-SEC-003",), LOW, ACCEPTABLE),
    Hazard("H-11", "A person can be identified from stored data", "Names stored with recordings", "Privacy harm",
           MINOR, LOW, ("SRS-SEC-004",), LOW, ACCEPTABLE, "Personal Data Protection Act procedures of the operator"),
    Hazard("H-12", "People reported where there are none, or the scene looks empty with a person present",
           "The radar was moved or covered; a person sits completely still",
           "Wrong presence information; missed measurement", NEGLIGIBLE, MEDIUM,
           ("SRS-DET-008", "SRS-DET-003", "SRS-DET-001"), LOW, ACCEPTABLE),
    Hazard("H-13", "Distance or direction is wrong", "Board-specific antenna phase and range offsets",
           "Person placed wrongly; wrong range bin used for vital signs", NEGLIGIBLE, HIGH,
           ("SRS-DET-009", "SRS-DET-004", "SRS-DET-006"), LOW, ACCEPTABLE,
           "Calibration performed and recorded at installation (bench protocol BT-03 / BT-04)"),
    Hazard("H-14", "The user reads a population average as their own blood pressure",
           "Level taken from a population prior", "As H-01", SERIOUS, MEDIUM, ("SRS-BP-005",), LOW, ACCEPTABLE),
    Hazard("H-15", "Electrical, thermal or radio-frequency hazard of the hardware",
           "Evaluation boards without medical electrical safety design", "Electric shock; interference with other devices",
           SERIOUS, LOW, (), LOW, OPEN,
           "IEC 60601-1 and IEC 60601-1-2 test reports of the final hardware; NCC approval (LP0002, 57-64 GHz)"),
    Hazard("H-16", "A software defect changes the output after an update",
           "Unverified change", "As H-01", SERIOUS, MEDIUM, ("SRS-SEC-005", "SRS-BP-008"), LOW, OPEN,
           "Change control under the manufacturer's quality system (ISO 13485 / QSD); regression suite before release"),
)

BY_ID = {h.id: h for h in HAZARDS}
