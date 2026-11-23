"""What the software says about itself on every screen, report and record.

The regulatory status is part of the output: until a clinical investigation (ISO 81060-2) and a
registration have been completed, the blood-pressure function is investigational, and TFDA's
AI/ML guidance requires the limits of the output to be shown with it ("the output must not be
used alone for a clinical diagnosis"). Changing the status here is a controlled change: it must
only follow an approved registration (docs/tfda/15_gap_analysis.md).
"""
from __future__ import annotations

from radarpipe import __version__

PRODUCT = "radarpipe contactless vital-sign and blood-pressure estimation software"
REGULATORY_STATUS = "investigational"          # investigational | registered
INTENDED_USE = ("Contactless measurement of presence, distance, movement, breathing rate and heart rate of "
                "one adult with a 60 GHz radar, and estimation of blood pressure for research.")
LIMITATIONS = (
    "Investigational software: not a registered medical device, not for diagnosis or treatment decisions.",
    "Blood-pressure values are estimates of a model that has not passed a clinical validation "
    "(ISO 81060-2); confirm with a validated cuff device.",
    "Values are shown only for a person sitting or lying still; movement, a wrong body site or a lost "
    "radar signal suppress the output.",
)
SHORT_NOTICE = "INVESTIGATIONAL - not for diagnosis. Confirm blood pressure with a validated cuff device."


def identification(model_note: str = "") -> str:
    """Software and model identification shown with every result (IEC 62304 configuration item)."""
    return f"radarpipe {__version__}" + (f", {model_note}" if model_note else "")
