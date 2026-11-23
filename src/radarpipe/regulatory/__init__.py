"""Regulatory engineering for a TFDA (Taiwan) registration of the software.

    requirements  the software requirements (SRS) as data, each tied to its tests
    hazards       the device hazard analysis (ISO 14971) as data, each tied to requirements
    dossier       generates the documents that must follow the code (SRS, hazards, traceability,
                  verification results, SBOM) into docs/tfda/
    bench         scores recordings of the real device against operator-measured truth

What the software cannot provide (clinical investigation, quality system, electrical safety,
radio approval) is listed in docs/tfda/15_gap_analysis.md; no code closes those items.
"""
