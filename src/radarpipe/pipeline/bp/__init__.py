"""Blood-pressure pipelines: a shared front end, one module per algorithm family, one estimate tail.

    front.py       ADC -> range FFT -> virtual channels -> person -> sites -> chest or wrist?
    estimate.py    model estimator (radarpipe.bp.estimators) + site-suitability warning
    registry.py    Algorithm, ALGORITHMS, register, for_site, default_params, initial_context
    ptt.py         bp-ptt         both sites  PolyPulse / Singh: heart -> wrist transit time
    morphology.py  bp-morphology  wrist       Vysotskaya / Singh / mmBP: radial pulse shape
    timing.py      bp-timing      chest       CardiacDuration: systolic / diastolic timing
    networks.py    bp-trccbp, bp-rfbp, bp-dualstage, bp-wavebp   chest   deep models

Adding an algorithm: a new module that calls `register(Algorithm(...))`, imported below.
"""
from radarpipe.pipeline.bp import morphology, networks, ptt, timing  # noqa: F401  (registration)
from radarpipe.pipeline.bp.estimate import ESTIMATE, site_mismatch
from radarpipe.pipeline.bp.front import FRONT, FRONT_PARAMS
from radarpipe.pipeline.bp.registry import (ALGORITHMS, BOTH, CHEST, WRIST, Algorithm, default_params, for_site,
                                            initial_context, register)

__all__ = ["ALGORITHMS", "Algorithm", "BOTH", "CHEST", "ESTIMATE", "FRONT", "FRONT_PARAMS", "WRIST",
           "default_params", "for_site", "initial_context", "register", "site_mismatch"]
