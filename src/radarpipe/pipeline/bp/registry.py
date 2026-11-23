"""Algorithm registry: every BP algorithm module calls `register(Algorithm(...))` at import.

The CLI, bp-eval / bp-fit and the live view discover algorithms here, so a new algorithm is one
new module plus one line in pipeline/bp/__init__.py. `site` says where the radar must point
(the papers' measurement site); `for_site` picks the algorithms that fit a detected site.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from radarpipe.io.recording import Recording

from radarpipe.bp.site_type import CHEST, UNKNOWN, WRIST, SiteDecision  # noqa: F401  (site names for the algorithms)

BOTH = "both"


@dataclass(frozen=True)
class Algorithm:
    name: str
    title: str
    papers: str
    site: str                                  # chest | wrist | both (two sites, e.g. PTT)
    stages: list
    kind: str                                  # "regression" or "net"
    min_fs_hz: float
    features: tuple[str, ...] = ()             # regression inputs (default model)
    transforms: tuple[str, ...] = ()
    arch: str | None = None
    params: dict = field(default_factory=dict)
    live_window_s: float = 30.0                # live view: data per estimate ...
    live_every_s: float = 5.0                  # ... and how often it is recomputed


ALGORITHMS: dict[str, Algorithm] = {}


def register(algorithm: Algorithm) -> Algorithm:
    if algorithm.name in ALGORITHMS:
        raise ValueError(f"algorithm {algorithm.name!r} registered twice")
    ALGORITHMS[algorithm.name] = algorithm
    return algorithm


def for_site(site_kind: str) -> list[Algorithm]:
    """Algorithms whose papers measured at this site (both-site algorithms fit either)."""
    return [a for a in ALGORITHMS.values() if a.site in (site_kind, BOTH)]


def default_params(algorithm: str) -> dict:
    from radarpipe.pipeline.bp.front import FRONT_PARAMS
    return {**FRONT_PARAMS, **ALGORITHMS[algorithm].params}


def initial_context(recording: Recording, algorithm: str, params: dict | None = None,
                    display_frame: int | None = None) -> dict:
    frames = recording.num_frames
    return {"recording": recording, "config": recording.config, "algorithm": algorithm,
            "params": {**default_params(algorithm), **(params or {})},
            "display_frame": frames // 2 if display_frame is None else min(display_frame, frames - 1)}


def site_mismatch(algorithm: str | None, decision: SiteDecision | None) -> str | None:
    """Why this algorithm must not be trusted on what the radar is looking at (None = fine).
    A chest model on a wrist, or the reverse, returns numbers that mean nothing."""
    alg = ALGORITHMS.get(algorithm)
    if alg is None or alg.site == BOTH or decision is None or decision.kind in (UNKNOWN, alg.site):
        return None
    return (f"radar sees a {decision.kind} ({decision.confidence:.0%}) but {alg.name} is a {alg.site} "
            f"method ({alg.papers})")
