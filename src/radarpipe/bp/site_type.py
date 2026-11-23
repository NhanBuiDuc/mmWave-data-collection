"""Is the radar looking at a wrist or at a chest? Rule-based, explainable site classification.

The BP papers split by measurement site, and each site needs its own algorithms:
    wrist  (mmBP, airBP, Vysotskaya, Bahmani; PolyPulse distal): radial pulse at 3 mm - 26 cm,
           ~30 um arterial pulse, almost no breathing, sharp upstroke (arterial pressure wave)
    chest  (WaveBP, RF-BP, TRCCBP, DualStageBP, CardiacDuration): 30 - 70 cm, 1 - 4 mm breathing,
           0.1 - 0.5 mm cardiac wall motion, smoother, more symmetric cardiac waveform
Every rule turns one measured feature into a signed score in [-w, +w] (positive = chest), with
w its weight: score = w * tanh((value - centre) / scale). The decision is the sum; each rule's
contribution is kept as evidence so the live view can show *why*. Centres and scales are ours,
read off the ranges the papers report (see the rule notes).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from radarpipe.bp import beats as bt
from radarpipe.dsp.filters import bandpass

CHEST, WRIST, UNKNOWN = "chest", "wrist", "unknown"


@dataclass(frozen=True)
class Rule:
    feature: str
    centre: float
    scale: float
    weight: float
    note: str


# positive side of every rule = chest
RULES: tuple[Rule, ...] = (
    Rule("range_m", 0.28, 0.07, 1.5,
         "wrist setups 3 mm - 26 cm (airBP fails >= 27 cm), chest setups 30 - 70 cm"),
    Rule("breath_log_mm", np.log10(0.3), 0.35, 1.3,
         "breathing moves the chest 1 - 4 mm; a resting wrist moves far less"),
    Rule("cardiac_log_mm", np.log10(0.03), 0.4, 0.8,
         "cardiac wall motion 0.1 - 0.5 mm at the chest vs ~0.03 mm radial pulse (peak values; the"
         " feature is a band RMS, 2-3x smaller, hence the centre at 0.03 mm)"),
    Rule("breath_to_cardiac_db", 10.0, 6.0, 1.0,
         "chest: breathing dominates the heart band by > 10 dB; wrist: comparable or below"),
    Rule("rise_fraction", 0.28, 0.08, 0.6,
         "arterial pulse rises in ~15 % of the beat (steep upstroke); chest motion is more symmetric"),
)


@dataclass(frozen=True)
class Evidence:
    feature: str
    value: float
    score: float                 # signed contribution, > 0 = chest
    note: str


@dataclass
class SiteDecision:
    kind: str                    # chest | wrist | unknown
    confidence: float            # P(decided kind) from the logistic of the total score
    score: float                 # sum of evidence scores (> 0 chest)
    evidence: list[Evidence] = field(default_factory=list)

    def explain(self) -> str:
        parts = [f"{e.feature}={e.value:.3g} ({'chest' if e.score > 0 else 'wrist'} {abs(e.score):.2f})"
                 for e in sorted(self.evidence, key=lambda e: -abs(e.score))]
        return f"{self.kind} ({self.confidence:.0%}): " + ", ".join(parts)


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x - np.mean(x)))))


def features(displacement_mm: np.ndarray, fs: float, range_m: float) -> dict[str, float]:
    """The measurements the rules look at (NaN when a feature cannot be measured)."""
    breath = _rms(bandpass(displacement_mm, fs, (0.1, 0.5)))
    cardiac = _rms(bandpass(displacement_mm, fs, (0.8, 3.0)))
    rise = float("nan")
    if fs >= 40:                                              # upstroke timing needs a few samples per beat
        pulse, _ = bt.fix_polarity(bandpass(displacement_mm, fs, (0.8, min(8.0, 0.4 * fs))), fs)
        peaks = bt.detect_peaks(pulse, fs)
        if len(peaks) >= 4:
            feet = bt.feet_before(pulse, peaks, fs)
            rise = float(np.median((peaks - feet)[1:] / np.diff(peaks)))
    return {"range_m": float(range_m), "breath_log_mm": float(np.log10(breath + 1e-9)),
            "cardiac_log_mm": float(np.log10(cardiac + 1e-9)),
            "breath_to_cardiac_db": float(20 * np.log10((breath + 1e-12) / (cardiac + 1e-12))),
            "rise_fraction": rise}


def classify(feats: dict[str, float], rules: tuple[Rule, ...] = RULES, margin: float = 0.8) -> SiteDecision:
    """Sum of rule scores; |score| < margin -> unknown (evidence too weak or conflicting)."""
    evidence = []
    for r in rules:
        v = feats.get(r.feature, float("nan"))
        if np.isfinite(v):
            evidence.append(Evidence(r.feature, v, float(r.weight * np.tanh((v - r.centre) / r.scale)), r.note))
    score = float(sum(e.score for e in evidence))
    p_chest = 1 / (1 + np.exp(-score))
    kind = CHEST if score >= margin else WRIST if score <= -margin else UNKNOWN
    confidence = p_chest if kind == CHEST else 1 - p_chest if kind == WRIST else 1 - abs(p_chest - 0.5) * 2
    return SiteDecision(kind, float(confidence), score, evidence)


def detect(displacement_mm: np.ndarray, fs: float, range_m: float) -> SiteDecision:
    return classify(features(displacement_mm, fs, range_m))
