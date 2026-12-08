"""Configurable recognition thresholds with validation.

Cosine similarity convention: FaceEncoder L2-normalizes embeddings, so
dot(a, b) == cosine similarity in [-1, 1], typically [0, 1] for ArcFace faces.

These defaults are experimental. Calibrate with genuine/impostor pairs before
claiming accuracy improvements. Candidate threshold never auto-confirms.
"""

from __future__ import annotations
from dataclasses import dataclass


@dataclass(frozen=True)
class RecognitionThresholds:
    """Similarity and vote gates for identity evidence ranking."""

    candidate: float = 0.55
    strong: float = 0.70
    learning: float = 0.80
    margin: float = 0.08
    required_votes: int = 3
    keep_alive: float = 0.40

    def __post_init__(self) -> None:
        """Reject threshold combinations that are out of range or out of order."""
        if not (0.0 < self.candidate < self.strong <= self.learning <= 1.0):
            raise ValueError(
                "Require 0 < candidate < strong <= learning <= 1 "
                f"(got candidate={self.candidate}, strong={self.strong}, learning={self.learning})"
            )
        if not (0.0 < self.margin < 0.5):
            raise ValueError(f"margin must be in (0, 0.5], got {self.margin}")
        if not (1 <= self.required_votes <= 20):
            raise ValueError(f"required_votes must be 1..20, got {self.required_votes}")
        if not (0.0 <= self.keep_alive < self.candidate):
            raise ValueError(f"keep_alive must be in [0, candidate), got {self.keep_alive}")


# Module-level defaults (mutable via IdentityManager.set_thresholds).
DEFAULT_THRESHOLDS = RecognitionThresholds(
    candidate=0.55,
    strong=0.70,
    learning=0.80,
    margin=0.08,
    required_votes=3,
    keep_alive=0.40,
)
