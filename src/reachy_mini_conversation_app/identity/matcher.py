"""Embedding comparison and candidate ranking (pure functions, no assignment)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from reachy_mini_conversation_app.identity.config import RecognitionThresholds


@dataclass(frozen=True)
class RankedCandidate:
    """Best / second-best profile scores for one probe embedding."""

    best_profile_id: int | None
    best_name: str | None
    best_similarity: float | None
    second_similarity: float | None
    margin: float | None
    above_candidate: bool
    above_strong: bool
    above_learning: bool
    ambiguous: bool


def cosine_similarity(a: NDArray[np.floating], b: NDArray[np.floating]) -> float:
    """Cosine similarity for L2-normalized (or raw) vectors."""
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def pairwise_cosine_matrix(vectors: list[NDArray[np.floating]]) -> NDArray[np.float64]:
    """Return NxN cosine similarity matrix for a list of embeddings."""
    n = len(vectors)
    out = np.eye(n, dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            s = cosine_similarity(vectors[i], vectors[j])
            out[i, j] = s
            out[j, i] = s
    return out


def rank_profiles(
    scores: list[tuple[int, str, float]],
    thresholds: RecognitionThresholds,
) -> RankedCandidate:
    """Rank (profile_id, name, similarity) triples against recognition thresholds.

    Ambiguous if best is above candidate but margin to second is too small.
    Does not confirm identity — callers only receive evidence flags.
    """
    if not scores:
        return RankedCandidate(
            best_profile_id=None,
            best_name=None,
            best_similarity=None,
            second_similarity=None,
            margin=None,
            above_candidate=False,
            above_strong=False,
            above_learning=False,
            ambiguous=False,
        )
    ordered = sorted(scores, key=lambda t: t[2], reverse=True)
    best_id, best_name, best_sim = ordered[0]
    second_sim = ordered[1][2] if len(ordered) > 1 else None
    margin = (best_sim - second_sim) if second_sim is not None else None
    above_candidate = best_sim >= thresholds.candidate
    above_strong = best_sim >= thresholds.strong
    above_learning = best_sim >= thresholds.learning
    ambiguous = bool(
        above_candidate
        and margin is not None
        and margin < thresholds.margin
    )
    return RankedCandidate(
        best_profile_id=best_id if above_candidate else None,
        best_name=best_name if above_candidate else None,
        best_similarity=best_sim,
        second_similarity=second_sim,
        margin=margin,
        above_candidate=above_candidate,
        above_strong=above_strong,
        above_learning=above_learning,
        ambiguous=ambiguous,
    )
