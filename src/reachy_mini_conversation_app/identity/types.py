"""Typed identity states and evidence models.

Physical tracks (session geometry) are separate from confirmed person profiles
(persistent SQLite ids). Recognition workers emit evidence; only IdentityManager
mutates confirmed assignments.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class IdentityState(str, Enum):
    """Lifecycle of a physical track's identity claim."""

    UNKNOWN = "UNKNOWN"
    CANDIDATE = "CANDIDATE"
    AWAITING_CONFIRMATION = "AWAITING_CONFIRMATION"
    CONFIRMED = "CONFIRMED"
    TEMPORARILY_LOST = "TEMPORARILY_LOST"
    CONFLICTED = "CONFLICTED"


# Allowed transitions (from → frozenset of to). Documented contract for manager.py.
ALLOWED_TRANSITIONS: dict[IdentityState, frozenset[IdentityState]] = {
    IdentityState.UNKNOWN: frozenset(
        {
            IdentityState.CANDIDATE,
            IdentityState.AWAITING_CONFIRMATION,
            IdentityState.CONFIRMED,  # explicit enroll / trusted confirmation only
            IdentityState.TEMPORARILY_LOST,
        }
    ),
    IdentityState.CANDIDATE: frozenset(
        {
            IdentityState.UNKNOWN,
            IdentityState.AWAITING_CONFIRMATION,
            IdentityState.CONFIRMED,  # explicit consent / dashboard enroll only
            IdentityState.CONFLICTED,
            IdentityState.TEMPORARILY_LOST,
        }
    ),
    IdentityState.AWAITING_CONFIRMATION: frozenset(
        {
            IdentityState.CONFIRMED,
            IdentityState.UNKNOWN,
            IdentityState.CANDIDATE,
            IdentityState.CONFLICTED,
            IdentityState.TEMPORARILY_LOST,
        }
    ),
    IdentityState.CONFIRMED: frozenset(
        {
            IdentityState.TEMPORARILY_LOST,
            IdentityState.CONFLICTED,
            IdentityState.UNKNOWN,  # explicit revoke / invalidating track swap
        }
    ),
    IdentityState.TEMPORARILY_LOST: frozenset(
        {
            IdentityState.CONFIRMED,  # reacquired same generation + continuity
            IdentityState.UNKNOWN,
            IdentityState.CONFLICTED,
        }
    ),
    IdentityState.CONFLICTED: frozenset(
        {
            IdentityState.UNKNOWN,
            IdentityState.AWAITING_CONFIRMATION,
            IdentityState.CONFIRMED,  # manual / conversational resolution
            IdentityState.TEMPORARILY_LOST,
        }
    ),
}


@dataclass(frozen=True)
class RecognitionEvidence:
    """Immutable result of one embedding comparison (no assignment side effects)."""

    track_id: int
    appearance_generation: int
    best_profile_id: int | None
    best_name: str | None
    best_similarity: float | None
    second_similarity: float | None
    margin: float | None
    above_candidate: bool
    above_strong: bool
    above_learning: bool
    ambiguous: bool
    frame_id: int | None = None
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TrackIdentitySnapshot:
    """Immutable view for dashboard / overlay consumers."""

    track_id: int
    appearance_generation: int
    state: IdentityState
    candidate_profile_id: int | None
    candidate_name: str | None
    confirmed_profile_id: int | None
    confirmed_name: str | None
    best_similarity: float | None
    second_similarity: float | None
    margin: float | None
    votes: int
    confirmation_source: str | None
    reserved_by_track: int | None
    continuity_ok: bool


@dataclass(frozen=True)
class GalleryTemplateInfo:
    """One stored ArcFace template with audit metrics."""

    vector_id: int
    profile_id: int
    profile_name: str
    model: str
    trusted: bool
    quarantined: bool
    source: str
    mean_similarity_to_siblings: float | None
    min_similarity_to_siblings: float | None
    suspicious: bool
    note: str


@dataclass(frozen=True)
class ConfirmationRequest:
    """Ask one person about a candidate identity (conversational)."""

    track_id: int
    appearance_generation: int
    candidate_name: str
    candidate_profile_id: int
    similarity: float
    prompt: str
