"""Translate social attention into a single face-selection proposal."""

from __future__ import annotations
import os
from dataclasses import dataclass

from reachy_mini_conversation_app.attention.social_attention import Role, SocialAttentionDecision


@dataclass(frozen=True)
class GlanceLease:
    """Deadline and generation timestamp for one temporary target."""

    started: float
    expires: float


@dataclass(frozen=True)
class GroupGazeSelection:
    """Selection over the existing calibrated face aims."""

    owns_gaze: bool
    target: int | None
    reason: str
    glance: GlanceLease | None = None


def group_gaze_enabled() -> bool:
    """Arm the research policy's motor adapter only by explicit opt-in."""
    return os.getenv("REACHY_MINI_SOCIAL_ATTENTION_MOTORS", "0").strip().lower() in {"1", "true", "on", "yes"}


def select_group_gaze(
    decision: SocialAttentionDecision | None,
    visible_ids: set[int],
    aim_ids: set[int],
    *,
    now: float,
    enabled: bool,
    allow_glance: bool = True,
    audible_boundary_confirmed: bool = False,
) -> GroupGazeSelection:
    """Resolve authority and target without publishing aims or sending commands."""
    if not enabled or decision is None:
        return GroupGazeSelection(False, None, "disabled")
    if len(visible_ids) < 2 and decision.mode != "temporary_face_loss":
        return GroupGazeSelection(False, None, "single_person")
    if decision.primary not in aim_ids or decision.mode == "temporary_face_loss":
        return GroupGazeSelection(True, None, "no_fresh_primary")
    if (
        allow_glance
        and (decision.reason != "engaged_participant_at_topic_boundary" or audible_boundary_confirmed)
        and decision.glance in aim_ids
        and decision.glance_started is not None
        and decision.glance_expires is not None
        and decision.glance_started <= now < decision.glance_expires
        and any(
            person.track_id == decision.glance and person.role in {Role.ATTENTIVE, Role.SIDE}
            for person in decision.people
        )
    ):
        return GroupGazeSelection(
            True, decision.glance, "engaged_glance", GlanceLease(decision.glance_started, decision.glance_expires)
        )
    return GroupGazeSelection(True, decision.primary, "primary")
