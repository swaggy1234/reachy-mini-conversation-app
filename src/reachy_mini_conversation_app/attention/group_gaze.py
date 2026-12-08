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
    orientation_yaw_rad: float | None = None


def selected_face_aim(
    selection: GroupGazeSelection,
    fresh_faces: dict[int, tuple[int, float, float]],
) -> tuple[int, float, float] | None:
    """Use a current face's pixels, or the midpoint for a group arrival."""
    selected = fresh_faces.get(selection.target) if selection.target is not None else None
    if selected is None or selection.reason != "arrival_group_center" or len(fresh_faces) < 2:
        return selected
    xs = [face[1] for face in fresh_faces.values()]
    ys = [face[2] for face in fresh_faces.values()]
    return selected[0], (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2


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
    allow_single: bool = False,
    include_arrival_anchor: bool = False,
    require_speech_face: bool = False,
    allow_audio_orientation: bool = False,
    max_observation_age: float = 0.6,
) -> GroupGazeSelection:
    """Resolve authority and target without publishing aims or sending commands."""
    if not enabled:
        return GroupGazeSelection(False, None, "disabled")
    if decision is None:
        return GroupGazeSelection(allow_single, None, "no_social_decision")
    if not allow_single and len(visible_ids) < 2 and decision.mode != "temporary_face_loss":
        return GroupGazeSelection(False, None, "single_person")
    if decision.observation_at is not None and not 0 <= now - decision.observation_at <= max_observation_age:
        return GroupGazeSelection(True, None, "stale_social_observation")
    if decision.interaction_state == "FACE_ACQUIRE":
        return GroupGazeSelection(True, None, decision.reason)
    if (
        allow_audio_orientation
        and decision.interaction_state == "AUDIO_SEEK"
        and decision.audio_orientation_yaw_rad is not None
    ):
        return GroupGazeSelection(
            True, None, "audio_first_orientation", orientation_yaw_rad=decision.audio_orientation_yaw_rad
        )
    if require_speech_face and (decision.primary is None or decision.speech_aim_track_id != decision.primary):
        return GroupGazeSelection(True, None, "waiting_for_supported_speaker_face")
    if include_arrival_anchor and decision.arrival_anchor in aim_ids and decision.primary is None:
        return GroupGazeSelection(True, decision.arrival_anchor, "arrival_group_center")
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
            person.track_id == decision.glance
            and (
                person.role in {Role.ATTENTIVE, Role.SIDE}
                # Presenting to the group includes silent audience members (bystanders).
                or (decision.reason == "presenting_to_group" and person.role == Role.BYSTANDER)
            )
            for person in decision.people
        )
    ):
        return GroupGazeSelection(
            True, decision.glance, "engaged_glance", GlanceLease(decision.glance_started, decision.glance_expires)
        )
    return GroupGazeSelection(True, decision.primary, "primary")
