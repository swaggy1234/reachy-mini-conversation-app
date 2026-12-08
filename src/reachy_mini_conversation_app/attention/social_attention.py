"""Shared social gaze decisions for the live app, shadow mode, and simulation."""

from __future__ import annotations
import math
import logging
from enum import StrEnum
from dataclasses import asdict, dataclass
from collections.abc import Mapping

from reachy_mini_conversation_app.multiparty_attention import VisiblePerson, SpeakerEvidence


logger = logging.getLogger(__name__)


class Role(StrEnum):
    """Estimated participation role of a face track."""

    UNKNOWN = "unknown"
    SPEAKER = "speaker"
    ATTENTIVE = "attentive_participant"
    SIDE = "side_participant"
    BYSTANDER = "bystander"


@dataclass(frozen=True)
class SocialConfig:
    """Hypotheses for offline tuning, in seconds."""

    tick: float = 0.2
    dwell: float = 3.0
    speaker_persistence: float = 0.6
    arrival: float = 0.8
    glance_duration: float = 0.6
    glance_cooldown: float = 4.0
    glance_deadband_rad: float = math.radians(6)
    loss_grace: float = 1.0
    participation_timeout: float = 45.0
    max_observation_age: float = 0.6
    glances: bool = False
    backchannels: bool = False
    # Presenting to a group (the host addresses everyone, e.g. a co-host's "tell them about the lab"): look
    # around the audience, silent members included, returning to the primary partner between looks.
    present_duration: float = 1.8
    present_cooldown: float = 3.0


@dataclass(frozen=True)
class PersonSocialState:
    """A transient face track and its estimated conversational role."""

    track_id: int
    role: Role
    face_state: str
    last_seen: float
    last_glanced: float | None
    speaking_turns: int
    evidence: str
    person_id: int | None
    world_bearing_rad: float | None


@dataclass(frozen=True)
class SocialAttentionDecision:
    """Read-only social intent; physical authority is always false in shadow."""

    timestamp: float
    mode: str
    primary: int | None
    glance: int | None
    intent: str
    reason: str
    remaining_dwell: float
    people: tuple[PersonSocialState, ...]
    backchannel: str | None = None
    movement_eligible: bool = False
    motor_status: str = "dry-run"
    glance_started: float | None = None
    glance_expires: float | None = None
    arrival_anchor: int | None = None
    observation_at: float | None = None
    speech_aim_track_id: int | None = None
    audio_orientation_yaw_rad: float | None = None
    interaction_state: str = "IDLE_LISTENING"
    confidence: float | None = None

    def snapshot(self) -> dict[str, object]:
        """Serialize the proposal for diagnostics."""
        return asdict(self)


@dataclass
class _Participant:
    first_seen: float
    last_seen: float
    participated: float | None = None
    glanced: float | None = None
    turns: int = 0


@dataclass(frozen=True)
class BackchannelPolicy:
    """Propose a visual acknowledgement after a supported turn ends."""

    enabled: bool = False

    def propose(self, *, turn_ended: bool, steady: bool) -> str | None:
        """Return a low-priority nod proposal at a quiet turn boundary."""
        return "nod" if self.enabled and turn_ended and steady else None


class SocialAttentionPolicy:
    """Evaluate one coalesced perception snapshot per scheduler interval."""

    def __init__(self, config: SocialConfig | None = None) -> None:
        """Initialize a scheduler with no participant or movement state."""
        self.config = config or SocialConfig()
        self.backchannel = BackchannelPolicy(self.config.backchannels)
        self.last: SocialAttentionDecision | None = None
        self._people: dict[int, _Participant] = {}
        self._primary: int | None = None
        self._primary_since = 0.0
        self._candidate: int | None = None
        self._direction_candidate: int | None = None
        self._direction_since = 0.0
        self._candidate_since = 0.0
        self._speaker: int | None = None
        self._glance: int | None = None
        self._glance_until = 0.0
        self._glance_reason = ""
        self._last_glance = float("-inf")
        self._arrival_anchor: int | None = None
        self._speech_aim: tuple[int, float] | None = None
        self._acquiring_face = False

    def propose_confirmed_wake(
        self,
        *,
        now: float,
        observation_at: float,
        yaw: float,
        motion_busy: bool,
    ) -> SocialAttentionDecision | None:
        """Propose an accepted wake without advancing face-track hysteresis."""
        if motion_busy or not 0 <= now - observation_at <= self.config.max_observation_age:
            return None
        return SocialAttentionDecision(
            now,
            "offscreen_voice_request",
            None,
            None,
            "listen_offscreen",
            "confirmed_wake_direction",
            0.0,
            (),
            observation_at=observation_at,
            audio_orientation_yaw_rad=yaw,
            interaction_state="AUDIO_SEEK",
        )

    def advance(
        self,
        *,
        now: float,
        people: list[VisiblePerson],
        speaker: SpeakerEvidence,
        conversation_state: str = "IDLE",
        addressee_id: int | None = None,
        responding: bool = False,
        speech_active: bool = False,
        directional_target: int | None = None,
        directional_confidence: float | None = None,
        offscreen_request: bool = False,
        audio_orientation_yaw_rad: float | None = None,
        acquiring_face: bool = False,
        explicit_target: int | None = None,
        motion_busy: bool = False,
        group_addressed: bool = False,
        allow_glance: bool = True,
        topic_boundary: bool = False,
        verified_people: Mapping[int, int] | None = None,
        world_bearings: Mapping[int, float] | None = None,
        arrival_tracks: tuple[int, ...] = (),
        engagement_ids: set[int] | None = None,
        observation_at: float | None = None,
    ) -> SocialAttentionDecision:
        """Advance using monotonic time; stale and burst inputs never replay ticks."""
        cfg = self.config
        verified_people = verified_people or {}
        world_bearings = world_bearings or {}
        if self.last is not None and now - self.last.timestamp + 1e-9 < cfg.tick:
            return self.last
        if self.last is not None and now - self.last.timestamp > cfg.max_observation_age:
            self._candidate = None
            self._direction_candidate = None
            # No frames arrived (camera stall): that time is not evidence anyone left. Carry participants
            # (and the current partner) across it so a reacquired person is not a new arrival.
            unobserved = now - self.last.timestamp - cfg.max_observation_age
            for key in getattr(self, "_last_visible", set()):
                if key in self._people:
                    self._people[key].last_seen += unobserved
        if acquiring_face and not self._acquiring_face:
            self._primary = None
            self._speech_aim = None
            self._direction_candidate = None
        self._acquiring_face = acquiring_face

        visible = {
            person.track_id: now - person.observation_age_s
            for person in people
            if 0 <= person.observation_age_s <= cfg.max_observation_age
        }
        self._last_visible = set(visible)  # Who the latest frame showed (carried across a camera stall).
        self._people = {
            key: person
            for key, person in self._people.items()
            if key in visible or now - person.last_seen <= cfg.loss_grace
        }
        seen: float | None
        for key, seen in visible.items():
            person = self._people.get(key)
            if person is None or seen - person.last_seen > cfg.loss_grace:
                self._people[key] = _Participant(seen, seen)
            else:
                person.last_seen = max(person.last_seen, seen)
        stable = {key for key in visible if visible[key] - self._people[key].first_seen + 1e-9 >= cfg.arrival}
        engaged_view = stable if engagement_ids is None else stable & engagement_ids
        explicit = explicit_target if explicit_target in stable else None
        addressee = (
            addressee_id if (responding or conversation_state == "SPEAKING") and addressee_id in stable else None
        )
        supported = (
            speaker.track_id
            if (
                speech_active
                and not responding
                and speaker.fresh
                and speaker.source in {"voice", "verified"}
                and speaker.track_id in stable
            )
            else None
        )
        if supported != self._candidate:
            self._candidate, self._candidate_since = supported, now
        reliable = supported if now - self._candidate_since + 1e-9 >= cfg.speaker_persistence else None
        turn_ended = self._speaker is not None and supported is None and not speech_active
        if reliable is not None:
            person = self._people[reliable]
            person.participated = now
            if reliable != self._speaker:
                person.turns += 1
        self._speaker = reliable
        for addressed in (explicit, addressee):
            if addressed is not None:
                self._people[addressed].participated = now
        engaged = {
            key
            for key in stable
            if (seen := self._people[key].participated) is not None and now - seen <= cfg.participation_timeout
        }
        candidate = directional_target if directional_target in stable and (not responding or acquiring_face) else None
        if candidate != self._direction_candidate:
            self._direction_candidate, self._direction_since = candidate, now
        directional = candidate if now - self._direction_since + 1e-9 >= cfg.speaker_persistence else None
        desired = next((target for target in (explicit, reliable, addressee, directional) if target is not None), None)
        if acquiring_face:
            desired = directional
        audio_seek = audio_orientation_yaw_rad is not None and not responding and not motion_busy
        if self._primary not in self._people:
            self._primary = None
        remaining = max(0.0, cfg.dwell - (now - self._primary_since)) if self._primary is not None else 0.0
        uncertain = speech_active and not responding and reliable is None and directional is None
        group = len(stable) > 1
        mode = "group_idle" if group else "single_person" if stable else "idle"
        intent = "attend" if self._primary is not None else "hold" if stable else "disengage"
        reason = "current_partner" if self._primary is not None else "no_engaged_target"
        if audio_seek:
            mode, intent, reason = "offscreen_voice_request", "listen_offscreen", "confirmed_wake_direction"
            self._primary = self._speech_aim = None
            remaining = 0.0
        elif acquiring_face and desired is None:
            mode, intent, reason = "face_acquisition", "hold", "waiting_for_caller_face"
        elif self._primary is not None and self._primary not in visible and explicit is None:
            mode, intent, reason = "temporary_face_loss", "hold", "loss_grace"
        elif offscreen_request and desired is None:
            mode, intent, reason = "offscreen_voice_request", "listen_offscreen", "independent_voice_gate"
        elif desired is not None and desired != self._primary:
            if motion_busy or (remaining > 0 and explicit is None):
                mode, intent, reason = "turn_transition", "hold", "motion_busy" if motion_busy else "minimum_dwell"
            else:
                self._primary, self._primary_since = desired, now
                remaining = cfg.dwell
                mode, intent = "turn_transition", "attend"
                reason = (
                    "explicit_target"
                    if explicit is not None
                    else "supported_speaker"
                    if reliable is not None
                    else "addressee"
                    if addressee is not None
                    else "provisional_direction"
                )
        elif uncertain and desired is None:
            mode, intent, reason = "uncertain", "hold", "insufficient_speaker_evidence"
        elif self._primary is None and not motion_busy:
            fallback = min(engaged) if engaged else next(iter(engaged_view)) if len(engaged_view) == 1 else None
            if fallback is not None:
                self._primary, self._primary_since = fallback, now
                remaining = cfg.dwell
                intent, reason = "attend", "available_participant"
        elif addressee is not None:
            mode, reason = "group_speaking" if group else mode, "intended_addressee"
        elif reliable == self._primary and reliable is not None:
            mode, intent, reason = "group_listening" if group else mode, "attentive_listen", "supported_speaker"

        if directional is not None and reliable is None and self._primary == directional and intent == "attend":
            mode, intent, reason = "group_listening" if group else mode, "attentive_listen", "provisional_direction"

        presenting = group and group_addressed
        glance_allowed = (
            (cfg.glances or presenting)
            and allow_glance
            and group
            and self._primary in stable
            and explicit is None
            and not uncertain
            and not motion_busy
            and not offscreen_request
            and not audio_seek
            and not acquiring_face
            and directional is None
            and (desired is None or desired == self._primary)
        )
        if not glance_allowed or self._glance not in stable or now >= self._glance_until:
            self._glance = None
        if topic_boundary and self._glance_reason == "presenting_to_group":
            # A topic boundary's engaged-participant glance takes priority over (and is not held back by the
            # cooldown of) a presenting look.
            self._glance, self._last_glance, self._glance_reason = None, float("-inf"), ""
        if (
            glance_allowed
            and presenting
            and self._glance is None
            and not topic_boundary
            and now - self._last_glance >= cfg.present_cooldown
        ):
            primary_bearing = world_bearings.get(self._primary) if self._primary is not None else None
            audience = [
                key
                for key in stable - {self._primary}
                if primary_bearing is None
                or key not in world_bearings
                or abs(math.remainder(world_bearings[key] - primary_bearing, math.tau)) >= cfg.glance_deadband_rad
            ]
            if audience:
                # Least recently looked-at audience member first, so the look sweeps the whole group.
                self._glance = min(audience, key=lambda key: (self._people[key].glanced or float("-inf"), key))
                self._glance_reason = "presenting_to_group"
                self._glance_until, self._last_glance = now + cfg.present_duration, now
                self._people[self._glance].glanced = now
        if (
            glance_allowed
            and self._glance is None
            and remaining == 0
            and now - self._last_glance >= cfg.glance_cooldown
        ):
            # A stable arrival can be acknowledged once, without joining the group.
            arrivals: list[int] | set[int] = [
                key
                for key in engaged_view - {self._primary}
                if self._people[key].glanced is None and now - self._people[key].first_seen <= cfg.arrival + cfg.dwell
            ]
            candidates = arrivals or (sorted(engaged - {self._primary}) if turn_ended or topic_boundary else [])
            primary_bearing = world_bearings.get(self._primary) if self._primary is not None else None
            candidates = [
                key
                for key in candidates
                if primary_bearing is None
                or key not in world_bearings
                or abs(math.remainder(world_bearings[key] - primary_bearing, math.tau)) >= cfg.glance_deadband_rad
            ]
            if candidates:
                self._glance = min(candidates, key=lambda key: (self._people[key].first_seen, key))
                self._glance_reason = (
                    "stable_arrival"
                    if arrivals
                    else "engaged_participant_at_topic_boundary"
                    if topic_boundary
                    else "side_participant_at_turn_end"
                )
                self._glance_until, self._last_glance = now + cfg.glance_duration, now
                self._people[self._glance].glanced = now
        if self._glance is not None:
            mode = (
                "acknowledge_arrival"
                if self._glance_reason == "stable_arrival"
                else "presenting_to_group"
                if self._glance_reason == "presenting_to_group"
                else "glance_side_participant"
            )
            intent, reason = "glance", self._glance_reason
        elif (
            group
            and group_addressed
            and mode
            not in {
                "turn_transition",
                "temporary_face_loss",
                "uncertain",
                "face_acquisition",
                "offscreen_voice_request",
            }
        ):
            mode, intent, reason = "group_speaking", "attend_group", "group_address"
        elif group and self._primary is None and mode == "group_idle":
            intent = "attend_group"
        arrivals = (
            stable.intersection(arrival_tracks)
            if desired is None and not speech_active and not acquiring_face and not audio_seek
            else set()
        )
        if self._arrival_anchor not in arrivals:
            self._arrival_anchor = None
        if arrivals and self._arrival_anchor is None and not motion_busy:
            if all(key in world_bearings and math.isfinite(world_bearings[key]) for key in arrivals):
                center = math.atan2(
                    sum(math.sin(world_bearings[key]) for key in arrivals),
                    sum(math.cos(world_bearings[key]) for key in arrivals),
                )
                self._arrival_anchor = min(
                    arrivals, key=lambda key: (abs(math.remainder(world_bearings[key] - center, math.tau)), key)
                )
            else:
                positions = sorted(
                    (person.center_xy[0], person.track_id) for person in people if person.track_id in arrivals
                )
                midpoint = (positions[0][0] + positions[-1][0]) / 2
                self._arrival_anchor = min(positions, key=lambda pos: (abs(pos[0] - midpoint), pos[1]))[1]
        rows = tuple(
            PersonSocialState(
                key,
                Role.SPEAKER
                if key == reliable
                else Role.ATTENTIVE
                if key in engaged and key in {self._primary, addressee}
                else Role.SIDE
                if key in engaged
                else Role.BYSTANDER
                if key in stable
                else Role.UNKNOWN,
                "temporarily_lost" if key not in visible else "visible" if key in stable else "provisional",
                person.last_seen,
                person.glanced,
                person.turns,
                speaker.source
                if key == reliable
                else "participation_history"
                if key in engaged
                else "visual_presence",
                verified_people.get(key),
                world_bearings.get(key),
            )
            for key, person in sorted(self._people.items())
        )
        nod = self.backchannel.propose(
            turn_ended=turn_ended,
            steady=self._primary in stable
            and remaining == 0
            and not motion_busy
            and self._glance is None
            and mode not in {"turn_transition", "offscreen_voice_request"},
        )
        if self._primary is not None and self._primary in {reliable, directional, addressee}:
            self._speech_aim = (self._primary, now)
        speech_aim = self._speech_aim
        if audio_seek:
            interaction_state = "AUDIO_SEEK"
        elif mode == "face_acquisition":
            interaction_state = "FACE_ACQUIRE"
        elif responding:
            interaction_state = "CONVERSATIONAL_RESPONSE"
        elif mode == "temporary_face_loss" or (mode == "uncertain" and visible):
            interaction_state = "RECOVERY"
        elif reliable is not None or directional is not None:
            interaction_state = "SPEAKER_ATTENTION"
        elif group and (engaged_view or intent == "attend_group"):
            interaction_state = "GROUP_ATTENTION"
        elif engaged_view:
            interaction_state = "VISUAL_ENGAGEMENT"
        else:
            interaction_state = "IDLE_LISTENING"
        confidence = None
        if intent in {"attend", "attentive_listen"}:
            if reliable is not None and self._primary == reliable:
                confidence = speaker.confidence
            elif directional is not None and self._primary == directional:
                confidence = directional_confidence
        decision = SocialAttentionDecision(
            now,
            mode,
            self._primary,
            self._glance,
            intent,
            reason,
            remaining,
            rows,
            nod,
            glance_started=self._last_glance if self._glance is not None else None,
            glance_expires=self._glance_until if self._glance is not None else None,
            arrival_anchor=self._arrival_anchor,
            observation_at=observation_at,
            audio_orientation_yaw_rad=audio_orientation_yaw_rad if interaction_state == "AUDIO_SEEK" else None,
            interaction_state=interaction_state,
            confidence=confidence,
            speech_aim_track_id=(
                self._primary
                if speech_aim is not None and self._primary == speech_aim[0] and now - speech_aim[1] <= cfg.loss_grace
                else None
            ),
        )
        signature = (decision.primary, decision.glance, decision.intent, decision.reason)
        if self.last is None or signature != (self.last.primary, self.last.glance, self.last.intent, self.last.reason):
            logger.debug("Social attention %s", decision.snapshot())
        self.last = decision
        return decision
