"""Deterministic social gaze proposals for simulation and production shadow mode."""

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
        self._candidate_since = 0.0
        self._speaker: int | None = None
        self._glance: int | None = None
        self._glance_until = 0.0
        self._glance_reason = ""
        self._last_glance = float("-inf")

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
        offscreen_request: bool = False,
        explicit_target: int | None = None,
        motion_busy: bool = False,
        group_addressed: bool = False,
        allow_glance: bool = True,
        topic_boundary: bool = False,
        verified_people: Mapping[int, int] | None = None,
        world_bearings: Mapping[int, float] | None = None,
    ) -> SocialAttentionDecision:
        """Advance using monotonic time; stale and burst inputs never replay ticks."""
        cfg = self.config
        verified_people = verified_people or {}
        world_bearings = world_bearings or {}
        if self.last is not None and now - self.last.timestamp + 1e-9 < cfg.tick:
            return self.last
        if self.last is not None and now - self.last.timestamp > cfg.max_observation_age:
            self._candidate = None

        visible = {
            person.track_id: now - person.observation_age_s
            for person in people
            if 0 <= person.observation_age_s <= cfg.max_observation_age
        }
        self._people = {
            key: person
            for key, person in self._people.items()
            if key in visible or now - person.last_seen <= cfg.loss_grace
        }
        for key, seen in visible.items():
            person = self._people.get(key)
            if person is None or seen - person.last_seen > cfg.loss_grace:
                self._people[key] = _Participant(seen, seen)
            else:
                person.last_seen = max(person.last_seen, seen)
        stable = {key for key in visible if visible[key] - self._people[key].first_seen + 1e-9 >= cfg.arrival}
        explicit = explicit_target if explicit_target in stable else None
        addressee = (
            addressee_id if (responding or conversation_state == "SPEAKING") and addressee_id in stable else None
        )
        supported = (
            speaker.track_id
            if (
                speech_active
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
        desired = explicit if explicit is not None else reliable if reliable is not None else addressee
        if self._primary not in self._people:
            self._primary = None
        remaining = max(0.0, cfg.dwell - (now - self._primary_since)) if self._primary is not None else 0.0
        uncertain = speech_active and reliable is None
        group = len(stable) > 1
        mode = "group_idle" if group else "single_person" if stable else "idle"
        intent = "attend" if self._primary is not None else "hold" if stable else "disengage"
        reason = "current_partner" if self._primary is not None else "no_engaged_target"
        if self._primary is not None and self._primary not in visible and explicit is None:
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
                )
        elif uncertain and desired is None:
            mode, intent, reason = "uncertain", "hold", "insufficient_speaker_evidence"
        elif self._primary is None and not motion_busy:
            fallback = min(engaged) if engaged else next(iter(stable)) if len(stable) == 1 else None
            if fallback is not None:
                self._primary, self._primary_since = fallback, now
                remaining = cfg.dwell
                intent, reason = "attend", "available_participant"
        elif addressee is not None:
            mode, reason = "group_speaking" if group else mode, "intended_addressee"
        elif reliable == self._primary and reliable is not None:
            mode, intent, reason = "group_listening" if group else mode, "attentive_listen", "supported_speaker"

        glance_allowed = (
            cfg.glances
            and allow_glance
            and group
            and self._primary in stable
            and explicit is None
            and not uncertain
            and not motion_busy
            and not offscreen_request
            and (desired is None or desired == self._primary)
        )
        if not glance_allowed or self._glance not in stable or now >= self._glance_until:
            self._glance = None
        if (
            glance_allowed
            and self._glance is None
            and remaining == 0
            and now - self._last_glance >= cfg.glance_cooldown
        ):
            # A stable arrival can be acknowledged once, without joining the group.
            arrivals = [
                key
                for key in stable - {self._primary}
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
            mode = "acknowledge_arrival" if self._glance_reason == "stable_arrival" else "glance_side_participant"
            intent, reason = "glance", self._glance_reason
        elif group and group_addressed and mode not in {"turn_transition", "temporary_face_loss", "uncertain"}:
            mode, intent, reason = "group_speaking", "attend_group", "group_address"
        elif group and self._primary is None and mode == "group_idle":
            intent = "attend_group"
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
        )
        signature = (decision.primary, decision.glance, decision.intent, decision.reason)
        if self.last is None or signature != (self.last.primary, self.last.glance, self.last.intent, self.last.reason):
            logger.debug("Social attention %s", decision.snapshot())
        self.last = decision
        return decision
