"""Multiparty attention policy: WHO to look at (not HOW motors move).

Default off via REACHY_MINI_MULTIPARTY_ATTENTION=0.
When N==1, returns that track unchanged so single-person behavior is preserved.
Never uses face size / proximity as speaker evidence.
DoA-only face association is uncertain and must not force gaze switches.
"""

from __future__ import annotations
import os
import json
import time
import threading
from typing import Any, Literal
from pathlib import Path
from collections import deque
from dataclasses import field, dataclass


ConversationState = Literal[
    "IDLE",
    "GREETING",
    "LISTENING",
    "THINKING",
    "SPEAKING",
    "TURN_YIELDING",
]

EvidenceSource = Literal[
    "none",
    "sole_visible",
    "voice",
    "doa_uncertain",
    "verified",  # reserved for future AV / confirmed ASD
]


def multiparty_attention_enabled() -> bool:
    """Return True only when REACHY_MINI_MULTIPARTY_ATTENTION is explicitly on."""
    raw = os.environ.get("REACHY_MINI_MULTIPARTY_ATTENTION", "0").strip().lower()
    return raw in {"1", "true", "on", "yes"}


@dataclass(frozen=True)
class VisiblePerson:
    """One physical face track eligible for gaze (identity optional)."""

    track_id: int
    center_xy: tuple[float, float]
    box_area: float
    identity_name: str | None = None
    observation_age_s: float = 0.0


@dataclass(frozen=True)
class SpeakerEvidence:
    """Adapter for speaker claims — source reliability is explicit."""

    track_id: int | None
    source: EvidenceSource
    confidence: float
    fresh: bool
    reason: str = ""


@dataclass(frozen=True)
class MultipartyDecision:
    """Policy output consumed by GroupAttention / MovementManager preferred id."""

    gaze_track_id: int | None
    reason: str
    confidence: float
    attention_state: str
    hold: bool
    suggested_dwell_s: float
    switch_suppressed: bool
    suppressed_reason: str | None
    visible_count: int
    speaker_track_id: int | None
    speaker_source: EvidenceSource
    addressee_track_id: int | None
    eligible_ids: tuple[int, ...] = ()
    per_person: tuple[dict[str, object], ...] = ()


@dataclass
class MultipartyConfig:
    """Time-based switching rules (seconds)."""

    min_dwell_s: float = 1.4
    speaker_switch_dwell_s: float = 0.45
    cooldown_s: float = 0.8
    acknowledge_interval_s: float = 4.5
    acknowledge_glance_s: float = 0.7
    doa_min_confidence: float = 0.75
    verified_min_confidence: float = 0.55
    stale_observation_s: float = 0.6


@dataclass
class MultipartyAttentionPolicy:
    """Pure, lightweight WHO selector for N>=2; identity for N<=1."""

    config: MultipartyConfig = field(default_factory=MultipartyConfig)
    _gaze_id: int | None = None
    _gaze_since: float = 0.0
    _last_switch_at: float = 0.0
    _last_ack_at: float = 0.0
    _ack_return_id: int | None = None
    _ack_until: float = 0.0
    _last_decision: MultipartyDecision | None = None

    @property
    def last_decision(self) -> MultipartyDecision | None:
        """Return the most recent decision, or None before the first ``decide`` call."""
        return self._last_decision

    def decide(
        self,
        *,
        people: list[VisiblePerson],
        speaker: SpeakerEvidence,
        conversation_state: ConversationState,
        addressee_id: int | None,
        previous_gaze_id: int | None,
        now: float | None = None,
        responding: bool = False,
        audience: str = "speaker",
    ) -> MultipartyDecision:
        """Select a physical gaze track. Never commands motors."""
        stamp = time.monotonic() if now is None else now
        cfg = self.config
        fresh_people = [p for p in people if p.observation_age_s <= cfg.stale_observation_s]
        visible = fresh_people if fresh_people else list(people)
        ids = [p.track_id for p in visible]
        n = len(ids)

        # Seed from previous gaze / controller memory.
        if previous_gaze_id is not None and self._gaze_id is None:
            self._gaze_id = previous_gaze_id
            self._gaze_since = stamp

        # Finish acknowledgment glance.
        if self._ack_until and stamp >= self._ack_until:
            if self._ack_return_id in ids:
                self._gaze_id = self._ack_return_id
                self._gaze_since = stamp
            self._ack_until = 0.0
            self._ack_return_id = None

        # Listening needs a stable primary speaker — abort acknowledgment glances.
        if conversation_state == "LISTENING" and self._ack_until:
            if self._ack_return_id in ids:
                self._gaze_id = self._ack_return_id
                self._gaze_since = stamp
            self._ack_until = 0.0
            self._ack_return_id = None

        if n == 0:
            decision = MultipartyDecision(
                gaze_track_id=None,
                reason="zero_people_idle",
                confidence=0.0,
                attention_state=conversation_state,
                hold=True,
                suggested_dwell_s=cfg.min_dwell_s,
                switch_suppressed=False,
                suppressed_reason=None,
                visible_count=0,
                speaker_track_id=speaker.track_id if speaker.fresh else None,
                speaker_source=speaker.source,
                addressee_track_id=addressee_id,
                eligible_ids=(),
                per_person=(),
            )
            self._last_decision = decision
            return decision

        if n == 1:
            only = ids[0]
            self._gaze_id = only
            self._gaze_since = stamp
            decision = MultipartyDecision(
                gaze_track_id=only,
                reason="single_person_passthrough",
                confidence=1.0,
                attention_state=conversation_state,
                hold=True,
                suggested_dwell_s=cfg.min_dwell_s,
                switch_suppressed=False,
                suppressed_reason=None,
                visible_count=1,
                speaker_track_id=only if speaker.track_id in (None, only) else speaker.track_id,
                speaker_source=speaker.source if speaker.track_id in (None, only) else "none",
                addressee_track_id=addressee_id if addressee_id in ids else only,
                eligible_ids=(only,),
                per_person=(self._person_row(visible[0], only, speaker, addressee_id),),
            )
            self._last_decision = decision
            return decision

        # --- N >= 2 ---
        desired, reason, confidence = self._desired_target(
            ids=ids,
            speaker=speaker,
            conversation_state=conversation_state,
            addressee_id=addressee_id,
            responding=responding,
            audience=audience,
            stamp=stamp,
            n=n,
        )

        hold = False
        suppressed = False
        suppressed_reason = None
        current = self._gaze_id if self._gaze_id in ids else None
        dwell = stamp - self._gaze_since if self._gaze_since else cfg.min_dwell_s

        if desired is None:
            desired = current if current is not None else ids[0]
            reason = reason or "hold_or_seed_leftmost"
            confidence = min(confidence, 0.35)
            hold = True

        if current is not None and desired != current:
            # DoA-uncertain must never force a switch.
            if speaker.source == "doa_uncertain" and desired == speaker.track_id:
                desired = current
                reason = "hold_doa_uncertain"
                confidence = min(confidence, 0.4)
                hold = True
                suppressed = True
                suppressed_reason = "doa_uncertain_no_force_switch"
            else:
                verified_switch = (
                    speaker.source in {"voice", "verified"}
                    and speaker.fresh
                    and desired == speaker.track_id
                    and speaker.confidence >= cfg.verified_min_confidence
                )
                addressee_switch = (
                    conversation_state in {"SPEAKING", "THINKING"}
                    and addressee_id is not None
                    and desired == addressee_id
                )
                min_dwell = cfg.speaker_switch_dwell_s if (verified_switch or addressee_switch) else cfg.min_dwell_s
                if dwell < min_dwell:
                    desired = current
                    hold = True
                    suppressed = True
                    suppressed_reason = f"dwell_block:{dwell:.2f}<{min_dwell:.2f}"
                    reason = suppressed_reason
                elif stamp - self._last_switch_at < cfg.cooldown_s and not verified_switch:
                    desired = current
                    hold = True
                    suppressed = True
                    suppressed_reason = "cooldown"
                    reason = "cooldown_hold"
                else:
                    self._last_switch_at = stamp
                    self._gaze_since = stamp

        if desired != self._gaze_id:
            if self._gaze_id is not None and desired in ids and not suppressed:
                self._last_switch_at = stamp
                self._gaze_since = stamp
            self._gaze_id = desired

        # Occasional acknowledgment of the other person (2 people) during pauses —
        # only after we have already dwelled on the primary target.
        gaze_dwell = stamp - self._gaze_since if self._gaze_since else 0.0
        if (
            not suppressed
            and n == 2
            and conversation_state in {"SPEAKING", "IDLE", "THINKING"}
            and audience != "group"
            and stamp - self._last_ack_at >= cfg.acknowledge_interval_s
            and gaze_dwell >= cfg.min_dwell_s
            and self._ack_until == 0.0
            and self._gaze_id in ids
        ):
            other = next((i for i in ids if i != self._gaze_id), None)
            if other is not None:
                self._ack_return_id = self._gaze_id
                self._ack_until = stamp + cfg.acknowledge_glance_s
                self._last_ack_at = stamp
                self._gaze_id = other
                self._gaze_since = stamp
                reason = "acknowledge_other"
                confidence = 0.45
                desired = other

        if self._ack_until and stamp < self._ack_until and self._gaze_id in ids:
            reason = "acknowledge_glance"
            desired = self._gaze_id

        per_person = tuple(self._person_row(p, desired, speaker, addressee_id) for p in visible)
        decision = MultipartyDecision(
            gaze_track_id=desired,
            reason=reason,
            confidence=confidence,
            attention_state=conversation_state,
            hold=hold,
            suggested_dwell_s=cfg.min_dwell_s,
            switch_suppressed=suppressed,
            suppressed_reason=suppressed_reason,
            visible_count=n,
            speaker_track_id=speaker.track_id if speaker.fresh else None,
            speaker_source=speaker.source,
            addressee_track_id=addressee_id if addressee_id in ids else None,
            eligible_ids=tuple(ids),
            per_person=per_person,
        )
        self._last_decision = decision
        return decision

    def _desired_target(
        self,
        *,
        ids: list[int],
        speaker: SpeakerEvidence,
        conversation_state: ConversationState,
        addressee_id: int | None,
        responding: bool,
        audience: str,
        stamp: float,
        n: int,
    ) -> tuple[int | None, str, float]:
        cfg = self.config
        verified = (
            speaker.fresh
            and speaker.track_id in ids
            and speaker.source in {"voice", "verified"}
            and speaker.confidence >= cfg.verified_min_confidence
        )
        doa_ok = (
            speaker.fresh
            and speaker.track_id in ids
            and speaker.source == "doa_uncertain"
            and speaker.confidence >= cfg.doa_min_confidence
        )

        if conversation_state == "LISTENING":
            if verified:
                return speaker.track_id, "listening_verified_speaker", speaker.confidence
            if addressee_id in ids:
                return addressee_id, "listening_hold_addressee", 0.55
            if doa_ok and self._gaze_id == speaker.track_id:
                return speaker.track_id, "listening_hold_doa_consistent", 0.45
            return self._gaze_id if self._gaze_id in ids else None, "listening_ambiguous_hold", 0.4

        if conversation_state in {"SPEAKING", "THINKING"} or responding:
            if audience == "group":
                # Keep current if visible; otherwise left-most — no round-robin here.
                if self._gaze_id in ids:
                    return self._gaze_id, "speaking_group_hold", 0.4
                return ids[0], "speaking_group_seed", 0.35
            if addressee_id in ids:
                return addressee_id, "speaking_addressee", 0.9
            if verified:
                return speaker.track_id, "speaking_verified_speaker", speaker.confidence
            return self._gaze_id if self._gaze_id in ids else None, "speaking_hold", 0.5

        if conversation_state == "TURN_YIELDING":
            if verified:
                return speaker.track_id, "yield_verified_speaker", speaker.confidence
            if addressee_id in ids:
                return addressee_id, "yield_addressee", 0.7
            return self._gaze_id if self._gaze_id in ids else None, "yield_hold", 0.5

        if conversation_state == "GREETING":
            # Caller / GroupAttention owns greeting target; hold current.
            return self._gaze_id if self._gaze_id in ids else ids[0], "greeting_hold", 0.55

        # IDLE / default
        if verified:
            return speaker.track_id, "idle_verified_speaker", speaker.confidence
        if addressee_id in ids:
            return addressee_id, "idle_hold_addressee", 0.5
        if n >= 4 and self._gaze_id in ids:
            return self._gaze_id, "crowd_stable_hold", 0.4
        if self._gaze_id in ids:
            return self._gaze_id, "idle_hold", 0.4
        return ids[0], "idle_seed_leftmost", 0.3

    @staticmethod
    def _person_row(
        person: VisiblePerson,
        gaze_id: int | None,
        speaker: SpeakerEvidence,
        addressee_id: int | None,
    ) -> dict[str, object]:
        return {
            "track_id": person.track_id,
            "identity": person.identity_name,
            "observation_age_s": round(person.observation_age_s, 3),
            "is_gaze_target": person.track_id == gaze_id,
            "is_addressee": person.track_id == addressee_id,
            "is_speaker_claim": person.track_id == speaker.track_id and speaker.fresh,
            "speaker_source": speaker.source if person.track_id == speaker.track_id else "none",
            "eligible": person.observation_age_s < 1.0,
            # Explicitly unused for speaker decisions:
            "box_area": round(person.box_area, 1),
        }


def build_speaker_evidence(
    *,
    voice_track_id: int | None,
    doa_track_id: int | None,
    doa_confident: bool,
    sole_visible_id: int | None,
    speech_active: bool,
    visible_count: int,
) -> SpeakerEvidence:
    """Classify speaker evidence without coupling to a detector implementation."""
    if voice_track_id is not None:
        return SpeakerEvidence(
            track_id=voice_track_id,
            source="voice",
            confidence=0.92,
            fresh=True,
            reason="voice_name_match",
        )
    if visible_count == 1 and sole_visible_id is not None and speech_active:
        return SpeakerEvidence(
            track_id=sole_visible_id,
            source="sole_visible",
            confidence=0.7,
            fresh=True,
            reason="sole_visible_with_speech",
        )
    if doa_track_id is not None and speech_active:
        return SpeakerEvidence(
            track_id=doa_track_id,
            source="doa_uncertain",
            confidence=0.8 if doa_confident else 0.55,
            fresh=True,
            reason="doa_margin_match" if doa_confident else "doa_weak",
        )
    return SpeakerEvidence(
        track_id=None,
        source="none",
        confidence=0.0,
        fresh=False,
        reason="no_speaker_evidence",
    )


def speaker_is_verified(source: EvidenceSource | str) -> bool:
    """DoA-only and sole-visible are never 'verified active speaker' for UI/logging."""
    return source in {"voice", "verified"}


@dataclass
class AttentionDryRunLog:
    """Rolling dry-run event log + optional JSONL export (no A/V recording)."""

    max_events: int = 200
    export_path: Path | None = None
    _events: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=200))
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _prev_proposed: int | None = None
    _proposed_since: float = 0.0
    _switch_count: int = 0
    _samples: int = 0
    _dwell_sum: float = 0.0
    _unsupported_speaker_switches: int = 0
    _stale_or_missing: int = 0
    _latencies_ms: deque[float] = field(default_factory=lambda: deque(maxlen=200))
    _seen_track_ids: set[int] = field(default_factory=set)

    def __post_init__(self) -> None:
        """Create the bounded event deque sized by ``max_events``."""
        self._events = deque(maxlen=self.max_events)

    def record(
        self,
        *,
        decision: MultipartyDecision,
        actual_gaze_id: int | None,
        people: list[VisiblePerson],
        now: float | None = None,
        observation_latency_ms: float | None = None,
        frame_id: int | None = None,
    ) -> dict[str, Any] | None:
        """Append an event when the *proposed* gaze changes (or on first sample)."""
        stamp = time.time() if now is None else now
        mono = time.monotonic()
        proposed = decision.gaze_track_id
        dwell = 0.0
        changed = proposed != self._prev_proposed
        if self._proposed_since:
            dwell = max(0.0, mono - self._proposed_since)
        event: dict[str, Any] | None = None
        with self._lock:
            self._samples += 1
            for person in people:
                self._seen_track_ids.add(person.track_id)
            if observation_latency_ms is not None:
                self._latencies_ms.append(float(observation_latency_ms))
            if proposed is not None and proposed not in {p.track_id for p in people}:
                self._stale_or_missing += 1
            if changed:
                if self._prev_proposed is not None:
                    self._switch_count += 1
                    self._dwell_sum += dwell
                    # Unsupported: proposed switch driven only by uncertain DoA.
                    if (
                        decision.speaker_source == "doa_uncertain"
                        and proposed == decision.speaker_track_id
                        and not decision.switch_suppressed
                    ):
                        self._unsupported_speaker_switches += 1
                event = {
                    "wall_time": stamp,
                    "monotonic": mono,
                    "frame_id": frame_id,
                    "actual_gaze_track_id": actual_gaze_id,
                    "proposed_gaze_track_id": proposed,
                    "previous_proposed_gaze_track_id": self._prev_proposed,
                    "reason": decision.reason,
                    "evidence_source": decision.speaker_source,
                    "speaker_verified": speaker_is_verified(decision.speaker_source),
                    "speaker_track_id": decision.speaker_track_id,
                    "addressee_track_id": decision.addressee_track_id,
                    "confidence": decision.confidence,
                    "dwell_before_s": round(dwell, 3) if self._prev_proposed is not None else None,
                    "switch_suppressed": decision.switch_suppressed,
                    "suppressed_reason": decision.suppressed_reason,
                    "visible_count": decision.visible_count,
                    "visible_track_ids": [p.track_id for p in people],
                    "attention_state": decision.attention_state,
                    "observation_latency_ms": observation_latency_ms,
                }
                self._events.append(event)
                self._prev_proposed = proposed
                self._proposed_since = mono
                self._append_export(event)
            elif self._samples == 1:
                # Seed log so the panel is never empty on first frame.
                event = {
                    "wall_time": stamp,
                    "monotonic": mono,
                    "frame_id": frame_id,
                    "actual_gaze_track_id": actual_gaze_id,
                    "proposed_gaze_track_id": proposed,
                    "previous_proposed_gaze_track_id": None,
                    "reason": decision.reason,
                    "evidence_source": decision.speaker_source,
                    "speaker_verified": speaker_is_verified(decision.speaker_source),
                    "speaker_track_id": decision.speaker_track_id,
                    "addressee_track_id": decision.addressee_track_id,
                    "confidence": decision.confidence,
                    "dwell_before_s": None,
                    "switch_suppressed": decision.switch_suppressed,
                    "suppressed_reason": decision.suppressed_reason,
                    "visible_count": decision.visible_count,
                    "visible_track_ids": [p.track_id for p in people],
                    "attention_state": decision.attention_state,
                    "observation_latency_ms": observation_latency_ms,
                    "seed": True,
                }
                self._events.append(event)
                self._prev_proposed = proposed
                self._proposed_since = mono
                self._append_export(event)
        return event

    def _append_export(self, event: dict[str, Any]) -> None:
        if self.export_path is None:
            return
        try:
            self.export_path.parent.mkdir(parents=True, exist_ok=True)
            with self.export_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(event, separators=(",", ":")) + "\n")
        except OSError:
            pass

    def recent(self, limit: int = 40) -> list[dict[str, Any]]:
        """Return up to the ``limit`` most recent events, oldest first."""
        with self._lock:
            items = list(self._events)
        return items[-max(0, limit) :]

    def metrics_snapshot(self) -> dict[str, Any]:
        """Return aggregate switch, dwell, staleness and latency metrics."""
        with self._lock:
            switches = self._switch_count
            avg_dwell = (self._dwell_sum / switches) if switches else None
            lats = list(self._latencies_ms)
            avg_lat = (sum(lats) / len(lats)) if lats else None
            return {
                "samples": self._samples,
                "proposed_switch_count": switches,
                "avg_dwell_before_switch_s": None if avg_dwell is None else round(avg_dwell, 3),
                "unsupported_doa_driven_switches": self._unsupported_speaker_switches,
                "stale_or_missing_proposed": self._stale_or_missing,
                "avg_observation_latency_ms": None if avg_lat is None else round(avg_lat, 1),
                "unique_track_ids_seen": sorted(self._seen_track_ids),
                "export_path": str(self.export_path) if self.export_path else None,
            }

    def export_json(self) -> dict[str, Any]:
        """Return metrics plus all retained events as one JSON-serialisable dict."""
        return {
            "metrics": self.metrics_snapshot(),
            "events": self.recent(self.max_events),
        }
