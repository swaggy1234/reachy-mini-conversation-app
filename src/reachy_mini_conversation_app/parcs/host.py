"""Host state and the adapter from dialogue events to social attention inputs."""

from __future__ import annotations
import os
import time
import logging
from enum import StrEnum
from typing import cast
from threading import RLock
from collections import deque
from dataclasses import dataclass

from .knowledge import load_index
from .tour_intent import TOPICS, words, visitor_intent, invitation_reply, addresses_audience, is_topic_reference
from .visitor_arrival import MAX_FRAME_GAP, OFFER_TIMEOUT, DISPATCH_TIMEOUT, VisitorOffer, VisitorArrival
from reachy_mini_conversation_app.multiparty_attention import SpeakerEvidence


logger = logging.getLogger(__name__)


HOST_MOTION_TOOLS = frozenset(
    {"dance", "play_emotion", "move_head", "sweep_look", "go_to_sleep", "head_tracking", "address_people"}
)

_GREETING_INTENTS = {"proactive_greeting", "proactive_clarify", "proactive_decline"}


class HostState(StrEnum):
    """Lifecycle of a lab visit."""

    OFF = "off"
    WELCOME = "welcome"
    INTRO = "introduction"
    EXPLORING = "topic_exploration"
    FOLLOW_UP = "follow_up"
    QA = "open_qa"
    ANSWERING = "answering"
    INTERRUPTED = "interrupted"
    RESUMING = "resuming"
    CLOSING = "closing"
    STOPPED = "stopped"


class VisitPhase(StrEnum):
    """Coarse visit stage derived from host state and visitor-offer status."""

    WAITING = "waiting"
    VISITORS_PRESENT = "visitors_present"
    GREETING = "greeting"
    AWAITING_RESPONSE = "awaiting_response"
    TOUR = "tour"
    OPEN_QA = "open_qa"
    WRAP_UP = "wrap_up"
    COOLDOWN = "cooldown"


@dataclass(frozen=True)
class AttentionContext:
    """Conversation inputs only; the social policy owns gaze selection."""

    responding: bool
    addressee_id: int | None
    group_addressed: bool
    allow_glance: bool
    topic_boundary: bool


class PARCSHostController:
    """Track presentation and answers independently of audio generation."""

    def __init__(self) -> None:
        """Initialize a bounded, in-memory visit record."""
        self.state = HostState.OFF
        self.depth = "short"
        self.topic: str | None = None
        self.progress: list[str] = []
        self.question: str | None = None
        self.addressee: int | None = None
        self.audience = "group"
        self.cohost_request = False  # The latest question asked Reachy to address the others (co-host).
        self.playback = "idle"
        self.history: deque[dict[str, object]] = deque(maxlen=80)
        self.sources: tuple[str, ...] = ()
        self.resume_state: HostState | None = None
        self.last_text = ""
        self.previous_topic: str | None = None
        self.interrupted_topic: str | None = None
        self.media_resume_pending = False
        self.intent: str = "overview"
        self.options: tuple[str, ...] = ()
        self.planned_options: tuple[str, ...] = ()
        self.last_selected_menu: tuple[str, ...] = ()
        self.offered: set[str] = set()
        self.playout_until = 0.0
        self.output_ended = False

    def record(self, event: str, now: float, **data: object) -> None:
        """Append an event with the contemporaneous host state."""
        self.history.append({"event": event, "t": now, "state": self.state, **data})


class InteractionOrchestrator:
    """Coordinate the existing realtime speaker, host state, and shadow policy."""

    def __init__(self) -> None:
        """Create an off-by-default visit and a lightweight event lock."""
        self.host = PARCSHostController()
        self._lock = RLock()
        self._speaker: tuple[int, float] | None = None
        self._directional_speaker: tuple[int, float] | None = None
        self._user_speaking = False
        self._boundary_until = 0.0
        self._idle_question: tuple[str, float, tuple[int, float] | None] | None = None
        self._arrivals = VisitorArrival()
        self._visitor_offer: VisitorOffer | None = None
        self._last_final_question = float("-inf")
        self._visit_had_faces = False
        self._empty_since: float | None = None

    def observe_faces(
        self, captured_at: float, now: float, faces: dict[int, int | None], *, eligible: set[int] | None = None
    ) -> None:
        """Consume matched, fresh detector results, never dashboard leftovers."""
        with self._lock:
            prior = self._arrivals.last_frame
            self._arrivals.observe(captured_at, now, faces, eligible=eligible)
            if prior == self._arrivals.last_frame:
                return
            if faces or captured_at - prior > MAX_FRAME_GAP:
                self._empty_since = None
            offer = self._visitor_offer
            if offer is not None and any(track in faces for track in offer.tracks):
                offer.last_seen = captured_at
            host = self.host
            if host.state in {HostState.OFF, HostState.STOPPED}:
                return
            if faces:
                self._visit_had_faces = True
                return
            if not self._visit_had_faces:
                return
            self._empty_since = captured_at if self._empty_since is None else self._empty_since
            if (
                captured_at - self._empty_since >= 4.0
                and not self._user_speaking
                and host.playback not in {"queued", "submitted"}
            ):
                self._end_offer(now, "all_visitors_left")
                host.record("visit_departed", now, topic=host.topic)
                host.state, host.playback = HostState.OFF, "idle"
                host.addressee, host.audience = None, "group"
                self._arrivals.next_offer_at = now + self._arrivals.cooldown_s
                self._visit_had_faces = False
                self._empty_since = None

    def clear_face_presence(self, now: float) -> None:
        """Forget arrival tracking and any current speaker evidence."""
        with self._lock:
            self._arrivals.clear(now)
            self._empty_since = None
            self._speaker = self._directional_speaker = None

    def _offer_visitor_present(self, offer: VisitorOffer, now: float) -> bool:
        return self._arrivals.fresh(now) and any(track in self._arrivals.present for track in offer.tracks)

    def _offer_visitor_recent(self, offer: VisitorOffer, now: float) -> bool:
        # Missing frames on their own cannot establish that a visitor left.
        return not self._arrivals.fresh(now) or now - offer.last_seen <= 1.2

    def arrival_for_gaze(self, now: float) -> tuple[int, ...]:
        """Return stable arrival tracks the gaze may acknowledge: the offer's tracks, or eligible ones when idle and out of cooldown."""
        with self._lock:
            stable = self._arrivals.stable_tracks(now)
            if self._visitor_offer is not None:
                return tuple(track for track in stable if track in self._visitor_offer.tracks)
            if self.host.state == HostState.OFF and now >= self._arrivals.next_offer_at:
                return self._arrivals.eligible(now)
            return ()

    def visit_phase(self, now: float) -> VisitPhase:
        """Return the current visit phase."""
        with self._lock:
            if self.host.state == HostState.CLOSING or self.host.intent == "proactive_decline":
                return VisitPhase.WRAP_UP
            if self._visitor_offer is not None:
                return (
                    VisitPhase.AWAITING_RESPONSE
                    if self._visitor_offer.waiting_until is not None
                    else VisitPhase.GREETING
                )
            if self.host.state in {HostState.QA, HostState.ANSWERING}:
                return VisitPhase.OPEN_QA
            if self.host.state not in {HostState.OFF, HostState.STOPPED}:
                return VisitPhase.TOUR
            if now < self._arrivals.next_offer_at:
                return VisitPhase.COOLDOWN
            return VisitPhase.VISITORS_PRESENT if self._arrivals.eligible(now) else VisitPhase.WAITING

    def _end_offer(self, now: float, reason: str) -> None:
        if self._visitor_offer is None:
            return
        self._visitor_offer = None
        if reason != "unsent":
            self._arrivals.next_offer_at = max(self._arrivals.next_offer_at, now + self._arrivals.cooldown_s)
        self.host.record("visitor_offer_closed", now, reason=reason)
        if self.host.intent in _GREETING_INTENTS:
            self.host.state, self.host.playback = HostState.OFF, "idle"
            self.host.playout_until, self.host.output_ended = 0.0, False
            self.host.intent = "overview"
            self.host.question = None

    def reserve_greeting(self, now: float, *, audio_ready: bool, conversation_idle: bool) -> VisitorOffer | None:
        """Reserve at most one invitation for a group of stable arrivals."""
        with self._lock:
            host = self.host
            offer = self._visitor_offer
            if offer is not None:
                if offer.waiting_until is not None:
                    if now >= offer.waiting_until or not self._offer_visitor_recent(offer, now) or not audio_ready:
                        self._end_offer(now, "visitor_left_or_offer_expired")
                elif (host.playback == "queued" and now - offer.started >= DISPATCH_TIMEOUT) or (
                    host.playback == "submitted" and not host.output_ended and now > host.playout_until + 4.0
                ):
                    self._end_offer(now, "greeting_audio_timeout")
                return None
            waiting = host.state == HostState.WELCOME and not host.planned_options and host.question is None
            if (
                not (host.state == HostState.OFF or waiting)
                or host.playback != "idle"
                or self._user_speaking
                or now - self._last_final_question < 2.0
                or not audio_ready
                or not conversation_idle
            ):
                return None
            tracks = self._arrivals.eligible(now)
            if not tracks:
                return None
            self._idle_question = None
            self._visitor_offer = offer = VisitorOffer(tracks, now, last_seen=self._arrivals.last_frame)
            self._visit_had_faces = True
            host.state, host.intent = HostState.WELCOME, "proactive_greeting"
            host.addressee, host.audience = None, "group"
            host.playback = "queued"
            host.record("visitor_offer_reserved", now, tracks=list(tracks))
            return offer

    def dispatch_greeting(self, offer: VisitorOffer, now: float, *, audio_ready: bool) -> bool:
        """Mark a reserved greeting as sent if its visitors are still present and audio is ready; else close it as unsent."""
        with self._lock:
            if self._visitor_offer is not offer or offer.dispatched:
                return False
            if not audio_ready or self._user_speaking or not self._offer_visitor_present(offer, now):
                self._end_offer(now, "unsent")
                return False
            offer.dispatched = True
            self._arrivals.remember(offer.tracks, now)
            self.host.record("visitor_offer_dispatched", now, audience="group")
            return True

    def cancel_greeting(self, now: float, reason: str, *, unsent_only: bool = False) -> None:
        """Close the pending visitor offer with ``reason`` (only if unsent when ``unsent_only``)."""
        with self._lock:
            if unsent_only and (self._visitor_offer is None or self._visitor_offer.dispatched):
                return
            self._end_offer(now, reason)

    def control(self, action: str, now: float) -> bool:
        """Apply an operator-approved presentation action."""
        with self._lock:
            host = self.host
            if action in {"short", "standard", "detailed"}:
                self._end_offer(now, "operator_control")
                self.host = host = PARCSHostController()
                host.depth, host.state = action, HostState.WELCOME
                self._visit_had_faces = bool(self._arrivals.stable_tracks(now))
                self._empty_since = None
                host.planned_options = ("multi-robot", "aging-in-place")
                self._speaker, self._user_speaking = None, False
                self._directional_speaker = None
                self._idle_question = None
                self._boundary_until = now
            elif action == "stop":
                self._end_offer(now, "operator_stop")
                host.state, host.playback = HostState.STOPPED, "interrupted"
                host.addressee, host.audience = None, "none"
                host.resume_state = None
                host.interrupted_topic = None
            elif host.state in {HostState.OFF, HostState.STOPPED}:
                return False
            elif action == "qa":
                host.state = HostState.QA
                host.addressee, host.audience = None, "group"
            elif action == "resume" and (host.resume_state is not None or host.interrupted_topic is not None):
                host.state = HostState.RESUMING
                host.intent = "resume"
                if host.interrupted_topic is not None and host.interrupted_topic != host.topic:
                    host.previous_topic, host.topic = host.topic, host.interrupted_topic
                if not host.media_resume_pending:
                    host.addressee, host.audience = None, "group"
            elif action == "close":
                host.state = HostState.CLOSING
                host.addressee, host.audience = None, "group"
            else:
                return False
            if action != "stop":
                if action not in {"short", "standard", "detailed"} and self._visitor_offer is not None:
                    self._visitor_offer = None
                    host.intent = "overview" if action != "resume" else "resume"
                host.playback = "idle"
            host.playout_until, host.output_ended = 0.0, False
            self._boundary_until = now
            host.record("operator_control", now, action=action)
            return True

    def user_started(self, now: float, *, interrupt_playback: bool = True) -> None:
        """Start collecting visitor evidence and optionally interrupt playback."""
        with self._lock:
            self._speaker, self._user_speaking = None, True
            self._directional_speaker = None
            if interrupt_playback:
                self.interrupt(now)

    def interrupt(self, now: float) -> None:
        """Invalidate a partially played segment without counting its progress."""
        with self._lock:
            host = self.host
            if host.state in {HostState.OFF, HostState.STOPPED}:
                return
            self._boundary_until = now
            if host.state in {
                HostState.WELCOME,
                HostState.INTRO,
                HostState.RESUMING,
                HostState.EXPLORING,
                HostState.FOLLOW_UP,
            }:
                host.resume_state = host.state
            if host.playback in {"queued", "submitted"}:
                host.playout_until, host.output_ended = 0.0, False
                if host.interrupted_topic is None:
                    host.interrupted_topic = host.topic
                host.state, host.playback = HostState.INTERRUPTED, "interrupted"
                host.record("interruption", now)
                if self._visitor_offer is not None:
                    self._end_offer(now, "interrupted")

    def user_finished(self) -> None:
        """End VAD activity without discarding evidence for the pending transcript."""
        with self._lock:
            self._user_speaking = False

    def question(self, text: str, now: float) -> bool | None:
        """Plan one spoken turn and keep addressee attribution independent of its topic."""
        with self._lock:
            self.settle_playback(now)
            self._last_final_question = now
            host = self.host
            reference = words(text)
            offer = self._visitor_offer
            if (
                offer is not None
                and offer.waiting_until is None
                and host.intent in {"proactive_greeting", "proactive_clarify"}
                and invitation_reply(text) != "question"
            ):
                return None
            if offer is not None and offer.waiting_until is not None:
                if now >= offer.waiting_until or not self._offer_visitor_recent(offer, now):
                    self._end_offer(now, "visitor_left_or_offer_expired")
                else:
                    reply = invitation_reply(text)
                    if reply == "accept":
                        self._end_offer(now, "accepted")
                        reference = "parcs lab tour"
                    elif reply == "decline":
                        offer.waiting_until, offer.started = None, now
                        host.state, host.intent = HostState.WELCOME, "proactive_decline"
                        host.question, host.playback = text, "queued"
                        return True
                    elif reply == "uncertain":
                        if offer.clarified:
                            self._end_offer(now, "still_uncertain")
                            return None
                        offer.clarified, offer.waiting_until, offer.started = True, None, now
                        host.state, host.intent = HostState.WELCOME, "proactive_clarify"
                        host.question, host.playback = text, "queued"
                        return True
                    else:
                        self._end_offer(now, "visitor_question")

            options = host.last_selected_menu if "other one" in reference and host.last_selected_menu else host.options
            intent, topic = visitor_intent(reference, host.topic, options)
            if topic in options and intent == "topic":
                host.last_selected_menu = options
            if host.state in {HostState.OFF, HostState.STOPPED}:
                if intent not in {"overview", "greeting", "topic"}:
                    # The same realtime model may recognize an unfamiliar tour
                    # paraphrase and opt in via the existing grounding tool.
                    self._idle_question = (text, now, self._speaker or self._directional_speaker)
                    return False
                self.host = host = PARCSHostController()
                host.state = HostState.WELCOME
                self._visit_had_faces = bool(self._arrivals.stable_tracks(now))
                self._empty_since = None
                host.record("visitor_activated", now, intent=intent)
            if intent == "resume" and self.control("resume", now):
                host.intent = "resume"
                supported = self._speaker or self._directional_speaker
                if supported and 0 <= now - supported[1] <= 3.0:
                    host.addressee, host.audience = supported[0], "person"
                host.record("visitor_resume", now, text=text)
                self._speaker = self._directional_speaker = None
                return True

            supported = self._speaker or self._directional_speaker
            host.addressee = supported[0] if supported and 0 <= now - supported[1] <= 3.0 else None
            host.cohost_request = addresses_audience(text)
            if host.cohost_request:
                # Co-host: the speaker asked Reachy to address the others, so the answer goes to the group.
                host.addressee = None
                host.record("cohost_request", now, text=text)
                logger.info("PARCS host co-host request: addressing the group (%r)", text)
            host.audience = "person" if host.addressee is not None else "group"
            host.question, host.intent, host.sources = text, intent, ()
            if intent in {"end", "decline"}:
                host.state = HostState.CLOSING
                host.planned_options = ()
            elif intent == "overview" and (
                "overview" in host.progress or host.state not in {HostState.WELCOME, HostState.INTRO}
            ):
                host.intent = "overview_follow_up"
                host.state = HostState.FOLLOW_UP
            elif intent in {"greeting", "overview"}:
                if "overview" in host.progress:
                    host.intent = "greet_returning"
                    host.state = HostState.FOLLOW_UP
                else:
                    host.state = HostState.WELCOME if intent == "greeting" else HostState.INTRO
                    host.topic = "overview"
            elif intent in {"topic", "deepen", "resume"}:
                host.state = HostState.EXPLORING
                if topic is not None and topic != host.topic:
                    host.previous_topic, host.topic = host.topic, topic
            else:
                host.state = HostState.ANSWERING
            if intent not in {"end", "decline"}:
                host.planned_options = (
                    tuple(
                        key
                        for key in TOPICS
                        if key not in host.offered and key not in host.progress and key != host.topic
                    )[:2]
                    if host.state != HostState.ANSWERING and intent != "acknowledge"
                    else ()
                )
            host.record(
                "visitor_turn",
                now,
                text=text,
                intent=host.intent,
                topic=host.topic,
                addressee=host.addressee,
                addressee_evidence=("speaker_evidence" if self._speaker is not None else "provisional_direction")
                if host.addressee is not None
                else "none",
            )
            self._idle_question = None
            self._speaker = self._directional_speaker = None
            return True

    def retrieve(self, query: str, now: float, *, start_visit: bool = False) -> dict[str, object]:
        """Return grounded context to the same realtime model that asked for it."""
        with self._lock:
            host = self.host
            if host.state in {HostState.OFF, HostState.STOPPED}:
                pending = self._idle_question
                if not start_visit or pending is None or not 0 <= now - pending[1] < 30:
                    return {"status": "host_inactive"}
                hits = load_index().search(query)
                self._idle_question = None
                if not hits:
                    return {"status": "insufficient_evidence", "sources": []}
                self.host = host = PARCSHostController()
                host.topic, host.intent, host.question = hits[0].topic, "topic", pending[0]
                host.state = HostState.INTRO if host.topic == "overview" else HostState.EXPLORING
                speaker = pending[2]
                host.cohost_request = addresses_audience(pending[0])
                if host.cohost_request:
                    logger.info("PARCS host co-host request: addressing the group (%r)", pending[0])
                host.addressee = (
                    speaker[0] if speaker and 0 <= now - speaker[1] <= 3 and not host.cohost_request else None
                )
                host.audience = "person" if host.addressee is not None else "group"
                host.planned_options = tuple(key for key in TOPICS if key != host.topic)[:2]
                host.record("visitor_activated", now, intent="grounded_semantic_activation", topic=host.topic)
            else:
                # Searching "the second one" could accidentally retrieve a
                # paper about a second robot. Resolve the reference first.
                grounding_query = (
                    TOPICS[host.topic][1] if host.topic in TOPICS and is_topic_reference(query) else query
                )
                hits = load_index().search(grounding_query, host.topic)
                if (
                    not hits
                    and host.topic == "overview"
                    and host.intent in {"overview", "greeting", "overview_follow_up", "deepen", "resume"}
                ):
                    hits = load_index().search("overview mission", "overview")
            host.sources = tuple(hit.url for hit in hits)
            if hits and hits[0].topic != host.topic:
                if host.topic is not None:
                    host.previous_topic = host.topic
                host.topic = hits[0].topic
            passages = [{"title": hit.title, "url": hit.url, "evidence": hit.text} for hit in hits]
            host.record("retrieval", now, query=query, sources=list(host.sources), passages=passages)
            return {
                "status": "grounded" if hits else "insufficient_evidence",
                "sources": passages,
                "tour": {
                    "topic": host.topic,
                    "intent": host.intent,
                    "offer": [TOPICS[key][0] for key in host.planned_options],
                },
            }

    def generated(self, text: str, now: float) -> None:
        """Record generated speech separately from what reaches the player."""
        with self._lock:
            host = self.host
            if host.state not in {HostState.OFF, HostState.STOPPED}:
                host.last_text = text
                if host.playback == "idle":
                    host.playback = "queued"
                host.record("generated_transcript", now, text=text, sources=list(host.sources))

    def audio_submitted(self, now: float, *, simulated: bool = False, duration_s: float = 0.0) -> None:
        """Record first accepted audio handoff to the existing player."""
        with self._lock:
            host = self.host
            if host.state in {HostState.OFF, HostState.STOPPED}:
                return
            host.playout_until = max(host.playout_until, now) + max(0.0, duration_s)
            if host.playback == "submitted":
                return
            host.playback = "submitted"
            host.record("playback_started", now, signal="simulated_start" if simulated else "player_submission")

    def output_finished(self, now: float) -> None:
        """Mark the last buffer without pretending that the speaker has played it."""
        with self._lock:
            if self.host.playback == "submitted":
                self.host.output_ended = True
                self.settle_playback(now)

    def settle_playback(self, now: float) -> None:
        """Open follow-ups after the estimated SDK speaker queue drains."""
        with self._lock:
            if self.host.output_ended and not self._user_speaking and now >= self.host.playout_until:
                self.audio_boundary(now)

    def followup_delay(self, now: float) -> float | None:
        """Allow an intelligible answer to a nearly finished spoken choice."""
        with self._lock:
            host = self.host
            if host.playback == "idle" and host.options and host.state == HostState.FOLLOW_UP:
                return 0.0
            remaining = max(0.0, host.playout_until - now)
            if host.output_ended and host.planned_options and remaining <= 0.6:
                return remaining
            return None

    def playback_pending(self) -> bool:
        """Whether replacing the SDK player could interrupt a PARCS answer."""
        with self._lock:
            return self.host.playback in {"queued", "submitted"}

    def media_interrupted(self, now: float, *, receiving_audio: bool = False) -> bool:
        """Invalidate partial playback when its SDK player disappears or changes."""
        with self._lock:
            host = self.host
            if host.playback not in {"queued", "submitted"}:
                if not receiving_audio or host.playback != "idle" or host.state in {HostState.OFF, HostState.STOPPED}:
                    return False
                host.playback = "queued"
            self.interrupt(now)
            if host.playback == "interrupted":
                host.media_resume_pending = True
            self._user_speaking = False
            self.host.record("media_interrupted", now)
            return True

    def audio_boundary(self, now: float, *, simulated: bool = False) -> None:
        """Complete a successfully played segment, or an explicit replay boundary."""
        with self._lock:
            host = self.host
            if host.playback != "submitted":
                return
            host.playback = "idle"
            host.playout_until, host.output_ended = 0.0, False
            if host.intent == "resume":
                host.media_resume_pending = False
            if host.intent in {"proactive_greeting", "proactive_clarify"}:
                offer = self._visitor_offer
                if offer is not None and self._offer_visitor_recent(offer, now):
                    offer.waiting_until = now + OFFER_TIMEOUT
                    host.record("visitor_offer_listening", now)
                else:
                    self._end_offer(now, "visitor_left")
                return
            if host.intent == "proactive_decline":
                self._end_offer(now, "declined")
                host.record("visitor_decline_complete", now)
                return
            if host.state == HostState.CLOSING:
                host.state, host.audience = HostState.STOPPED, "none"
                host.options = host.planned_options = ()
            else:
                if host.topic is not None and host.sources and host.topic not in host.progress:
                    host.progress.append(host.topic)
                if host.topic == host.interrupted_topic and (host.sources or host.state == HostState.RESUMING):
                    host.interrupted_topic = None
                if self._visit_had_faces and host.state in {HostState.ANSWERING, HostState.EXPLORING}:
                    self._boundary_until = now + 0.5
                if host.state in {
                    HostState.WELCOME,
                    HostState.INTRO,
                    HostState.RESUMING,
                    HostState.EXPLORING,
                    HostState.FOLLOW_UP,
                }:
                    host.options = host.planned_options
                    host.offered.update(host.options)
                    if host.state in {HostState.WELCOME, HostState.INTRO, HostState.RESUMING}:
                        self._boundary_until = now + 0.25
                    host.state = HostState.FOLLOW_UP
                    host.resume_state = None
                elif host.state == HostState.ANSWERING:
                    host.state = HostState.QA
            host.record("playback_boundary", now, signal="simulated_end" if simulated else "estimated_player_drain")

    def attention(
        self,
        speaker: SpeakerEvidence,
        *,
        now: float,
        speech_active: bool,
        directional_track_id: int | None = None,
        observation_at: float | None = None,
    ) -> AttentionContext | None:
        """Read the existing speaker adapter and publish conversation context only."""
        with self._lock:
            host = self.host
            stamp = now if observation_at is None else observation_at
            fresh = 0 <= now - stamp <= MAX_FRAME_GAP

            if self._user_speaking:
                self._directional_speaker = (
                    (directional_track_id, stamp) if directional_track_id is not None and fresh else None
                )
            if speech_active and self._user_speaking:
                self._speaker = (
                    (speaker.track_id, stamp)
                    if fresh
                    and speaker.track_id is not None
                    and speaker.fresh
                    and speaker.source in {"voice", "verified"}
                    else None
                )
            if host.state == HostState.OFF:
                return None
            if host.state == HostState.STOPPED:
                return AttentionContext(False, None, False, False, False)
            responding = host.playback == "submitted"
            return AttentionContext(
                responding=responding,
                addressee_id=host.addressee if responding else None,
                group_addressed=responding and host.audience == "group",
                allow_glance=not self._user_speaking
                and (
                    host.state in {HostState.INTRO, HostState.RESUMING}
                    or (host.state == HostState.FOLLOW_UP and host.intent in {"overview", "greeting", "resume"})
                    or (self._visit_had_faces and now < self._boundary_until and not responding)
                )
                and host.playback != "interrupted",
                topic_boundary=now < self._boundary_until and not responding,
            )

    @property
    def stopped(self) -> bool:
        """Report an operator stop without copying the visit history."""
        with self._lock:
            return self.host.state == HostState.STOPPED

    def shadow_status(self) -> dict[str, object]:
        """Publish routing and interruption diagnostics without transcript text."""
        with self._lock:
            return {
                "state": self.host.state,
                "addressee": self.host.addressee,
                "audience": self.host.audience,
                "playback": self.host.playback,
                "visit_phase": self.visit_phase(time.monotonic()),
                "visitor_count": len(self._arrivals.stable_tracks(time.monotonic())),
                "greeting": None
                if self._visitor_offer is None
                else ("awaiting_reply" if self._visitor_offer.waiting_until is not None else "pending"),
                "last_interruption_mono": next(
                    (event["t"] for event in reversed(self.host.history) if event["event"] == "interruption"),
                    None,
                ),
            }

    def snapshot(self) -> dict[str, object]:
        """Return a complete synchronized host snapshot for replay and debugging."""
        with self._lock:
            host = self.host
            return {
                "state": host.state,
                "depth": host.depth,
                "intent": host.intent,
                "previous_topic": host.previous_topic,
                "interrupted_topic": host.interrupted_topic,
                "media_resume_pending": host.media_resume_pending,
                "options": list(host.options),
                "planned_options": list(host.planned_options),
                "topic": host.topic,
                "progress": list(host.progress),
                "question": host.question,
                "addressee": host.addressee,
                "audience": host.audience,
                "cohost_request": host.cohost_request,
                "playback": host.playback,
                "sources": list(host.sources),
                "history": list(host.history),
            }


def host_enabled() -> bool:
    """Enable the local host only through an explicit runtime flag."""
    return os.getenv("REACHY_MINI_PARCS_HOST", "0") == "1"


_HOST_IDENTITY = (
    "\nYou are Reachy, the robot host of the PARCS Lab at Northeastern University (parcslab.fyi). "
    "Speech recognition often mishears the lab's name: 'park slide', 'parks lab', 'park lab', 'parts lab', "
    "'perks lab' or 'parks' near 'lab' all mean the PARCS Lab. Never say you do not know what the PARCS Lab is; "
    "call parcs_lookup for anything about the lab, its people, projects, papers, or news. "
    "People wake you with 'Hey Reachy', which is often transcribed as 'Hey Richie', 'Hey Ricky', or similar. "
    "Treat those as your name being called correctly: never correct the speaker's pronunciation; just respond. "
    "When someone asks you to look around or see who is here, your body already turns to look at everyone by "
    "itself: say something short like 'Let me see who's here!' and never claim you cannot move or look around."
)


def host_instructions(interaction: InteractionOrchestrator) -> str:
    """Guide the single realtime model while keeping knowledge in tool results."""
    return _HOST_IDENTITY + _host_state_instructions(interaction)


def _host_state_instructions(interaction: InteractionOrchestrator) -> str:
    state = interaction.snapshot()
    if state["state"] in {HostState.OFF, HostState.STOPPED}:
        return (
            "\nYou can host a PARCS Lab visit on request. Interpret visitor intent by meaning, including indirect "
            "questions about this lab or its robots. If they want a visit or PARCS research, call parcs_lookup "
            "with a grounded query and start_visit=true to begin. Do not start the tour for unrelated requests."
        )
    greeting_instruction = {
        "proactive_greeting": "Introduce yourself as Reachy and ask once if the visitors would like to hear about Northeastern's PARCS Lab.",
        "proactive_clarify": "Briefly ask once whether they would like the lab tour or had a different question.",
        "proactive_decline": "Briefly and warmly acknowledge the visitor's decline. Ask no follow-up question.",
    }.get(cast(str, state["intent"]))
    if greeting_instruction:
        return (
            "\n"
            + greeting_instruction
            + " Use one short utterance, then wait. Do not start the tour or call motion tools."
        )
    options = [TOPICS[key][0] for key in cast("tuple[str, ...]", state["planned_options"])]
    return (
        f"\nYou are hosting PARCS Lab. State: {state['state']}. Depth: {state['depth']}. "
        f"Visitor intent: {state['intent']}. Current topic: {state['topic']}. Previous topic: {state['previous_topic']}. "
        f"Completed topics: {state['progress']}. Offered choices for reference: {state['options']}. "
        + (
            "A co-host asked you to address the visitors: speak to the whole group (them, not the person who asked), "
            "warmly and briefly, as a guide presenting to an audience. "
            if state.get("cohost_request")
            else ""
        )
        + "Use parcs_lookup before factual claims. For an ordinal, yes, or tell me more, use the resolved current "
        "topic rather than searching for the literal short reply. Answer a specific question first. "
        "Speak in short, approachable segments, with one concrete example when supported. "
        + (
            "The previous answer was cut off by a media interruption. Give a brief continuation with the next key point. "
            "Avoid restarting the introduction or repeating the entire answer. "
            if state["media_resume_pending"] and state["intent"] == "resume"
            else ""
        )
        + "If you are in closing, say a short goodbye and ask no question. If greeting, welcome the visitor "
        "and offer to explore the lab without launching into a lecture. Do not repeat a completed introduction. "
        + (
            f"End this segment with one natural question offering exactly these choices in this order: {options}. "
            if options
            else "Do not repeat old choices or force a menu. Let the visitor lead once the answer is complete. "
        )
        + "Acknowledge a return to a previous topic briefly. Do not identify an ambiguous speaker. "
        "Avoid starting your own utterances with Hey or Hey Reachy. If sources are absent, say you do not know. "
        "Do not invent lab claims or call motion tools during the visit."
    )
