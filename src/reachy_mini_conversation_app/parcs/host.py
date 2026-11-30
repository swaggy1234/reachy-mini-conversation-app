"""Host state and the adapter from dialogue events to social attention inputs."""

from __future__ import annotations
import os
from enum import StrEnum
from threading import RLock
from collections import deque
from dataclasses import dataclass

from .knowledge import load_index
from reachy_mini_conversation_app.multiparty_attention import SpeakerEvidence


HOST_MOTION_TOOLS = frozenset(
    {"dance", "play_emotion", "move_head", "sweep_look", "go_to_sleep", "head_tracking", "address_people"}
)


class HostState(StrEnum):
    """Lifecycle of a lab visit."""

    OFF = "off"
    WELCOME = "welcome"
    INTRO = "introduction"
    QA = "open_qa"
    ANSWERING = "answering"
    INTERRUPTED = "interrupted"
    RESUMING = "resuming"
    CLOSING = "closing"
    STOPPED = "stopped"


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
        self.playback = "idle"
        self.history: deque[dict[str, object]] = deque(maxlen=80)
        self.sources: tuple[str, ...] = ()
        self.resume_state: HostState | None = None
        self.last_text = ""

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
        self._user_speaking = False
        self._boundary_until = 0.0

    def control(self, action: str, now: float) -> bool:
        """Apply an operator-approved presentation action."""
        with self._lock:
            host = self.host
            if action in {"short", "standard", "detailed"}:
                self.host = host = PARCSHostController()
                host.depth, host.state = action, HostState.WELCOME
                self._speaker, self._user_speaking = None, False
                self._boundary_until = now
            elif action == "stop":
                host.state, host.playback = HostState.STOPPED, "interrupted"
                host.addressee, host.audience = None, "none"
                host.resume_state = None
            elif host.state in {HostState.OFF, HostState.STOPPED}:
                return False
            elif action == "qa":
                host.state = HostState.QA
                host.addressee, host.audience = None, "group"
            elif action == "resume" and host.resume_state is not None:
                host.state = HostState.RESUMING
                host.addressee, host.audience = None, "group"
            elif action == "close":
                host.state = HostState.CLOSING
                host.addressee, host.audience = None, "group"
            else:
                return False
            if action != "stop":
                host.playback = "idle"
            self._boundary_until = now
            host.record("operator_control", now, action=action)
            return True

    def user_started(self, now: float) -> None:
        """Clear prior speaker evidence and interrupt outstanding host playback."""
        with self._lock:
            self._speaker, self._user_speaking = None, True
            self.interrupt(now)

    def interrupt(self, now: float) -> None:
        """Invalidate a partially played segment without counting its progress."""
        with self._lock:
            host = self.host
            if host.state in {HostState.OFF, HostState.STOPPED}:
                return
            self._boundary_until = now
            if host.state in {HostState.WELCOME, HostState.INTRO, HostState.RESUMING}:
                host.resume_state = host.state
            if host.playback in {"queued", "submitted"}:
                host.state, host.playback = HostState.INTERRUPTED, "interrupted"
                host.record("interruption", now)

    def user_finished(self) -> None:
        """End VAD activity without discarding evidence for the pending transcript."""
        with self._lock:
            self._user_speaking = False

    def question(self, text: str, now: float) -> None:
        """Associate a visitor turn only with recent, supported speech evidence."""
        with self._lock:
            host = self.host
            if host.state in {HostState.OFF, HostState.STOPPED}:
                return
            normalized = " ".join(text.casefold().strip(" .!?").split())
            if normalized in {"please continue", "resume the tour", "continue the tour"}:
                if self.control("resume", now):
                    host.record("visitor_resume", now, text=text)
                    self._speaker = None
                    return
            supported = self._speaker
            host.addressee = supported[0] if supported and 0 <= now - supported[1] <= 3.0 else None
            host.audience = "person" if host.addressee is not None else "group"
            host.question, host.state, host.sources = text, HostState.ANSWERING, ()
            host.record("visitor_turn", now, text=text, addressee=host.addressee)
            self._speaker = None

    def retrieve(self, query: str, now: float) -> dict[str, object]:
        """Return grounded context to the same realtime model that asked for it."""
        with self._lock:
            host = self.host
            if host.state in {HostState.OFF, HostState.STOPPED}:
                return {"status": "host_inactive"}
            hits = load_index().search(query, host.topic)
            host.sources = tuple(hit.url for hit in hits)
            if hits:
                host.topic = hits[0].topic
            passages = [{"title": hit.title, "url": hit.url, "evidence": hit.text} for hit in hits]
            host.record("retrieval", now, query=query, sources=list(host.sources), passages=passages)
            return {
                "status": "grounded" if hits else "insufficient_evidence",
                "sources": passages,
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

    def audio_submitted(self, now: float, *, simulated: bool = False) -> None:
        """Record first accepted audio handoff to the existing player."""
        with self._lock:
            host = self.host
            if host.state in {HostState.OFF, HostState.STOPPED} or host.playback == "submitted":
                return
            host.playback = "submitted"
            host.record("playback_started", now, signal="simulated_start" if simulated else "player_submission")

    def audio_boundary(self, now: float, *, simulated: bool = False) -> None:
        """Complete a segment at an ordered player submission boundary."""
        with self._lock:
            host = self.host
            if host.playback != "submitted":
                return
            host.playback = "idle"
            if host.state in {HostState.WELCOME, HostState.INTRO, HostState.RESUMING}:
                if host.topic is not None and host.topic not in host.progress:
                    host.progress.append(host.topic)
                host.state = HostState.INTRO
                host.resume_state = None
                self._boundary_until = now + 0.25
            elif host.state == HostState.ANSWERING:
                host.state = HostState.QA
            elif host.state == HostState.CLOSING:
                host.state, host.audience = HostState.STOPPED, "none"
            host.record("playback_boundary", now, signal="simulated_end" if simulated else "last_buffer_submitted")

    def attention(self, speaker: SpeakerEvidence, *, now: float, speech_active: bool) -> AttentionContext | None:
        """Read the existing speaker adapter and publish conversation context only."""
        with self._lock:
            host = self.host
            if host.state == HostState.OFF:
                return None
            if host.state == HostState.STOPPED:
                return AttentionContext(False, None, False, False, False)
            if speech_active and self._user_speaking:
                self._speaker = (
                    (speaker.track_id, now)
                    if speaker.track_id is not None and speaker.fresh and speaker.source in {"voice", "verified"}
                    else None
                )
            responding = host.playback == "submitted"
            return AttentionContext(
                responding=responding,
                addressee_id=host.addressee if responding else None,
                group_addressed=responding and host.audience == "group",
                allow_glance=not self._user_speaking
                and host.state in {HostState.INTRO, HostState.RESUMING}
                and host.playback != "interrupted",
                topic_boundary=now < self._boundary_until and not responding,
            )

    @property
    def stopped(self) -> bool:
        """Report an operator stop without copying the visit history."""
        with self._lock:
            return self.host.state == HostState.STOPPED

    def snapshot(self) -> dict[str, object]:
        """Return a complete synchronized host snapshot for replay and debugging."""
        with self._lock:
            host = self.host
            return {
                "state": host.state,
                "depth": host.depth,
                "topic": host.topic,
                "progress": list(host.progress),
                "question": host.question,
                "addressee": host.addressee,
                "audience": host.audience,
                "playback": host.playback,
                "sources": list(host.sources),
                "history": list(host.history),
            }


def host_enabled() -> bool:
    """Enable the local host only through an explicit runtime flag."""
    return os.getenv("REACHY_MINI_PARCS_HOST", "0") == "1"


def host_instructions(interaction: InteractionOrchestrator) -> str:
    """Guide the single realtime model while keeping knowledge in tool results."""
    state = interaction.snapshot()
    if state["state"] in {HostState.OFF, HostState.STOPPED}:
        return "\nPARCS hosting is inactive. Wait for the operator to start it."
    return (
        f"\nYou are hosting PARCS Lab. Visit state: {state['state']}; depth: {state['depth']}; "
        f"completed topics: {state['progress']}. Use parcs_lookup before factual lab claims. "
        "Speak conversationally, in short sections with room for questions. A short introduction is one overview; "
        "standard adds one example; detailed can cover several projects after checking interest. "
        "If interrupted, answer the new question first. Resume only when asked or when the operator resumes. "
        "If sources are absent or don't support the answer, say you don't know and offer the official lab site. "
        "Never invent funding, donation terms, results, or names. Do not call motion tools during the visit."
    )
