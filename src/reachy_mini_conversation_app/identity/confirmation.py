"""Conversational confirmation workflow (one unidentified person at a time).

Gaze / addressee / speaker remain GroupAttention concerns. This module only
queues identity prompts and records yes/no/clarify outcomes for IdentityManager.
Spoken names are not bound to faces unless speaker attribution is reliable.
"""

from __future__ import annotations
import time
import logging
import threading
from enum import Enum
from collections import deque
from dataclasses import dataclass

from reachy_mini_conversation_app.identity.types import ConfirmationRequest


logger = logging.getLogger(__name__)


class ConfirmationOutcome(str, Enum):
    """Answer to a spoken identity confirmation prompt."""

    YES = "yes"
    NO = "no"
    CLARIFY = "clarify"
    TIMEOUT = "timeout"
    CANCELLED = "cancelled"


@dataclass(frozen=True)
class ConfirmationResult:
    """Outcome of one confirmation prompt for a track and candidate profile."""

    track_id: int
    appearance_generation: int
    candidate_profile_id: int
    candidate_name: str
    outcome: ConfirmationOutcome
    spoken_name: str | None = None
    speaker_attribution_reliable: bool = False


class ConfirmationQueue:
    """Bounded FIFO of pending confirmations / name asks.

    Mutable state owned exclusively under ``_lock``. Max one active prompt.
    """

    MAX_PENDING = 16

    def __init__(self) -> None:
        """Start with no pending or active prompt; an active prompt expires after 45 s."""
        self._lock = threading.RLock()
        self._pending: deque[ConfirmationRequest] = deque()
        self._active: ConfirmationRequest | None = None
        self._active_since: float | None = None
        self._prompt_ttl_s = 45.0

    def enqueue_recognize(self, request: ConfirmationRequest) -> bool:
        """Queue 'I think I recognize you…'. Dedupes same track+generation+name."""
        with self._lock:
            if self._active is not None and self._same(self._active, request):
                return False
            for item in self._pending:
                if self._same(item, request):
                    return False
            if len(self._pending) >= self.MAX_PENDING:
                logger.warning("confirmation queue full; dropping track=%s", request.track_id)
                return False
            self._pending.append(request)
            logger.info(
                "Queued recognition confirm for track=%s name=%s",
                request.track_id,
                request.candidate_name,
            )
            return True

    def enqueue_unknown(self, track_id: int, appearance_generation: int) -> bool:
        """Queue 'Hi! What's your name?' for an unknown track."""
        req = ConfirmationRequest(
            track_id=track_id,
            appearance_generation=appearance_generation,
            candidate_name="",
            candidate_profile_id=-1,
            similarity=0.0,
            prompt="Hi! What's your name?",
        )
        with self._lock:
            if self._active is not None and self._active.track_id == track_id:
                return False
            for item in self._pending:
                if item.track_id == track_id and item.candidate_profile_id < 0:
                    return False
            if len(self._pending) >= self.MAX_PENDING:
                return False
            self._pending.append(req)
            return True

    def poll_active(self) -> ConfirmationRequest | None:
        """Promote next pending to active if idle; expire stale active prompts."""
        with self._lock:
            now = time.monotonic()
            if self._active is not None and self._active_since is not None:
                if now - self._active_since > self._prompt_ttl_s:
                    logger.info("Confirmation timed out track=%s", self._active.track_id)
                    self._active = None
                    self._active_since = None
            if self._active is None and self._pending:
                self._active = self._pending.popleft()
                self._active_since = now
            return self._active

    def active(self) -> ConfirmationRequest | None:
        """Return the prompt currently being asked, or None."""
        with self._lock:
            return self._active

    def cancel_track(self, track_id: int) -> None:
        """Drop every pending and active prompt for track_id."""
        with self._lock:
            self._pending = deque(i for i in self._pending if i.track_id != track_id)
            if self._active is not None and self._active.track_id == track_id:
                self._active = None
                self._active_since = None

    def complete_active(self, outcome: ConfirmationOutcome) -> ConfirmationResult | None:
        """Close the active prompt with outcome and return its result, or None if none is active."""
        with self._lock:
            if self._active is None:
                return None
            active = self._active
            self._active = None
            self._active_since = None
            return ConfirmationResult(
                track_id=active.track_id,
                appearance_generation=active.appearance_generation,
                candidate_profile_id=active.candidate_profile_id,
                candidate_name=active.candidate_name,
                outcome=outcome,
            )

    def snapshot(self) -> dict[str, object]:
        """Return the active prompt (track, name, text) and the pending count."""
        with self._lock:
            return {
                "active": None
                if self._active is None
                else {
                    "track_id": self._active.track_id,
                    "name": self._active.candidate_name,
                    "prompt": self._active.prompt,
                },
                "pending": len(self._pending),
            }

    @staticmethod
    def _same(a: ConfirmationRequest, b: ConfirmationRequest) -> bool:
        return (
            a.track_id == b.track_id
            and a.appearance_generation == b.appearance_generation
            and a.candidate_profile_id == b.candidate_profile_id
        )

    @staticmethod
    def recognize_prompt(name: str) -> str:
        """Return the spoken question asking whether the person is name."""
        return f"I think I recognize you. Are you {name}?"
