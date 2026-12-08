"""Read-only identity decision observability for the localhost dashboard.

Does not change recognition thresholds, enrollment, or motor behavior. Events are
emitted from existing decision sites; the dashboard only labels evidence already
produced by the tracker (UNKNOWN / CANDIDATE / CONFIRMED).
"""

from __future__ import annotations
import os
import time
import secrets
import threading
from typing import Any, Literal
from collections import deque
from dataclasses import field, asdict, dataclass


IdentityLabel = Literal["UNKNOWN", "CANDIDATE", "CONFIRMED"]

_MAX_EVENTS = 500
_MAX_SPEAKER_EVENTS = 200


@dataclass(frozen=True)
class IdentityEvent:
    """One actual decision or observation, in arrival order."""

    seq: int
    wall_time: float
    mono_time: float
    kind: str
    reason: str
    track_id: int | None = None
    profile_id: int | None = None
    display_name: str | None = None
    frame_id: int | None = None
    turn_id: str | None = None
    similarity: float | None = None
    votes: int | None = None
    detail: dict[str, Any] = field(default_factory=dict)

    def public_dict(self) -> dict[str, Any]:
        """Return the event as a dict without embeddings, crops, audio or transcripts, and a capped name."""
        payload = asdict(self)
        # Never expose embeddings, crops, audio, or full transcripts.
        detail = dict(payload.get("detail") or {})
        for key in list(detail):
            if key in {"embedding", "crop", "audio", "transcript", "vector"}:
                detail.pop(key, None)
        payload["detail"] = detail
        if payload.get("display_name"):
            # Keep name as text; UI must escape. Truncate runaway strings.
            payload["display_name"] = str(payload["display_name"])[:80]
        return payload


@dataclass(frozen=True)
class TrackSnapshot:
    """One visible or recently coasting face track for the dashboard."""

    track_id: int
    bounding_box: tuple[int, int, int, int]
    center: tuple[float, float]
    visible: bool
    state: str
    label: IdentityLabel
    profile_id: int | None
    display_name: str | None
    similarity: float | None
    votes: int
    vote_name: str | None
    appearance_generation: int
    identity_seen_at: float
    markers: str


@dataclass
class CameraHealth:
    """Camera / detector health distinct from an empty scene."""

    status: str  # live | stale | gap | disconnected | detector_error | empty_scene
    frame_id: int = 0
    captured_at: float = 0.0
    camera_age_s: float = 0.0
    detection_frame_id: int = 0
    detection_age_s: float = 0.0
    width: int = 0
    height: int = 0
    visible_faces: int = 0
    detector: str = "yolo"
    identity_error: str | None = None
    note: str = ""


class IdentityObservatory:
    """Thread-safe bounded buffers and latest track/attention snapshots."""

    def __init__(self, *, max_events: int = _MAX_EVENTS) -> None:
        """Start an empty observatory with bounded event logs and a dashboard bootstrap token."""
        self._lock = threading.Lock()
        self._seq = 0
        self._events: deque[IdentityEvent] = deque(maxlen=max_events)
        self._speaker_events: deque[IdentityEvent] = deque(maxlen=_MAX_SPEAKER_EVENTS)
        self._tracks: tuple[TrackSnapshot, ...] = ()
        self._attention: dict[str, Any] = {
            "state": "IDLE",
            "speaker_id": None,
            "addressee_id": None,
            "gaze_target_id": None,
            "reason": "",
            "speaker_attribution": "unavailable",
        }
        self._camera = CameraHealth(status="disconnected", note="No robot camera frames yet")
        self._session_token = os.environ.get("REACHY_MINI_DASHBOARD_TOKEN", "").strip() or secrets.token_urlsafe(24)
        self._sessions: set[str] = set()
        self._started_at = time.time()

    @property
    def session_token(self) -> str:
        """Return the dashboard bootstrap token (from REACHY_MINI_DASHBOARD_TOKEN or generated)."""
        return self._session_token

    def login(self, token: str) -> str | None:
        """Validate the bootstrap token; return a session id or None."""
        if not token or not secrets.compare_digest(token, self._session_token):
            return None
        return self.open_session()

    def open_session(self) -> str:
        """Create a session cookie value (localhost dashboard uses this with no password)."""
        session = secrets.token_urlsafe(24)
        with self._lock:
            self._sessions.add(session)
        return session

    def logout(self, session: str | None) -> None:
        """End session if it is open."""
        if not session:
            return
        with self._lock:
            self._sessions.discard(session)

    def authorized(self, session: str | None) -> bool:
        """Return whether session is an open dashboard session."""
        if not session:
            return False
        with self._lock:
            return session in self._sessions

    def emit(
        self,
        kind: str,
        reason: str,
        *,
        track_id: int | None = None,
        profile_id: int | None = None,
        display_name: str | None = None,
        frame_id: int | None = None,
        turn_id: str | None = None,
        similarity: float | None = None,
        votes: int | None = None,
        detail: dict[str, Any] | None = None,
        speaker: bool = False,
    ) -> IdentityEvent:
        """Record a numbered identity event; speaker and speech events also go to the speaker log."""
        with self._lock:
            self._seq += 1
            event = IdentityEvent(
                seq=self._seq,
                wall_time=time.time(),
                mono_time=time.monotonic(),
                kind=kind,
                reason=reason,
                track_id=track_id,
                profile_id=profile_id,
                display_name=display_name,
                frame_id=frame_id,
                turn_id=turn_id,
                similarity=similarity,
                votes=votes,
                detail=dict(detail or {}),
            )
            self._events.append(event)
            if speaker or kind.startswith("speaker_") or kind.startswith("speech_"):
                self._speaker_events.append(event)
            return event

    def set_tracks(self, tracks: list[TrackSnapshot]) -> None:
        """Replace the published track snapshots."""
        with self._lock:
            self._tracks = tuple(tracks)

    def set_attention(self, snapshot: dict[str, Any]) -> None:
        """Replace the published attention state with a copy of snapshot."""
        with self._lock:
            self._attention = dict(snapshot)

    def set_camera(self, health: CameraHealth) -> None:
        """Replace the published camera health."""
        with self._lock:
            self._camera = health

    def events_since(self, after_seq: int = 0, *, limit: int = 100) -> list[dict[str, Any]]:
        """Return public events newer than after_seq, at most the last limit."""
        with self._lock:
            items = [event for event in self._events if event.seq > after_seq]
        return [event.public_dict() for event in items[-limit:]]

    def speaker_events_since(self, after_seq: int = 0, *, limit: int = 100) -> list[dict[str, Any]]:
        """Return public speaker events newer than after_seq, at most the last limit."""
        with self._lock:
            items = [event for event in self._speaker_events if event.seq > after_seq]
        return [event.public_dict() for event in items[-limit:]]

    def tracks_payload(self) -> dict[str, Any]:
        """Return tracks, attention and camera health with notes for the dashboard."""
        with self._lock:
            tracks = [asdict(track) for track in self._tracks]
            attention = dict(self._attention)
            camera = asdict(self._camera)
        return {
            "tracks": tracks,
            "attention": attention,
            "camera": camera,
            "score_note": "similarity is cosine heuristic, not calibrated confidence",
            "empty_db_note": (
                "No persistent profile is created merely because a face is visible. "
                "Tracks stay UNKNOWN until explicit enrollment / confirmed recognition."
            ),
        }

    def diagnostics(self) -> dict[str, Any]:
        """Return observatory uptime, counters, camera and attention state."""
        with self._lock:
            return {
                "uptime_s": time.time() - self._started_at,
                "event_count": len(self._events),
                "speaker_event_count": len(self._speaker_events),
                "last_seq": self._seq,
                "camera": asdict(self._camera),
                "attention": dict(self._attention),
                "track_count": len(self._tracks),
                "auth": "session_cookie",
                "localhost_only": True,
            }


_ACTIVE: IdentityObservatory | None = None
_ACTIVE_LOCK = threading.Lock()


def get_observatory() -> IdentityObservatory:
    """Return the process-wide observatory, creating it on first use."""
    global _ACTIVE
    with _ACTIVE_LOCK:
        if _ACTIVE is None:
            _ACTIVE = IdentityObservatory()
        return _ACTIVE


def reset_observatory_for_tests() -> IdentityObservatory:
    """Replace the singleton (tests only)."""
    global _ACTIVE
    with _ACTIVE_LOCK:
        _ACTIVE = IdentityObservatory()
        return _ACTIVE


def label_from_evidence(
    *,
    identity_name: str | None,
    identity_id: int | None,
    vote_name: str | None,
    votes: int,
    match_votes_required: int,
) -> IdentityLabel:
    """Map existing tracker evidence to dashboard labels without changing decisions."""
    if identity_name and identity_id is not None:
        return "CONFIRMED"
    if vote_name and votes > 0 and votes < match_votes_required:
        return "CANDIDATE"
    if vote_name and votes >= match_votes_required and identity_name is None:
        # Votes met but sticky conflict / keep-label path blocked assignment.
        return "CANDIDATE"
    return "UNKNOWN"
