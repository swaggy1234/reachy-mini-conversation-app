"""Globally exclusive identity assignments (one profile → one physical track).

IdentityManager is the sole mutator. Workers and the dashboard must not claim
names independently.
"""

from __future__ import annotations
import logging
import threading
from dataclasses import dataclass


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ClaimResult:
    """Outcome of an exclusive claim attempt."""

    ok: bool
    owner_track_id: int | None
    reason: str


class IdentityRegistry:
    """Thread-safe map of profile_id → owning track_id."""

    def __init__(self) -> None:
        """Start with no profile claimed by any track."""
        self._lock = threading.RLock()
        self._owner: dict[int, int] = {}  # profile_id → track_id
        self._track_profiles: dict[int, set[int]] = {}  # track_id → profile_ids

    def owner(self, profile_id: int) -> int | None:
        """Return the track that owns profile_id, or None."""
        with self._lock:
            return self._owner.get(profile_id)

    def profiles_for_track(self, track_id: int) -> frozenset[int]:
        """Return the profiles currently claimed by track_id."""
        with self._lock:
            return frozenset(self._track_profiles.get(track_id, ()))

    def claim(self, profile_id: int, track_id: int) -> ClaimResult:
        """Reserve profile for track. Same track may re-claim; others fail."""
        with self._lock:
            current = self._owner.get(profile_id)
            if current is not None and current != track_id:
                return ClaimResult(
                    ok=False,
                    owner_track_id=current,
                    reason=f"profile {profile_id} owned by track {current}",
                )
            self._owner[profile_id] = track_id
            self._track_profiles.setdefault(track_id, set()).add(profile_id)
            logger.debug("registry.claim profile=%s track=%s", profile_id, track_id)
            return ClaimResult(ok=True, owner_track_id=track_id, reason="claimed")

    def release(self, profile_id: int, track_id: int | None = None) -> bool:
        """Release profile if owned by track (or any owner when track_id is None)."""
        with self._lock:
            current = self._owner.get(profile_id)
            if current is None:
                return False
            if track_id is not None and current != track_id:
                return False
            del self._owner[profile_id]
            owned = self._track_profiles.get(current)
            if owned is not None:
                owned.discard(profile_id)
                if not owned:
                    del self._track_profiles[current]
            logger.debug("registry.release profile=%s was_track=%s", profile_id, current)
            return True

    def release_track(self, track_id: int) -> list[int]:
        """Release all profiles held by a track. Returns released profile ids."""
        with self._lock:
            owned = list(self._track_profiles.pop(track_id, ()))
            for pid in owned:
                if self._owner.get(pid) == track_id:
                    del self._owner[pid]
            if owned:
                logger.debug("registry.release_track track=%s profiles=%s", track_id, owned)
            return owned

    def snapshot(self) -> dict[int, int]:
        """Immutable copy of profile_id → track_id."""
        with self._lock:
            return dict(self._owner)
