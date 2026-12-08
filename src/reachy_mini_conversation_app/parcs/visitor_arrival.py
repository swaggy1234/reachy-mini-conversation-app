"""Debounce live face presence independently of any speaker attribution."""

from __future__ import annotations
import os
import math
from collections import deque
from dataclasses import dataclass


MAX_FRAME_GAP = 0.65
OFFER_TIMEOUT = 18.0
DISPATCH_TIMEOUT = 12.0


def seconds_from_env(name: str, default: float, minimum: float, maximum: float) -> float:
    """Return env var ``name`` as a float clamped to [minimum, maximum], or ``default`` if unset, invalid or non-finite."""
    try:
        value = float(os.getenv(name, str(default)))
    except ValueError:
        return default
    return min(maximum, max(minimum, value)) if math.isfinite(value) else default


@dataclass(eq=False)
class VisitorOffer:
    """One pending invitation to a group of arrived tracks and its dispatch/response status."""

    tracks: tuple[int, ...]
    started: float
    dispatched: bool = False
    clarified: bool = False
    waiting_until: float | None = None
    last_seen: float = 0.0


class VisitorArrival:
    """Require continuous, distinct fresh observations and remember invitations."""

    def __init__(self) -> None:
        """Read greeting enable, stability and cooldown settings from env and start with no observations."""
        self.enabled = os.getenv("REACHY_MINI_PARCS_PROACTIVE_GREETING", "1").strip().lower() not in {
            "0",
            "off",
            "false",
            "no",
        }
        self.stable_s = seconds_from_env("REACHY_MINI_PARCS_GREETING_STABLE_SECONDS", 1.5, 1.0, 5.0)
        self.cooldown_s = seconds_from_env("REACHY_MINI_PARCS_GREETING_COOLDOWN_SECONDS", 45.0, 0.0, 600.0)
        self.next_offer_at = 0.0
        self.last_frame = -math.inf
        self.present: dict[int, tuple[float, int | None]] = {}
        self.engaged_since: dict[int, float] = {}
        self.greeted_tracks: deque[int] = deque(maxlen=256)
        self.greeted_profiles: deque[int] = deque(maxlen=256)

    def clear(self, now: float) -> None:
        """Drop current presence; frames captured before ``now`` are then ignored."""
        self.present.clear()
        self.engaged_since.clear()
        self.last_frame = max(self.last_frame, now)

    def observe(
        self, captured_at: float, now: float, faces: dict[int, int | None], *, eligible: set[int] | None = None
    ) -> None:
        """Update presence from one fresh frame of ``faces`` (track to profile), resetting after a frame gap."""
        if captured_at <= self.last_frame or not 0 <= now - captured_at <= MAX_FRAME_GAP:
            return
        if captured_at - self.last_frame > MAX_FRAME_GAP:
            self.present.clear()
            self.engaged_since.clear()
        self.last_frame = captured_at
        self.present = {
            track: (self.present.get(track, (captured_at, profile))[0], profile) for track, profile in faces.items()
        }
        self.engaged_since = {
            track: self.engaged_since.get(track, captured_at)
            for track in faces
            if eligible is None or track in eligible
        }
        for track, profile in faces.items():
            if track in self.greeted_tracks and profile is not None and profile not in self.greeted_profiles:
                self.greeted_profiles.append(profile)

    def fresh(self, now: float) -> bool:
        """Return True if the last accepted frame is within ``MAX_FRAME_GAP`` of ``now``."""
        return 0 <= now - self.last_frame <= MAX_FRAME_GAP

    def stable_tracks(self, now: float) -> tuple[int, ...]:
        """Return tracks continuously present for at least ``stable_s`` (none if frames are stale)."""
        if not self.fresh(now):
            return ()
        return tuple(
            track for track, (first, _) in self.present.items() if self.last_frame - first + 1e-9 >= self.stable_s
        )

    def eligible(self, now: float) -> tuple[int, ...]:
        """Return stable, engaged, not-yet-greeted tracks when greeting is enabled and out of cooldown."""
        if not self.enabled or not self.fresh(now) or now < self.next_offer_at:
            return ()
        stable = []
        for track in self.stable_tracks(now):
            _, profile = self.present[track]
            since = self.engaged_since.get(track)
            if (
                since is not None
                and self.last_frame - since + 1e-9 >= self.stable_s
                and track not in self.greeted_tracks
                and profile not in self.greeted_profiles
            ):
                stable.append(track)
        return tuple(stable)

    def remember(self, tracks: tuple[int, ...], now: float) -> None:
        """Mark ``tracks`` (and their profiles) as greeted and start the cooldown."""
        for track in tracks:
            self.greeted_tracks.append(track)
            profile = self.present.get(track, (0.0, None))[1]
            if profile is not None and profile not in self.greeted_profiles:
                self.greeted_profiles.append(profile)
        self.next_offer_at = now + self.cooldown_s
