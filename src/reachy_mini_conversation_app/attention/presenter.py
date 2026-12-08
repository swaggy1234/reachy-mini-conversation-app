"""Presenting to an audience the robot may have turned away from (co-host mode).

Faces seen recently are remembered by world bearing, so after Reachy turns to a co-host it can still look
back toward where the audience was. While the host speaks to the group, the gaze rests on each audience
cluster in turn with short looks back at the co-host; when the address ends, it returns to the co-host.
Planning only: MovementManager executes the bearings through the existing face-tracking controller.
"""

from __future__ import annotations
import math
from dataclasses import field, dataclass


def _circular_mean(angles: list[float]) -> float:
    return math.atan2(sum(math.sin(a) for a in angles), sum(math.cos(a) for a in angles))


def _gap(a: float, b: float) -> float:
    return abs(math.remainder(a - b, math.tau))


@dataclass
class PresenterSweep:
    """Remember audience bearings and plan presenting looks."""

    memory_s: float = 120.0  # Faces seen within this time count as the audience.
    audience_dwell_s: float = 3.5
    partner_dwell_s: float = 1.5
    cluster_rad: float = math.radians(12)  # Faces closer than this are looked at together.
    partner_exclusion_rad: float = math.radians(15)  # Faces this close to the co-host are not "the audience".
    hold_s: float = 2.5  # Pauses between spoken segments do not end the presentation.
    return_s: float = 3.0  # After the address, look back at the co-host this long.
    _seen: dict[int, tuple[float, float]] = field(default_factory=dict)  # track -> (world bearing, seen_at)
    _partner: int | None = None
    _partner_bearing: float | None = None
    _active_since: float | None = None
    _last_presenting: float = float("-inf")

    def observe(self, bearings: dict[int, float], now: float) -> None:
        """Record the world bearing of every face in a fresh detection frame."""
        for track, bearing in bearings.items():
            if math.isfinite(bearing):
                self._seen[track] = (bearing, now)
        self._seen = {track: entry for track, entry in self._seen.items() if now - entry[1] <= self.memory_s}
        if self._partner in bearings:
            self._partner_bearing = bearings[self._partner]

    def audience(self, now: float) -> list[float]:
        """Bearings of remembered audience clusters (excluding the co-host), ordered by bearing."""
        points = sorted(
            bearing
            for track, (bearing, seen) in self._seen.items()
            if track != self._partner
            and now - seen <= self.memory_s
            and (self._partner_bearing is None or _gap(bearing, self._partner_bearing) >= self.partner_exclusion_rad)
        )
        clusters: list[list[float]] = []
        for bearing in points:
            if clusters and _gap(bearing, clusters[-1][-1]) < self.cluster_rad:
                clusters[-1].append(bearing)
            else:
                clusters.append([bearing])
        return [_circular_mean(cluster) for cluster in clusters]

    def target(self, now: float, *, presenting: bool, partner: int | None) -> tuple[int, float] | None:
        """Return (target id, world bearing) to look at now, or None to leave the gaze to face tracking.

        Audience clusters get negative ids (they may be out of view); the co-host keeps its track id.
        """
        if presenting:
            self._last_presenting = now
            if self._active_since is None:
                self._active_since = now
                self._partner = partner
                entry = self._seen.get(partner) if partner is not None else None
                self._partner_bearing = entry[0] if entry is not None else None
        active = self._active_since is not None and now - self._last_presenting <= self.hold_s
        if not active:
            if self._active_since is not None and now - self._last_presenting <= self.hold_s + self.return_s:
                if self._partner is not None and self._partner_bearing is not None:
                    return self._partner, self._partner_bearing  # Back to the co-host after the address.
            self._active_since = None
            return None
        clusters = self.audience(now)
        if not clusters:
            return None
        partner_known = self._partner is not None and self._partner_bearing is not None
        cycle = self.audience_dwell_s + (self.partner_dwell_s if partner_known else 0.0)
        elapsed = now - self._active_since  # type: ignore[operator]  # safe: `active` above implies _active_since is not None
        index = int(elapsed // cycle) % len(clusters)
        if partner_known and elapsed % cycle >= self.audience_dwell_s:
            assert self._partner is not None and self._partner_bearing is not None
            return self._partner, self._partner_bearing
        return -(100 + index), clusters[index]
