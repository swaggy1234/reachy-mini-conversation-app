"""Frame a small group: centre everyone when they fit in view, otherwise look back and forth.

Operator request (2026-12-06): with two or more people the gaze should sit on the middle of the group, not on
one face. When the group is too wide for the camera, the gaze alternates between people (or clusters of
people) with a few seconds on each. Planning only: MovementManager executes the aims through the existing
face-tracking controller and limits.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


def _circular_mean(angles: list[float]) -> float:
    return math.atan2(sum(math.sin(a) for a in angles), sum(math.cos(a) for a in angles))


@dataclass(frozen=True)
class FramingAim:
    """One planned look: pixels for a group in view, or a world bearing for a remembered person."""

    kind: str  # "center_pixels" | "center_world" | "alternate" | "speaker"
    target: int
    pixel: tuple[float, float] | None = None
    world_yaw: float | None = None


@dataclass
class GroupFraming:
    """Plan group-centred and back-and-forth looks from face pixels and remembered world bearings."""

    fit_rad: float = math.radians(50)  # Camera sees ~87°; leave room for the faces themselves.
    fit_frac: float = 0.70  # Faces whose centres span at most this much of the frame width are framed together.
    memory_s: float = 30.0  # People seen this recently still belong to the group (covers a full back-and-forth).
    survey_memory_s: float = 90.0  # People found by a "look who's here" survey are remembered this long.
    dwell_s: float = 3.5  # Rest on each person this long before gliding to the next.
    glide_rad_s: float = math.radians(12)  # Operator request: a slow look across, not a snap.
    speaker_rad: float = math.radians(25)  # A heard voice within this of a remembered person is that person.
    cluster_rad: float = math.radians(12)
    # Operator request (2026-12-06): hold the person who spoke while the robot answers them and a little after,
    # instead of drifting back to the group the moment they pause.
    hold_s: float = 5.0
    _hold: tuple[int, float | None, float] | None = None  # (track, world bearing, until)
    _seen: dict[int, tuple[float, float]] = field(default_factory=dict)  # track -> (world bearing, seen_at)
    _keep: dict[int, float] = field(default_factory=dict)  # track -> remembered until
    _alternating_since: float | None = None
    _index: int = 0
    _glide: float | None = None
    _glide_at: float | None = None
    _arrived_at: float | None = None

    def observe(self, bearings: dict[int, float], now: float, *, surveying: bool = False) -> None:
        """Record world bearings of faces in a fresh detection frame."""
        for track, bearing in bearings.items():
            if math.isfinite(bearing):
                self._seen[track] = (bearing, now)
                keep = now + (self.survey_memory_s if surveying else self.memory_s)
                self._keep[track] = max(self._keep.get(track, keep), keep)
        self._keep = {track: until for track, until in self._keep.items() if now <= until}
        self._seen = {track: entry for track, entry in self._seen.items() if track in self._keep}

    def people(self, now: float) -> int:
        """How many separate people (clusters) are remembered."""
        return len(self._clusters(now))

    def forget(self) -> None:
        self._seen.clear()
        self._keep.clear()
        self._stop_alternating()

    def _stop_alternating(self) -> None:
        self._alternating_since = self._glide = self._glide_at = self._arrived_at = None

    def _glide_to(self, bearing: float, now: float, rate: float) -> float:
        """Advance the commanded bearing toward ``bearing`` at ``rate`` and return it."""
        if self._glide is None or self._glide_at is None:
            self._glide = bearing
        else:
            error = math.remainder(bearing - self._glide, math.tau)
            step = rate * max(0.0, now - self._glide_at)
            self._glide = math.remainder(self._glide + max(-step, min(step, error)), math.tau)
        self._glide_at = now
        return self._glide

    def _speaker_hold(
        self,
        fresh_faces: dict[int, tuple[int, float, float]],
        now: float,
        speaker: int | None,
        speech_yaw: float | None,
        responding: bool,
    ) -> FramingAim | None:
        """Look at whoever is talking, through the robot's reply, and ``hold_s`` after both stop."""
        talker: tuple[int, float | None] | None = None
        if speaker is not None and speaker in fresh_faces:
            talker = (speaker, self._seen[speaker][0] if speaker in self._seen else None)
        elif speech_yaw is not None and math.isfinite(speech_yaw):
            clusters = self._clusters(now)
            if clusters:
                gap, index = min(
                    (abs(math.remainder(bearing - speech_yaw, math.tau)), i) for i, (_, bearing) in enumerate(clusters)
                )
                if gap <= self.speaker_rad:
                    talker = clusters[index]
        if talker is not None:
            self._hold = (talker[0], talker[1], now + self.hold_s)
        elif self._hold is not None and responding:
            self._hold = (self._hold[0], self._hold[1], now + self.hold_s)  # Answering them: keep looking.
        if self._hold is None or now > self._hold[2]:
            if self._hold is not None:
                self._hold = None
                self._glide = None  # Resume the group from where the gaze is now.
            return None
        track, bearing, _ = self._hold
        self._stop_alternating()
        if track in fresh_faces:
            return FramingAim("speaker", track)  # In view: track the face itself.
        if bearing is not None:
            return FramingAim("speaker", track, world_yaw=bearing)
        return None

    def _clusters(self, now: float) -> list[tuple[int, float]]:
        """(representative track, bearing) of each remembered cluster, ordered by bearing."""
        points = sorted(
            (bearing, track) for track, (bearing, _) in self._seen.items() if now <= self._keep.get(track, now)
        )
        groups: list[list[tuple[float, int]]] = []
        for point in points:
            if groups and abs(math.remainder(point[0] - groups[-1][-1][0], math.tau)) < self.cluster_rad:
                groups[-1].append(point)
            else:
                groups.append([point])
        return [(min(track for _, track in group), _circular_mean([b for b, _ in group])) for group in groups]

    def plan(
        self,
        fresh_faces: dict[int, tuple[int, float, float]],
        frame_width: int,
        now: float,
        *,
        speaker: int | None = None,
        speech_yaw: float | None = None,
        responding: bool = False,
    ) -> FramingAim | None:
        """Return the group look for now, or None to leave the gaze to single-person tracking."""
        held = self._speaker_hold(fresh_faces, now, speaker, speech_yaw, responding)
        if held is not None:
            return held
        if len(fresh_faces) >= 2:
            xs = [face[1] for face in fresh_faces.values()]
            ys = [face[2] for face in fresh_faces.values()]
            if max(xs) - min(xs) <= self.fit_frac * frame_width:
                self._stop_alternating()
                target = speaker if speaker in fresh_faces else min(fresh_faces)
                return FramingAim(
                    "center_pixels", target, pixel=((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2),
                )
        clusters = self._clusters(now)
        if len(clusters) < 2:
            self._stop_alternating()
            return None
        bearings = [bearing for _, bearing in clusters]
        center = _circular_mean(bearings)
        span = max(abs(math.remainder(b - center, math.tau)) for b in bearings) * 2
        if span <= self.fit_rad:
            # Everyone fits, but not all are in view right now (e.g. one at the frame edge): centre by bearing.
            self._stop_alternating()
            return FramingAim("center_world", -200, world_yaw=center)
        # Too wide to frame together and nobody talking: look slowly back and forth.
        if self._alternating_since is None:
            self._alternating_since = now
            # Start from the person seen most recently (normally the one in view).
            latest = max(clusters, key=lambda c: self._seen.get(c[0], (0.0, 0.0))[1])
            self._index = clusters.index(latest)
        self._index %= len(clusters)
        track, bearing = clusters[self._index]
        yaw = self._glide_to(bearing, now, self.glide_rad_s)
        if abs(math.remainder(bearing - yaw, math.tau)) < math.radians(1):
            self._arrived_at = self._arrived_at if self._arrived_at is not None else now
            if now - self._arrived_at >= self.dwell_s:
                self._index, self._arrived_at = (self._index + 1) % len(clusters), None
        return FramingAim("alternate", track, world_yaw=yaw)


@dataclass
class SurveySweep:
    """'Hey Reachy, look who's here': pan slowly across everything body and head can face, then stop.

    The near extreme first, then across to the far one. The faces seen on the way are remembered by
    GroupFraming, which then chooses individual tracking, a centred group, or a slow back-and-forth.
    """

    reach_rad: float
    rate_rad_s: float = math.radians(15)
    _legs: list[float] = field(default_factory=list)
    _yaw: float | None = None
    _at: float | None = None

    @property
    def active(self) -> bool:
        return bool(self._legs)

    def start(self, current_yaw: float, now: float) -> None:
        first = math.copysign(self.reach_rad, current_yaw if current_yaw else 1.0)
        self._legs, self._yaw, self._at = [first, -first], current_yaw, now

    def cancel(self) -> None:
        self._legs = []

    def step(self, now: float) -> float | None:
        """Commanded world yaw for now, or None once the sweep is finished."""
        if not self._legs or self._yaw is None or self._at is None:
            return None
        target = self._legs[0]
        step = self.rate_rad_s * max(0.0, now - self._at)
        self._yaw += max(-step, min(step, target - self._yaw))  # Unwrapped: never crosses straight behind.
        self._at = now
        if abs(target - self._yaw) < 1e-6:
            self._legs.pop(0)
        return self._yaw
