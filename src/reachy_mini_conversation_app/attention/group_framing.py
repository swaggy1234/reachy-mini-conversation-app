"""Group gaze: take turns looking at each person, slowly, across the room and back.

Operator requests: 2026-12-06 back-and-forth for groups too wide for the camera; 2026-12-07 do it for any
group of two or more ("1, 2, 3 then 3, 2, 1"), very slowly, and hold whoever is talking. Planning only:
MovementManager executes the aims through the existing face-tracking controller and limits.
"""

from __future__ import annotations
import math
import logging
from dataclasses import field, dataclass


logger = logging.getLogger(__name__)


def _circular_mean(angles: list[float]) -> float:
    return math.atan2(sum(math.sin(a) for a in angles), sum(math.cos(a) for a in angles))


@dataclass
class _Talk:
    """A stretch of speech from one direction."""

    bearing: float  # Where to look (a remembered person's bearing once matched).
    since: float  # Start of the current stretch of talking.
    last: float  # Last time the voice was heard.
    body_yaw: float | None = None  # Body yaw when first heard, for the front/back mirror.
    track: int | None = None  # The remembered person, or None for an unseen voice.
    arrived: float | None = None
    mirrored: bool = False
    heard_at: list[float] = field(default_factory=list)  # Bearings this voice is heard at.

    def __post_init__(self) -> None:
        if not self.heard_at:
            self.heard_at = [self.bearing]


@dataclass(frozen=True)
class FramingAim:
    """One planned look: pixels for a group in view, or a world bearing for a remembered person."""

    kind: str  # "alternate" (one person at a time) | "crowd" (pan across) | "speaker" | "voice_seek"
    target: int
    pixel: tuple[float, float] | None = None
    world_yaw: float | None = None


@dataclass
class GroupFraming:
    """Plan group-centred and back-and-forth looks from face pixels and remembered world bearings."""

    # Operator request (2026-12-07): remember who is in the room across slow back-and-forth passes. A person
    # whose spot is looked at and found empty on ``empty_visits`` passes in a row is dropped, so a long memory
    # does not stare at nobody. (Dropping on one miss ended the back-and-forth after one pass, live 10:21.)
    memory_s: float = 120.0
    survey_memory_s: float = 120.0  # People found by a "look who's here" survey are remembered this long.
    empty_visits: int = 2
    seen_there_rad: float = math.radians(15)  # A face this close to the spot counts as them still being there.
    rest_pick_frac: float = 0.25  # On arrival, centre the face within this fraction of the width from the middle.
    dwell_s: float = 3.0  # Rest on each person this long before gliding to the next.
    # Operator request (2026-12-07): a small group gets a look at each person; a crowd gets a slow pan across
    # it and back, pausing only at the ends.
    crowd_min: int = 4
    crowd_dwell_s: float = 1.5
    # Operator requests (2026-12-07): "very slowly" (5°/s), then "a little too slowly" (8°/s), then
    # "a little faster" again: 11°/s.
    glide_rad_s: float = math.radians(11)
    speaker_rad: float = math.radians(25)  # A heard voice within this of a remembered person is that person.
    cluster_rad: float = math.radians(8)  # Closer than this is one person (re-detected faces get new track ids).
    # Talker attention (operator decisions 2026-12-07): turn to whoever is talking without a wake word, seen or
    # not; whoever has been talking longest keeps the gaze; back to the group 2.5 s after they stop.
    talk_known_s: float = 1.0  # Steady speech from a remembered person's direction before turning to them.
    talk_unseen_s: float = 1.5  # Stronger evidence for a direction where nobody has been seen.
    talk_gap_s: float = 0.8  # Breaks in the sound bearing shorter than this are the same stretch of talking.
    release_s: float = 2.5  # Quiet this long (and the robot not answering): back to the group.
    seek_rad_s: float = math.radians(22)  # Turning to a talker is quicker than the group glide.
    seek_search_s: float = 3.0  # At an unseen voice's bearing, look this long for a face (then the mirror once).
    ignore_s: float = 20.0  # A voice direction that showed no face is ignored this long (TV, noise).
    _talker: _Talk | None = None
    _candidates: list[_Talk] = field(default_factory=list)  # Other directions talking now.
    _ignored: list[tuple[float, float]] = field(default_factory=list)  # (bearing, until)
    _responded_at: float | None = None
    _seen: dict[int, tuple[float, float]] = field(default_factory=dict)  # track -> (world bearing, seen_at)
    _keep: dict[int, float] = field(default_factory=dict)  # track -> remembered until
    _alternating_since: float | None = None
    _index: int = 0
    _direction: int = 1  # +1 toward higher bearings, -1 back.
    _glide: float | None = None
    _glide_at: float | None = None
    _arrived_at: float | None = None
    _misses: dict[int, int] = field(default_factory=dict)  # cluster track -> empty visits in a row
    _last_count: int = 0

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
        """Clear all remembered people and stop any turn-taking."""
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

    def _hold_gaze(self) -> None:
        """Pause turn-taking for a talker, keeping the glide position so the return is smooth."""
        self._alternating_since = self._arrived_at = None

    def _near(self, bearing: float, now: float, radius: float) -> tuple[int, float] | None:
        """Return the remembered person nearest ``bearing`` within ``radius``, if any."""
        best = min(
            ((abs(math.remainder(b - bearing, math.tau)), (t, b)) for t, b in self._clusters(now)),
            default=None,
        )
        return best[1] if best is not None and best[0] <= radius else None

    def _hear(self, voice: float, now: float, body_yaw: float | None) -> None:
        """Fold one sound bearing into the current talker or the candidate."""
        talker = self._talker
        if talker is not None and any(
            abs(math.remainder(voice - b, math.tau)) <= self.speaker_rad for b in talker.heard_at
        ):
            if now - talker.last > self.talk_gap_s:
                talker.since = now  # A new stretch of talking after a pause.
            talker.last = now
            return
        if any(
            abs(math.remainder(voice - b, math.tau)) <= self.speaker_rad for b, until in self._ignored if now <= until
        ):
            return
        self._candidates = [c for c in self._candidates if now - c.last <= self.talk_gap_s]
        cand = next(
            (
                c
                for c in self._candidates
                if any(abs(math.remainder(voice - b, math.tau)) <= self.speaker_rad for b in c.heard_at)
            ),
            None,
        )
        if cand is not None:
            cand.last = now
        else:
            cand = _Talk(voice, since=now, last=now, body_yaw=body_yaw)
            self._candidates.append(cand)
        known = self._near(cand.bearing, now, self.speaker_rad)
        need = self.talk_known_s if known is not None else self.talk_unseen_s
        run = cand.last - cand.since
        held = talker.last - talker.since if talker is not None and now - talker.last <= self.talk_gap_s else 0.0
        if run >= need and run > held:  # Whoever has been talking longest wins.
            cand.track = known[0] if known is not None else None
            if known is not None:
                cand.bearing = known[1]
            self._talker = cand
            self._candidates.remove(cand)
            logger.info(
                "Group gaze: turning to %s talking at %.0f°",
                "person %d" % cand.track if cand.track is not None else "an unseen voice",
                math.degrees(cand.bearing),
            )

    def _speaker_hold(
        self,
        fresh_faces: dict[int, tuple[int, float, float]],
        now: float,
        speaker: int | None,
        speech_yaw: float | None,
        responding: bool,
        body_yaw: float | None = None,
    ) -> FramingAim | None:
        """Turn to whoever is talking (seen or not), and back to the group ``release_s`` after they stop."""
        voice = speech_yaw if speech_yaw is not None and math.isfinite(speech_yaw) else None
        if voice is None and speaker is not None and speaker in self._seen:
            voice = self._seen[speaker][0]  # The social policy matched the voice to this face.
        if voice is not None:
            self._hear(voice, now, body_yaw)
        if responding:
            self._responded_at = now  # Answering the talker: keep looking at them.
        talker = self._talker
        if talker is None:
            return None
        quiet_since = max(talker.last, self._responded_at or talker.last)
        if now - quiet_since > self.release_s:
            self._talker = None
            logger.info("Group gaze: talker at %.0f° stopped; back to the group", math.degrees(talker.bearing))
            return None
        self._hold_gaze()
        if talker.track is not None:
            person = self._near(talker.bearing, now, self.seen_there_rad)
            if person is not None:
                talker.track, talker.bearing = person
            face = next(
                (
                    t
                    for t in fresh_faces
                    if t in self._seen
                    and abs(math.remainder(self._seen[t][0] - talker.bearing, math.tau)) < self.seen_there_rad
                ),
                None,
            )
            if face is not None:
                self._glide, self._glide_at = self._seen[face][0], now
                return FramingAim("speaker", face)  # In view: track their face box.
            return FramingAim("speaker", talker.track, world_yaw=self._glide_to(talker.bearing, now, self.seek_rad_s))
        # An unseen voice: turn toward it and look for a face there.
        yaw = self._glide_to(talker.bearing, now, self.seek_rad_s)
        found = self._near(talker.bearing, now, self.seen_there_rad)
        if found is not None and self._seen.get(found[0], (0.0, -1.0))[1] >= talker.since:
            talker.track, talker.bearing = found
            logger.info("Group gaze: found the talker at %.0f°", math.degrees(found[1]))
            return FramingAim("speaker", found[0], world_yaw=yaw)
        if abs(math.remainder(talker.bearing - yaw, math.tau)) < math.radians(1):
            talker.arrived = talker.arrived if talker.arrived is not None else now
            if now - talker.arrived >= self.seek_search_s:
                if not talker.mirrored and talker.body_yaw is not None:
                    # The microphones cannot tell front from back: try the other side once.
                    local = math.remainder(talker.bearing - talker.body_yaw, math.tau)
                    talker.bearing = math.remainder(
                        talker.body_yaw + math.remainder(math.pi - local, math.tau), math.tau
                    )
                    talker.heard_at.append(talker.bearing)
                    talker.mirrored, talker.arrived = True, None
                    logger.info(
                        "Group gaze: no face at the voice; checking the mirror side at %.0f°",
                        math.degrees(talker.bearing),
                    )
                else:
                    for bearing in talker.heard_at:
                        self._ignored.append((bearing, now + self.ignore_s))
                    self._ignored = [(b, until) for b, until in self._ignored if now <= until]
                    self._talker = None
                    logger.info(
                        "Group gaze: no face found at the voice; ignoring that direction for %.0f s", self.ignore_s
                    )
                    return None
        return FramingAim("voice_seek", -400, world_yaw=yaw)

    def _clusters(self, now: float) -> list[tuple[int, float]]:
        """Return (representative track, bearing) for each remembered cluster, ordered by bearing."""
        points = sorted(
            (bearing, track) for track, (bearing, _) in self._seen.items() if now <= self._keep.get(track, now)
        )
        groups: list[list[tuple[float, int]]] = []
        for point in points:
            # Measured from the cluster's first point, so a packed crowd does not chain into one "person".
            if groups and abs(math.remainder(point[0] - groups[-1][0][0], math.tau)) < self.cluster_rad:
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
        body_yaw: float | None = None,
        gaze_yaw: float | None = None,
    ) -> FramingAim | None:
        """Return the group look for now, or None to leave the gaze to single-person tracking."""
        if self._glide is None and gaze_yaw is not None and math.isfinite(gaze_yaw):
            self._glide, self._glide_at = gaze_yaw, now  # Turns start from where the head points, not a jump.
        held = self._speaker_hold(fresh_faces, now, speaker, speech_yaw, responding, body_yaw)
        if held is not None:
            return held
        # Operator request (2026-12-07): with two or more people, take turns looking at each one, in order across
        # the room and back (1, 2, 3, 2, 1, ...), resting on each, gliding slowly between them. This applies whether
        # or not the group fits in the camera view: centring on the middle of a group looked at nobody.
        clusters = self._clusters(now)
        if len(clusters) != self._last_count:
            mode = (
                "crowd pan"
                if len(clusters) >= self.crowd_min
                else "turn-taking"
                if len(clusters) >= 2
                else "one person"
            )
            logger.info(
                "Group gaze: %d people remembered at %s; %s",
                len(clusters),
                ", ".join(f"{math.degrees(b):.0f}°" for _, b in clusters) or "-",
                mode,
            )
            self._last_count = len(clusters)
        if len(clusters) < 2:
            self._stop_alternating()
            return None
        if self._alternating_since is None:
            self._alternating_since = now
            # Start from whoever the gaze is nearest (normally the person in view).
            if self._glide is not None:
                start = min(clusters, key=lambda c: abs(math.remainder(c[1] - self._glide, math.tau)))  # type: ignore[operator]  # safe: guarded by the `is not None` check above; min() calls the key synchronously
            else:
                start = max(clusters, key=lambda c: self._seen.get(c[0], (0.0, 0.0))[1])
            self._index = clusters.index(start)
        last = len(clusters) - 1
        crowd = len(clusters) >= self.crowd_min
        self._index = max(0, min(self._index, last))
        if crowd and self._index not in (0, last):
            self._index = last if self._direction > 0 else 0  # Pan to the end of the crowd it is heading toward.
        track, bearing = clusters[self._index]
        yaw = self._glide_to(bearing, now, self.glide_rad_s)
        if crowd and abs(math.remainder(bearing - yaw, math.tau)) >= math.radians(1):
            # Mid-pan: name whoever the gaze is passing for the overlay; the aim itself stays the slow pan.
            track = min(clusters, key=lambda c: abs(math.remainder(c[1] - yaw, math.tau)))[0]
            return FramingAim("crowd", track, world_yaw=yaw)
        # Their face already in view on the way there: lock onto it now (both yaw and pitch) instead of finishing
        # the level glide to a remembered angle first (operator 2026-12-07: group gaze "looks straight and goes
        # back and forth" without centring faces; live log 14:44:03 aimed at 47° with the person in view).
        matched = (
            []
            if crowd
            else [
                (abs(math.remainder(self._seen[t][0] - bearing, math.tau)), t) for t in fresh_faces if t in self._seen
            ]
        )
        matched = [item for item in matched if item[0] < self.cluster_rad]
        if abs(math.remainder(bearing - yaw, math.tau)) < math.radians(1) or matched:
            self._arrived_at = self._arrived_at if self._arrived_at is not None else now
            if now - self._arrived_at >= (self.crowd_dwell_s if crowd else self.dwell_s):
                here = [
                    t
                    for t, (b, _) in self._seen.items()
                    if abs(math.remainder(b - bearing, math.tau)) < self.seen_there_rad
                ]
                if any(self._seen[t][1] >= self._arrived_at for t in here):
                    self._misses.pop(track, None)
                else:
                    self._misses[track] = self._misses.get(track, 0) + 1
                    if self._misses[track] >= self.empty_visits:
                        # Looked right at their spot on several passes and nobody was there: they left.
                        for t in here:
                            self._seen.pop(t, None)
                            self._keep.pop(t, None)
                        self._misses.pop(track, None)
                        logger.info(
                            "Group gaze: nobody at %.0f° on %d looks; forgetting them (%d people left)",
                            math.degrees(bearing),
                            self.empty_visits,
                            len(self._clusters(now)),
                        )
                    else:
                        logger.info(
                            "Group gaze: nobody seen at %.0f° this pass; still remembering them", math.degrees(bearing)
                        )
                # Next person in order (a crowd: the far end); turn around at either end of the row.
                if not 0 <= self._index + self._direction < len(clusters):
                    self._direction = -self._direction
                step = (last if self._direction > 0 else -last) if crowd else self._direction
                self._index = max(0, min(self._index + step, last))
                self._arrived_at = None
                if gaze_yaw is not None and math.isfinite(gaze_yaw):
                    # The rest tracked the real face, so the head is not where the glide left it: start the
                    # next glide from the measured head angle, or it jumps (operator 2026-12-07: close faces jerked).
                    self._glide, self._glide_at = gaze_yaw, now
            elif not crowd:
                # Resting on them: centre their actual face, by remembered bearing, else (the glide arrived at
                # their spot) the face nearest the middle of the frame (operator 2026-12-07: faces off-centre).
                central = [
                    (abs(cx - frame_width / 2.0), t)
                    for t, (_, cx, _) in fresh_faces.items()
                    if abs(cx - frame_width / 2.0) <= frame_width * self.rest_pick_frac
                ]
                face = min(matched)[1] if matched else min(central)[1] if central else None
                if face is not None:
                    return FramingAim("alternate", face)
        return FramingAim("crowd" if crowd else "alternate", track, world_yaw=yaw)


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
        """Return True while sweep legs remain."""
        return bool(self._legs)

    def start(self, current_yaw: float, now: float) -> None:
        """Begin a sweep to ``reach_rad`` on the side of ``current_yaw``, then to the mirror side."""
        first = math.copysign(self.reach_rad, current_yaw if current_yaw else 1.0)
        self._legs, self._yaw, self._at = [first, -first], current_yaw, now

    def cancel(self) -> None:
        """Abort the sweep."""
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
