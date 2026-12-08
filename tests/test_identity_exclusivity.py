"""Hardware-free checks for global confirmed-identity exclusivity."""

from __future__ import annotations
import time

from reachy_mini_conversation_app.people import PeopleGaze, PersonTrack


def _visible_track(track_id: int, name: str | None = None, profile_id: int | None = None) -> PersonTrack:
    now = time.monotonic()
    return PersonTrack(
        id=track_id,
        bounding_box=(10 * track_id, 10, 40, 50),
        raw_center=(float(20 * track_id), 35.0),
        smoothed_center=(float(20 * track_id), 35.0),
        confidence=0.9,
        first_seen=now,
        last_seen=now,
        track_age=0.0,
        missed_frames=0,
        visible=True,
        state="visible",
        identity_name=name,
        identity_id=profile_id,
        identity_similarity=0.8 if name else None,
        identity_seen_at=now if name else 0.0,
    )


def test_claim_identity_rejects_second_visible_track() -> None:
    """Claiming an identity already held by another visible track is rejected."""
    gaze = PeopleGaze(robot=None, movement_manager=None, instance_path=None)
    holder = _visible_track(2, name="Sraghvi", profile_id=7)
    challenger = _visible_track(7)
    gaze._tracks = [holder, challenger]

    with gaze._lock:
        ok = gaze._claim_identity_locked(
            challenger,
            name="Sraghvi",
            profile_id=7,
            similarity=0.91,
            votes=3,
            reason="votes_met",
        )
        assert ok is False
        assert challenger.identity_name is None
        assert holder.identity_name == "Sraghvi"


def test_claim_identity_allows_same_track_refresh() -> None:
    """The track holding an identity may refresh its claim."""
    gaze = PeopleGaze(robot=None, movement_manager=None, instance_path=None)
    holder = _visible_track(2, name="Sraghvi", profile_id=7)
    gaze._tracks = [holder]

    with gaze._lock:
        ok = gaze._claim_identity_locked(
            holder,
            name="Sraghvi",
            profile_id=7,
            similarity=0.88,
            votes=3,
            reason="votes_met",
        )
        assert ok is True
        assert holder.identity_name == "Sraghvi"
        assert holder.identity_id == 7


def test_track_jump_clears_identity() -> None:
    """A large jump in a track's box clears its identity."""
    gaze = PeopleGaze(robot=None, movement_manager=None, instance_path=None)
    now = time.monotonic()
    track = _visible_track(1, name="Sraghvi", profile_id=3)
    track.raw_center = (100.0, 100.0)
    track.bounding_box = (80, 80, 40, 50)
    gaze._tracks = [track]
    gaze._face_votes[1] = ("Sraghvi", 3)

    # New box far from previous center while still "visible" → swap invalidation.
    far_box = (400, 80, 40, 50)
    with gaze._lock:
        gaze._refresh(track, far_box, 0.9, now + 0.05)

    assert track.identity_name is None
    assert track.identity_id is None
    assert 1 not in gaze._face_votes or gaze._face_votes.get(1, (None, 0))[1] == 0
    assert track.appearance_generation >= 1
