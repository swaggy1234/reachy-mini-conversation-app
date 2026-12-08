"""Stable anonymous face ids. No robot and no speaker assignment."""

from unittest.mock import MagicMock

import numpy as np
import pytest

from reachy_mini_conversation_app.people import PeopleGaze


def _box(cx: float, cy: float, size: int = 80) -> tuple[int, int, int, int]:
    return (int(cx - size / 2), int(cy - size / 2), size, size)


def _ids(tracker: PeopleGaze) -> list[int]:
    return [track.id for track in tracker.tracks()]


def test_one_person_keeps_a_single_id() -> None:
    """One face across frames stays Person 1."""
    tracker = PeopleGaze()
    for step in range(12):
        tracker.update([_box(320 + (step % 3), 240)], now=step * 0.1)
    tracks = tracker.tracks()
    assert [track.id for track in tracks] == [1]
    assert tracks[0].visible
    assert tracks[0].state == "visible"
    assert tracks[0].missed_frames == 0


def test_two_stationary_people_keep_their_ids() -> None:
    """Two still faces stay Person 1 and Person 2."""
    tracker = PeopleGaze()
    for step in range(10):
        tracker.update([_box(200, 240), _box(640, 260)], now=step * 0.1)
    assert _ids(tracker) == [1, 2]


def test_two_moving_people_keep_their_ids() -> None:
    """Two faces that walk across the frame keep their ids."""
    tracker = PeopleGaze()
    for step in range(15):
        tracker.update(
            [_box(180 + step * 6, 220), _box(700 - step * 4, 300)],
            now=step * 0.1,
        )
    assert _ids(tracker) == [1, 2]
    assert all(track.visible for track in tracker.tracks())


def test_three_people_are_tracked_together() -> None:
    """Three faces present together stay three ids."""
    tracker = PeopleGaze()
    for step in range(8):
        tracker.update(
            [_box(160, 200), _box(420, 240), _box(760 + (step % 2), 280)],
            now=step * 0.1,
        )
    assert _ids(tracker) == [1, 2, 3]


def test_brief_turn_away_does_not_create_a_new_person() -> None:
    """A short miss coasts; after the coast window Person 1 is lost, then same id returns."""
    tracker = PeopleGaze()
    tracker.update([_box(300, 240), _box(620, 240)], now=0.0)
    tracker.update([_box(300, 240), _box(620, 240)], now=0.01)
    for step in range(1, 6):
        tracker.update([_box(620, 240)], now=step * 0.1)
    # 0.5s is still inside the coast hold — box must not flash off yet.
    assert next(track for track in tracker.tracks() if track.id == 1).state == "visible"
    for step in range(6, 12):
        tracker.update([_box(620, 240)], now=step * 0.1)
    lost = next(track for track in tracker.tracks() if track.id == 1)
    assert lost.state == "lost"
    assert not lost.visible
    assert lost.missed_frames >= 1
    tracker.update([_box(308, 244), _box(620, 240)], now=1.3)
    assert _ids(tracker) == [1, 2]
    assert all(track.state == "visible" for track in tracker.tracks())


def test_leave_and_return_reacquires_the_same_id() -> None:
    """Person 1 can leave and come back before the track is dropped."""
    tracker = PeopleGaze()
    tracker.update([_box(300, 240), _box(640, 240)], now=0.0)
    tracker.update([_box(300, 240), _box(640, 240)], now=0.01)
    for step in range(1, 12):
        tracker.update([_box(640, 240)], now=step * 0.1)
    assert next(track for track in tracker.tracks() if track.id == 1).state == "lost"
    tracker.update([_box(290, 250), _box(640, 240)], now=1.2)
    assert _ids(tracker) == [1, 2]


def test_a_long_absence_still_reuses_the_same_id() -> None:
    """Session tracks stay remembered: a face that returns minutes later keeps Person 1."""
    tracker = PeopleGaze()
    tracker.update([_box(300, 240)], now=0.0)
    tracker.update([_box(300, 240)], now=0.01)
    for step in range(1, 32):
        tracker.update([], now=step * 0.1)
    assert tracker.tracks() == []
    tracker.update([_box(300, 240)], now=21.0)
    assert _ids(tracker) == [1]


def test_return_within_forget_window_keeps_the_same_id() -> None:
    """Leaving for a few seconds and returning reuses Person 1 instead of minting Person 2."""
    tracker = PeopleGaze()
    tracker.update([_box(300, 240)], now=0.0)
    tracker.update([_box(300, 240)], now=0.01)
    for step in range(1, 40):
        tracker.update([], now=step * 0.1)
    assert tracker.tracks() == []
    tracker.update([_box(310, 245)], now=4.0)
    assert _ids(tracker) == [1]
    assert tracker.tracks()[0].state == "visible"


def test_anonymous_visual_reid_reclaims_person_id() -> None:
    """A newly minted id collapses back to the earlier Person when embeddings match."""
    tracker = PeopleGaze()
    tracker.update([_box(300, 240)], now=0.0)
    tracker.update([_box(300, 240)], now=0.01)
    embedding = np.zeros(8, dtype=np.float32)
    embedding[0] = 1.0
    tracker._appearance[1] = embedding
    # Geometric track is gone; a far-away box mints Person 2.
    for step in range(1, 40):
        tracker.update([], now=step * 0.1)
    tracker.update([_box(900, 240)], now=5.0)
    tracker.update([_box(900, 240)], now=5.1)
    assert _ids(tracker) == [2]
    track = next(item for item in tracker._tracks if item.visible)
    assert track.id == 2
    assert tracker._reclaim_anonymous_locked(track, embedding) is True
    assert track.id == 1
    assert _ids(tracker) == [1]


def test_hear_does_not_invent_a_speaker() -> None:
    """A transcript does not assign a speaker or a new face id."""
    tracker = PeopleGaze()
    tracker.update([_box(300, 240), _box(640, 240)], now=0.0)
    tracker.update([_box(300, 240), _box(640, 240)], now=0.01)
    tracker.update([_box(300, 240), _box(640, 240)])
    tracker.hear("I'm Sraghvi and I had a question")
    tracker.set_responding(True)
    assert "People visible: 2." in tracker.speaker_card()
    assert "Speaker is unknown." in tracker.speaker_card()
    assert all(track.identity_name is None for track in tracker.tracks())


def test_detector_publishes_centers_without_commanding_robot(monkeypatch: pytest.MonkeyPatch) -> None:
    """The detector publishes fresh ids and pixels while the movement loop owns output."""
    robot = MagicMock()
    monkeypatch.setenv("REACHY_MINI_VISION_SOURCE", "sdk")
    robot.media.camera.calibration_only = False
    robot.media.get_frame.return_value = np.zeros((480, 640, 3), dtype=np.uint8)
    robot.get_current_head_pose.return_value = np.eye(4, dtype=np.float64)
    sink = MagicMock()
    monkeypatch.setattr("reachy_mini_conversation_app.people._detect_faces", lambda frame: [_box(320, 240)])
    tracker = PeopleGaze(robot, sink)
    tracker._step()  # provisional
    tracker._step()  # confirmed
    faces, timestamp, captured_head = sink.update_tracking_faces.call_args.args
    assert captured_head is not None
    # Box centre horizontally; the eye line (38% down the 80 px box from y=200) vertically.
    assert faces == [(1, 320.0, pytest.approx(230.4))]
    assert isinstance(timestamp, float)
    robot.set_target.assert_not_called()
    robot.look_at_image.assert_not_called()
    robot.media.get_frame.return_value = None
    tracker._step()
    assert sink.update_tracking_faces.call_count == 1
