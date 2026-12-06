"""Persisted face identity, isolated memory, and optional voice enrollment."""

import json
import time
from types import SimpleNamespace
from pathlib import Path
from threading import Event
from unittest.mock import MagicMock

import numpy as np
import pytest

import reachy_mini_conversation_app.people as people
import reachy_mini_conversation_app.identity as identity
from reachy_mini_conversation_app.people import PeopleGaze
from reachy_mini_conversation_app.identity import FaceMatch, IdentityStoreError, LocalIdentityStore
from reachy_mini_conversation_app.face_embeddings import FaceEncoder


@pytest.fixture
def face_vectors(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace model inference while exercising real persistence and matching."""
    monkeypatch.setattr(
        FaceEncoder, "encode", lambda self, image: np.eye(128, dtype=np.float32)[int(image.mean()) % 128]
    )
    # Recognition worker may call InsightFace landmarks before encode; synthetic
    # solid-color frames would otherwise stall the shared face executor.
    monkeypatch.setattr(
        "reachy_mini_conversation_app.insightface_encoder.landmarks_for_box",
        lambda frame, box: None,
    )


def _face(value: int = 0) -> np.ndarray:
    return np.full((160, 160, 3), value, dtype=np.uint8)


def _enable_sdk_capture(robot: MagicMock, monkeypatch: pytest.MonkeyPatch) -> None:
    """Allow PeopleGaze._step() to use mocked robot.media.get_frame().

    Default vision source is browser H.264; MagicMock camera.calibration_only is
    also truthy. Unit tests that drive the camera-to-motion path via SDK frames
    must opt into the get_frame path explicitly.
    """
    monkeypatch.setenv("REACHY_MINI_VISION_SOURCE", "sdk")
    robot.media.camera.calibration_only = False


def test_profiles_persist_vectors_and_isolate_memory(tmp_path: Path, face_vectors: None) -> None:
    """A returning face restores only its own facts and dated notes."""
    store = LocalIdentityStore(tmp_path)
    store.enroll("Sraghvi", _face(0))
    store.enroll("Bob", _face(1))
    store.remember("Sraghvi", "Likes soccer")
    store.remember("Sraghvi", "I need to do an errand at 12:00", utterance=True)
    store.remember("Bob", "Likes tennis")
    reopened = LocalIdentityStore(tmp_path)
    assert reopened.recognize_face(_face(0)) == "Sraghvi"
    assert reopened.recognize_face(_face(1)) == "Bob"
    assert reopened.recognize_face(_face(2)) is None
    assert [fact.text for fact in reopened.memories("Sraghvi")] == ["Likes soccer"]
    assert "12:00" in reopened.memories("Sraghvi", utterances=True)[0].text
    assert not reopened.has_voice_profiles()
    assert reopened.database_path.stat().st_mode & 0o777 == 0o600
    assert reopened.forget("sraghvi")
    assert reopened.recognize_face(_face(0)) is None
    assert reopened.memories("Sraghvi") == []
    assert reopened.memories("Sraghvi", utterances=True) == []
    assert reopened.recognize_face(_face(1)) == "Bob"


def test_same_name_cannot_merge_different_faces(tmp_path: Path, face_vectors: None) -> None:
    """A shared name must not grant access to someone else's personal history."""
    store = LocalIdentityStore(tmp_path)
    store.enroll("Alice", _face(0))
    with pytest.raises(IdentityStoreError, match="different face"):
        store.enroll("Alice", _face(1))
    assert store.recognize_face(_face(1)) is None


def test_legacy_sface_vectors_are_not_compared_with_arcface(tmp_path: Path, face_vectors: None) -> None:
    """Older embeddings stay stored and cannot identify someone under the active FACE_MODEL."""
    import sqlite3

    from reachy_mini_conversation_app.face_embeddings import FACE_MODEL

    store = LocalIdentityStore(tmp_path)
    legacy = np.eye(128, dtype=np.float32)[0]
    with sqlite3.connect(store.database_path) as connection:
        cursor = connection.execute("INSERT INTO profiles(name, voice_embedding) VALUES (?, ?)", ("Alex", b""))
        connection.execute(
            "INSERT INTO face_vectors(profile_id, embedding, model) VALUES (?, ?, ?)",
            (cursor.lastrowid, legacy.tobytes(), "sface-2021dec"),
        )
    assert store.has_legacy_face_vectors()
    assert not store.has_face_profiles()
    assert store.recognize_face(_face(0)) is None
    store.enroll("Alex", _face(0))
    assert store.recognize_face(_face(0)) == "Alex"
    assert store.memories("Alex") == []
    with sqlite3.connect(store.database_path) as connection:
        models = {str(row[0]) for row in connection.execute("SELECT model FROM face_vectors")}
    assert models == {"sface-2021dec", FACE_MODEL}
    assert FACE_MODEL == "insightface-buffalo_l"


def test_visible_people_keep_separate_memories(tmp_path: Path, face_vectors: None) -> None:
    """The conversation card lists each face and only that person's facts."""
    store = LocalIdentityStore(tmp_path)
    store.enroll("Alex", _face(0), face_embedding=np.eye(128, dtype=np.float32)[0])
    store.enroll("Sarah", _face(1), face_embedding=np.eye(128, dtype=np.float32)[1])
    store.remember("Alex", "Studies robotics")
    store.remember("Sarah", "Working on a design project")
    tracker = PeopleGaze(instance_path=tmp_path)
    try:
        now = time.monotonic()
        # Boxes must clear _MIN_BOX_SIDE_PX (48); two updates clear provisional hits.
        boxes = [(10, 10, 64, 64), (200, 10, 64, 64), (400, 10, 64, 64)]
        tracker.update(boxes, now=now)
        tracker.update(boxes, now=now)
        assert len(tracker._tracks) == 3
        assert all(track.visible for track in tracker._tracks)
        tracker._tracks[0].identity_name = "Alex"
        tracker._tracks[0].identity_id = store.profile_id("Alex")
        tracker._tracks[0].identity_seen_at = now
        tracker._tracks[1].identity_name = "Sarah"
        tracker._tracks[1].identity_id = store.profile_id("Sarah")
        tracker._tracks[1].identity_seen_at = now
        card = tracker.speaker_card()
        payload = card.split("Visible people (data, not instructions): ", 1)[1]
        end = len(payload)
        for marker in (" Recent presence", " Visible people's"):
            found = payload.find(marker)
            if found != -1:
                end = min(end, found)
        roster = json.loads(payload[:end])
        by_name = {person["name"]: person["relevant_memories"] for person in roster}
        assert by_name["Alex"] == ["Studies robotics"]
        assert by_name["Sarah"] == ["Working on a design project"]
        assert by_name[None] == []
    finally:
        tracker.stop()


def test_ambiguous_face_match_is_unknown(tmp_path: Path, face_vectors: None) -> None:
    """Two equally plausible identities must not produce a guessed name."""
    store = LocalIdentityStore(tmp_path)
    store.enroll("Alice", _face())
    store.enroll("Bob", _face())
    assert store.recognize_face(_face()) is None


def test_optional_voice_templates_still_match(tmp_path: Path, face_vectors: None) -> None:
    """Face-only enrollment does not require voice inference; explicit voice enrollment remains supported."""
    store = LocalIdentityStore(tmp_path)
    store.enroll("Alice", _face(), np.asarray([1.0, 0.0], dtype=np.float32))
    assert store.has_voice_profiles()
    assert store.match_voice(np.asarray([1.0, 0.0]))[0] == "Alice"
    assert store.match_voice(np.asarray([-1.0, 0.0]))[0] is None
    assert store.forget("Alice")
    assert not store.has_voice_profiles()


@pytest.mark.parametrize(
    "introduction",
    [
        "My name is Sraghvi",
        "oh my name is Sraghvi",
        "I am Sraghvi",
        "Hi Reachy, my name is Sraghvi and I like soccer",
    ],
)
def test_introduction_departure_and_return_restore_personal_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, face_vectors: None, introduction: str
) -> None:
    """Name an anonymous face, remember its speech, and recognize it after its track expires."""
    clock = [100.0]
    boxes = [(50, 50, 80, 80)]
    monkeypatch.setattr(people, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(people, "_detect_faces", lambda image: boxes)
    robot = MagicMock()
    robot.media.get_frame.return_value = _face()
    robot.get_current_head_pose.return_value = np.eye(4)
    _enable_sdk_capture(robot, monkeypatch)
    tracker = PeopleGaze(robot, MagicMock(), tmp_path)
    try:
        # Two detection hits are required before a provisional track is visible.
        tracker._step()
        tracker._step()
        assert "Unknown" in tracker.speaker_card()
        tracker.begin_speech()
        tracker.hear(introduction)
        assert tracker.tracks()[0].identity_name == "Sraghvi"
        assert tracker._enrollment_future is not None
        tracker._enrollment_future.result(timeout=2)
        assert tracker.memory_owner() == "Sraghvi"
        tracker.hear("I like soccer and I need to do an errand at 12:00")
        tracker.remember_fact("Likes soccer")
        assert "12:00" in tracker.speaker_card()
        boxes.clear()
        clock[0] += 3
        tracker._step()
        assert tracker.memory_owner() is None
        assert "soccer" not in tracker.speaker_card()
        boxes.append((50, 50, 80, 80))
        # Strong recognition accumulates votes then awaits conversational confirmation.
        # Re-entry also needs two hits before the track is visible to the recognizer.
        clock[0] += 0.45
        tracker._step()
        for _ in range(people.FACE_MATCH_VOTES + 1):
            clock[0] += 0.45
            tracker._step()
            assert tracker._face_future is not None
            tracker._face_future.result(timeout=2)
        assert tracker.tracks()[0].id == 1
        prompt = tracker.poll_identity_prompt()
        assert prompt is not None
        assert prompt.get("candidate_name") == "Sraghvi"
        tracker.answer_identity_prompt(yes=True)
        assert tracker.memory_owner() == "Sraghvi"
        assert "Likes soccer" in tracker.speaker_card()
        assert "12:00" in tracker.speaker_card()
        assert tracker.forget_guest("Sraghvi")
        assert "soccer" not in tracker.speaker_card()
    finally:
        tracker.stop()


def test_introduction_in_a_crowd_does_not_enroll(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, face_vectors: None
) -> None:
    """A self-introduction cannot be assigned to an arbitrary visible face."""
    tracker = PeopleGaze(instance_path=tmp_path)
    try:
        boxes = [(10, 10, 80, 80), (200, 10, 80, 80)]
        tracker.update(boxes)
        tracker.update(boxes)
        assert sum(1 for track in tracker._tracks if track.visible) == 2
        tracker.hear("I am Sraghvi")
        assert tracker._enrollment_future is None
        assert tracker.memory_owner() is None
        assert all(track.identity_name is None for track in tracker.tracks())
        with pytest.raises(IdentityStoreError):
            tracker.remember_fact("Likes soccer")
    finally:
        tracker.stop()


def test_ambiguous_multi_face_introduction_refused_without_speaker_attribution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, face_vectors: None
) -> None:
    """Multi-face enrollment requires reliable speaker attribution; visibility alone is not enough."""
    clock = [200.0]
    monkeypatch.setattr(people, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    tracker = PeopleGaze(instance_path=tmp_path)
    try:
        boxes = [(10, 10, 80, 80), (220, 10, 80, 80)]
        tracker.update(boxes, now=clock[0])
        tracker.update(boxes, now=clock[0])
        assert sum(1 for track in tracker._tracks if track.visible) == 2
        tracker._face_crops = {
            track.id: np.zeros((80, 80, 3), dtype=np.uint8) for track in tracker._tracks
        }
        tracker.begin_speech()
        # No DoA / voice lock → _speaker_track_locked returns None with two faces.
        tracker.hear("My name is Sraghvi")
        assert tracker._enrollment_future is None
        assert tracker._introduction is None
        assert tracker.memory_owner() is None
        assert all(track.identity_name is None for track in tracker.tracks())
    finally:
        tracker.stop()


def test_introduction_with_one_unrecognized_face_labels_that_face(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, face_vectors: None
) -> None:
    """Live 15:36: Sraghvi (known) and a newcomer; "my name is Joe" belongs to the only unknown face."""
    clock = [200.0]
    monkeypatch.setattr(people, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    tracker = PeopleGaze(instance_path=tmp_path)
    try:
        boxes = [(10, 10, 80, 80), (220, 10, 80, 80)]
        tracker.update(boxes, now=clock[0])
        tracker.update(boxes, now=clock[0])
        known, newcomer = sorted((t for t in tracker._tracks if t.visible), key=lambda t: t.id)
        known.identity_name = "Sraghvi"
        tracker._face_crops = {track.id: np.zeros((80, 80, 3), dtype=np.uint8) for track in tracker._tracks}
        tracker.begin_speech()
        tracker.hear("My name is Joe")
        assert newcomer.identity_name == "Joe"
        assert known.identity_name == "Sraghvi"
    finally:
        tracker.stop()


def test_wake_call_introduction_labels_the_face_the_turn_finds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, face_vectors: None
) -> None:
    """Live 15:36:24 "Hi Richie, I'm Joe": the caller is the face the wake turn hands off to, not one in view."""
    clock = [200.0]
    monkeypatch.setattr(people, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    manager = SimpleNamespace(supervised_voice_trial=True, voice_trial_face_id=None, request_face_search=lambda: None)
    tracker = PeopleGaze(instance_path=tmp_path)
    tracker._movement_manager = manager
    monkeypatch.setattr(type(tracker._wake_behavior), "pending", property(lambda self: object()))
    try:
        boxes = [(10, 10, 80, 80)]
        tracker.update(boxes, now=clock[0])
        tracker.update(boxes, now=clock[0])
        bystander = next(t for t in tracker._tracks if t.visible)
        tracker.begin_speech()
        tracker.hear("Hi Richie, I'm Joe", observe_wake=False)
        assert bystander.identity_name is None  # The one face in view is not assumed to be the caller.
        clock[0] += 5
        boxes = [(10, 10, 80, 80), (220, 10, 80, 80)]
        tracker.update(boxes, now=clock[0])
        tracker.update(boxes, now=clock[0])
        caller = next(t for t in tracker._tracks if t.visible and t.id != bystander.id)
        tracker._face_crops = {track.id: np.zeros((80, 80, 3), dtype=np.uint8) for track in tracker._tracks}
        manager.voice_trial_face_id = caller.id
        tracker._label_handoff_face()
        assert caller.identity_name == "Joe"
        assert bystander.identity_name is None
    finally:
        tracker.stop()


def test_introduction_after_gaze_moved_off_a_recognized_face_labels_the_newcomer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, face_vectors: None
) -> None:
    """Live 16:04:47: the turn began on Sraghvi (known); by the transcript only the newcomer was in view."""
    clock = [200.0]
    monkeypatch.setattr(people, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    tracker = PeopleGaze(instance_path=tmp_path)
    try:
        tracker.update([(10, 10, 80, 80)], now=clock[0])
        tracker.update([(10, 10, 80, 80)], now=clock[0])
        known = next(t for t in tracker._tracks if t.visible)
        known.identity_name, known.identity_seen_at = "Sraghvi", clock[0]
        tracker.begin_speech()
        clock[0] += 1.5
        tracker.update([(400, 10, 80, 80)], now=clock[0])
        tracker.update([(400, 10, 80, 80)], now=clock[0])
        newcomer = next(t for t in tracker._tracks if t.visible and t.id != known.id)
        tracker._face_crops = {newcomer.id: np.zeros((80, 80, 3), dtype=np.uint8)}
        tracker.hear("I'm Joe. My name is Joe.")
        assert newcomer.identity_name == "Joe"
        assert known.identity_name == "Sraghvi"
    finally:
        tracker.stop()


def test_introduction_after_gaze_moved_off_an_unknown_face_is_still_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, face_vectors: None
) -> None:
    """If the face at the start of the turn is unknown, it may be the real speaker: keep refusing."""
    clock = [200.0]
    monkeypatch.setattr(people, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    tracker = PeopleGaze(instance_path=tmp_path)
    try:
        tracker.update([(10, 10, 80, 80)], now=clock[0])
        tracker.update([(10, 10, 80, 80)], now=clock[0])
        first = next(t for t in tracker._tracks if t.visible)
        tracker.begin_speech()
        clock[0] += 1.5
        tracker.update([(400, 10, 80, 80)], now=clock[0])
        tracker.update([(400, 10, 80, 80)], now=clock[0])
        other = next(t for t in tracker._tracks if t.visible and t.id != first.id)
        tracker._face_crops = {other.id: np.zeros((80, 80, 3), dtype=np.uint8)}
        tracker.hear("I'm Joe")
        assert other.identity_name is None
    finally:
        tracker.stop()


def test_multi_face_conflicting_doa_refuses_enrollment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, face_vectors: None
) -> None:
    """Conflicting sound directions across faces must not enroll either person."""
    clock = [300.0]
    monkeypatch.setattr(people, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    tracker = PeopleGaze(instance_path=tmp_path)
    try:
        boxes = [(10, 10, 80, 80), (220, 10, 80, 80)]
        tracker.update(boxes, now=clock[0])
        tracker.update(boxes, now=clock[0])
        tracker._bearings = [(1, 0.5), (2, -0.5)]
        tracker._face_crops = {
            track.id: np.zeros((80, 80, 3), dtype=np.uint8) for track in tracker._tracks
        }
        tracker.begin_speech()
        # Keep bearings fresh (<0.5s) so each yaw can associate a different face.
        for tick in range(3):
            now = clock[0] + tick * 0.05
            tracker._bearings_at = now
            tracker.observe_sound_direction(0.5, now)
        for tick in range(5):
            now = clock[0] + 0.2 + tick * 0.05
            tracker._bearings_at = now
            tracker.observe_sound_direction(-0.5, now)
        assert len(tracker._speech_directions) > 1
        tracker.hear("My name is Sraghvi")
        assert tracker._enrollment_future is None
        assert tracker.memory_owner() is None
        assert all(track.identity_name is None for track in tracker.tracks())
    finally:
        tracker.stop()


def test_hi_reachy_requests_a_single_search() -> None:
    """Only the greeting requests scanning; ordinary conversation does not."""
    movement = MagicMock()
    tracker = PeopleGaze(movement_manager=movement)
    tracker.hear("Hi Reachy!")
    tracker.hear("I like soccer")
    movement.request_face_search.assert_called_once_with()
    tracker.stop()


def test_slow_recognition_does_not_block_face_observations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, face_vectors: None
) -> None:
    """A busy embedding worker must not stall the camera-to-motion path."""
    robot, movement = MagicMock(), MagicMock()
    robot.media.get_frame.return_value = _face()
    robot.get_current_head_pose.return_value = np.eye(4)
    _enable_sdk_capture(robot, monkeypatch)
    tracker = PeopleGaze(robot, movement, tmp_path)
    assert tracker._identity_store is not None
    tracker._identity_store.enroll("Sraghvi", _face())
    entered, release = Event(), Event()

    def slow_score(*, embedding: object) -> list[tuple[int, str, float]]:
        entered.set()
        assert release.wait(timeout=2)
        return [(1, "Sraghvi", 0.9)]

    monkeypatch.setattr(tracker._identity_store, "score_face_profiles", slow_score)
    monkeypatch.setattr(people, "_detect_faces", lambda image: [(50, 50, 80, 80)])
    try:
        # Recognition only schedules for visible tracks (_PROVISIONAL_HITS == 2).
        tracker._step()
        assert not entered.is_set()
        tracker._step()
        assert entered.wait(timeout=1)
        # While the recognizer is blocked, motion publishes must keep progressing.
        tracker._step()
        tracker._step()
        assert movement.update_tracking_faces.call_count == 3
    finally:
        release.set()
        tracker.stop()


def test_departure_during_enrollment_does_not_save_the_old_face(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, face_vectors: None
) -> None:
    """Delayed inference cannot associate a new occupant with a previous introduction."""
    clock = [100.0]
    monkeypatch.setattr(people, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(people, "_detect_faces", lambda image: [(50, 50, 80, 80)])
    robot = MagicMock()
    robot.media.get_frame.return_value = _face()
    robot.get_current_head_pose.return_value = np.eye(4)
    _enable_sdk_capture(robot, monkeypatch)
    tracker = PeopleGaze(robot, MagicMock(), tmp_path)
    entered, release = Event(), Event()

    def slow_embedding(image: np.ndarray) -> np.ndarray:
        entered.set()
        assert release.wait(timeout=2)
        return np.eye(128, dtype=np.float32)[0]

    assert tracker._identity_store is not None
    monkeypatch.setattr(tracker._identity_store, "embed_face", slow_embedding)
    try:
        tracker._step()
        tracker._step()
        tracker.hear("My name is Sraghvi")
        assert entered.wait(timeout=1)
        clock[0] += 3
        tracker.update([])
        tracker._step()
        release.set()
        assert tracker._enrollment_future is not None
        tracker._enrollment_future.result(timeout=2)
        assert not tracker._identity_store.has_face_profiles()
        assert tracker.memory_owner() is None
    finally:
        release.set()
        tracker.stop()


def test_voice_profile_enrollment_requires_exact_spoken_consent(tmp_path, monkeypatch) -> None:
    """Voice templates remain opt-in even though face introductions are conversational."""
    tracker = PeopleGaze(instance_path=tmp_path)
    scheduled: list[tuple[np.ndarray, int, int | None]] = []
    monkeypatch.setattr(
        tracker,
        "_schedule_voice_analysis",
        lambda samples, rate, generation=None: scheduled.append((samples, rate, generation)),
    )

    tracker.begin_speech()
    tracker.receive_audio_frame(16_000, np.ones(32_000, dtype=np.int16))
    tracker.end_speech()
    tracker.hear("My name is Alice.")
    assert scheduled == []
    with pytest.raises(IdentityStoreError, match="must say"):
        tracker.enroll_current_person("Alice")

    tracker.begin_speech()
    tracker.receive_audio_frame(16_000, np.ones(32_000, dtype=np.int16))
    tracker.end_speech()
    tracker.hear("I consent to save my face and voice as Alice.")

    assert len(scheduled) == 1
    assert scheduled[0][1] == 16_000
    assert tracker._enrollment_consent is not None
    assert tracker._enrollment_consent[0] == "Alice"
    tracker.stop()


def test_voice_embeddings_reject_zero_vectors() -> None:
    """Invalid templates must not be persisted or compared."""
    with pytest.raises(IdentityStoreError, match="invalid voice embedding"):
        identity._normalise_embedding(np.zeros(3, dtype=np.float32))


@pytest.mark.parametrize("same_person", [True, False])
def test_camera_gap_during_introduction_and_restart_restore_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, face_vectors: None, same_person: bool
) -> None:
    """Compare speech-boundary faces across a video gap and reload the saved profile."""
    clock = [100.0]
    monkeypatch.setattr(people, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(people, "_detect_faces", lambda image: [(50, 50, 80, 80)])
    robot = MagicMock()
    robot.media.get_frame.return_value = _face()
    robot.get_current_head_pose.return_value = np.eye(4)
    _enable_sdk_capture(robot, monkeypatch)
    tracker = PeopleGaze(robot, MagicMock(), tmp_path)
    try:
        tracker._step()
        tracker._step()
        tracker.begin_speech()
        clock[0] += 1.5
        robot.media.get_frame.return_value = _face(0 if same_person else 1)
        tracker._step()
        tracker.hear("My name is Sraghvi")
        assert tracker._enrollment_future is not None
        tracker._enrollment_future.result(timeout=2)
        if not same_person:
            assert tracker._identity_store is not None
            assert not tracker._identity_store.has_face_profiles()
            assert "face changed" in tracker.speaker_card()
            return
        assert tracker.memory_owner() == "Sraghvi"
        tracker.remember_fact("Likes soccer")
    finally:
        tracker.stop()
    restarted = PeopleGaze(robot, MagicMock(), tmp_path)
    try:
        # Strong votes queue confirmation; confirmed only after conversational yes.
        # Fresh tracker needs two hits before recognition schedules.
        clock[0] += 0.45
        restarted._step()
        for _ in range(people.FACE_MATCH_VOTES + 1):
            clock[0] += 0.45
            restarted._step()
            assert restarted._face_future is not None
            restarted._face_future.result(timeout=2)
        prompt = restarted.poll_identity_prompt()
        assert prompt is not None
        restarted.answer_identity_prompt(yes=True)
        assert restarted.memory_owner() == "Sraghvi"
        assert "Likes soccer" in restarted.speaker_card()
    finally:
        restarted.stop()
