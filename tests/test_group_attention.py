"""Group speaker attribution and deliberate gaze behavior."""

import math
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from reachy_mini.utils import create_head_pose
from reachy_mini_conversation_app import people
from reachy_mini_conversation_app.people import PeopleGaze
from reachy_mini_conversation_app.identity import IdentityStoreError, LocalIdentityStore
from reachy_mini_conversation_app.group_attention import GroupAttention, SoundDirectionReader


def test_group_gaze_visits_five_faces_and_reverses_without_jumping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Legacy presentation pauses at every face and reverses at the group edges."""
    monkeypatch.setenv("REACHY_MINI_SOCIAL_ATTENTION", "0")
    monkeypatch.setenv("REACHY_MINI_GROUP_SWEEP", "1")
    attention = GroupAttention()
    visited = [attention.choose([1, 2, 3, 4, 5], tick * 3.1, responding=True, speaker=None) for tick in range(9)]
    assert visited == [1, 2, 3, 4, 5, 4, 3, 2, 1]
    assert attention.choose([1, 2, 3, 4, 5], 25.0, responding=True, speaker=4) == 4
    assert attention.choose([1, 2, 3, 4, 5], 26.0, responding=True, speaker=None) == 4
    assert attention.choose([], 27.0, responding=True, speaker=None) is None


def test_direction_rejects_close_faces_noise_and_missing_sound() -> None:
    """A direction must be close, separated from other faces, and repeated."""
    attention = GroupAttention()
    for tick in range(5):
        assert attention.observe([(1, 0), (2, 0.05)], 0.02, tick / 10) is None
    assert attention.observe([(1, 0), (2, 0.7)], None, 1.0) is None
    assert attention.observe([(1, 0), (2, 0.7)], math.pi, 1.1) is None
    for tick in range(3):
        result = attention.observe([(1, 0), (2, 0.7)], 0.68, 2 + tick / 10)
    assert result == 2


def group(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[PeopleGaze, list[float]]:
    """Create two recognized visible people with isolated persisted profiles."""
    clock = [100.0]
    monkeypatch.setattr(people, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    tracker = PeopleGaze(instance_path=tmp_path)
    assert tracker._identity_store is not None
    store = tracker._identity_store
    image = np.zeros((80, 80, 3), dtype=np.uint8)
    store.enroll("Sraghvi", image, face_embedding=np.eye(128, dtype=np.float32)[0])
    store.enroll("Ruby", image, face_embedding=np.eye(128, dtype=np.float32)[1])
    # Physical tracks need _PROVISIONAL_HITS (2) before becoming visible.
    boxes = [(0, 0, 60, 60), (250, 0, 60, 60)]
    tracker.update(boxes, now=clock[0])
    tracker.update(boxes, now=clock[0])
    assert all(track.visible for track in tracker._tracks)
    for track, name in zip(tracker._tracks, ["Sraghvi", "Ruby"], strict=True):
        track.identity_name = name
        track.identity_seen_at = clock[0]
    tracker._bearings = [(1, 0.5), (2, -0.5)]
    tracker._bearings_at = clock[0]
    return tracker, clock


def test_two_people_keep_facts_separate_even_when_tool_finishes_after_next_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ruby's university remains hers when a delayed tool runs during Sraghvi's turn."""
    tracker, clock = group(tmp_path, monkeypatch)
    try:
        tracker.begin_speech()
        for tick in range(3):
            tracker.observe_sound_direction(-0.5, clock[0] + tick * 0.1)
        tracker.hear("I go to Northeastern")
        ruby_turn = tracker.turn_id
        assert tracker.memory_owner() == "Ruby"
        tracker.begin_speech()
        for tick in range(3):
            tracker.observe_sound_direction(0.5, clock[0] + tick * 0.1)
        tracker.hear("I like soccer")
        tracker.remember_fact("Attends Northeastern", turn_id=ruby_turn)
        tracker.remember_fact("Likes soccer", turn_id=tracker.turn_id)
        assert tracker._identity_store is not None
        assert [fact.text for fact in tracker._identity_store.memories("Ruby")] == ["Attends Northeastern"]
        assert [fact.text for fact in tracker._identity_store.memories("Sraghvi")] == ["Likes soccer"]
        assert "Northeastern" in tracker.speaker_card()
        # Advance past coast so the missing face is marked lost, not held visible.
        clock[0] += 1.0
        tracker.update([(250, 0, 60, 60)], now=clock[0])
        assert "Likes soccer" not in tracker.speaker_card()
    finally:
        tracker.stop()


def test_unknown_or_switching_speaker_never_receives_another_persons_notes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unattributed or multi-speaker turns cannot write a person's memory."""
    tracker, clock = group(tmp_path, monkeypatch)
    try:
        tracker.begin_speech()
        tracker.hear("I like tennis")
        with pytest.raises(IdentityStoreError):
            tracker.remember_fact("Likes tennis")
        tracker.begin_speech()
        for yaw in (-0.5, 0.5):
            for tick in range(3):
                tracker.observe_sound_direction(yaw, clock[0] + tick * 0.1)
        tracker.hear("We are both speaking")
        with pytest.raises(IdentityStoreError):
            tracker.remember_fact("Likes tennis")
        assert tracker._identity_store is not None
        assert tracker._identity_store.memories("Ruby", utterances=True) == []
        assert tracker._identity_store.memories("Sraghvi", utterances=True) == []
    finally:
        tracker.stop()


def test_voice_match_selects_only_the_visible_matching_person_and_discards_old_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A voice result is tied to its utterance and cannot overwrite the next turn."""
    tracker, _clock = group(tmp_path, monkeypatch)
    assert tracker._identity_store is not None
    store = tracker._identity_store
    store.save_voice("Ruby", np.array([1.0, 0.0]))
    store.save_voice("Sraghvi", np.array([0.0, 1.0]))
    monkeypatch.setattr(store, "embed_voice", lambda samples, rate: np.array([1.0, 0.0]))
    try:
        tracker.begin_speech()
        old_turn = tracker.turn_id
        tracker.hear("I go to Northeastern")
        tracker._analyze_voice(np.zeros(32000), 16000, old_turn)
        assert tracker.memory_owner() == "Ruby"
        assert store.memories("Ruby", utterances=True)[0].text == "I go to Northeastern"
        tracker.begin_speech()
        tracker._analyze_voice(np.zeros(32000), 16000, old_turn)
        assert tracker.memory_owner() is None
    finally:
        tracker.stop()


def test_ambiguous_voice_does_not_pick_the_first_profile(tmp_path: Path) -> None:
    """Similar saved voices must remain unknown rather than choosing by insertion order."""
    store = LocalIdentityStore(tmp_path)
    image = np.zeros((80, 80, 3), dtype=np.uint8)
    for index, name in enumerate(["Ruby", "Sraghvi"]):
        store.enroll(name, image, face_embedding=np.eye(128, dtype=np.float32)[index])
        store.save_voice(name, np.array([1.0, 0.0]))
    assert store.match_voice(np.array([1.0, 0.0]))[0] is None


def test_new_person_introduction_in_group_uses_sound_selected_face(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A new Ruby can enroll beside Sraghvi without replacing Sraghvi's identity."""
    tracker, clock = group(tmp_path, monkeypatch)
    assert tracker._identity_store is not None
    tracker._identity_store.forget("Ruby")
    tracker._tracks[1].identity_name = None
    tracker._face_crops[2] = np.zeros((80, 80, 3), dtype=np.uint8)
    monkeypatch.setattr(tracker._identity_store, "embed_face", lambda image: np.eye(128, dtype=np.float32)[1])
    try:
        tracker.begin_speech()
        for tick in range(3):
            tracker.observe_sound_direction(-0.5, clock[0] + tick * 0.1)
        tracker.hear("My name is Ruby and I go to Northeastern")
        assert tracker._enrollment_future is not None
        tracker._enrollment_future.result(timeout=2)
        assert [track.identity_name for track in tracker.tracks()] == ["Sraghvi", "Ruby"]
        assert "Northeastern" in tracker.speaker_card()
        tracker.address_people("group")
        tracker.set_responding(True)
    finally:
        tracker.stop()


@pytest.mark.parametrize("voice_first", [True, False])
def test_group_introduction_links_voice_to_selected_face_in_either_completion_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, voice_first: bool
) -> None:
    """Face and voice workers may finish in either order without crossing profiles."""
    tracker, clock = group(tmp_path, monkeypatch)
    tracker._voice_enabled = True
    assert tracker._identity_store is not None
    store = tracker._identity_store
    store.forget("Ruby")
    tracker._tracks[1].identity_name = None
    tracker._face_crops[2] = np.zeros((80, 80, 3), dtype=np.uint8)
    monkeypatch.setattr(store, "embed_face", lambda image: np.eye(128, dtype=np.float32)[1])
    monkeypatch.setattr(store, "embed_voice", lambda samples, rate: np.array([1.0, 0.0]))
    try:
        tracker.begin_speech()
        for tick in range(3):
            tracker.observe_sound_direction(-0.5, clock[0] + tick * 0.1)
        if voice_first:
            tracker._analyze_voice(np.zeros(32000), 16000, tracker.turn_id)
        tracker.hear("My name is Ruby")
        assert tracker._enrollment_future is not None
        tracker._enrollment_future.result(timeout=2)
        if not voice_first:
            tracker._analyze_voice(np.zeros(32000), 16000, tracker.turn_id)
        reopened = LocalIdentityStore(tmp_path)
        assert reopened.match_voice(np.array([1.0, 0.0]))[0] == "Ruby"
        assert reopened.match_voice(np.array([0.0, 1.0]))[0] is None
    finally:
        tracker.stop()


def test_forgetting_person_revokes_pending_memory_tools(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Deleting a guest invalidates saved turn attribution before a delayed tool writes."""
    tracker, clock = group(tmp_path, monkeypatch)
    try:
        tracker.begin_speech()
        for tick in range(3):
            tracker.observe_sound_direction(-0.5, clock[0] + tick * 0.1)
        tracker.hear("I go to Northeastern")
        turn = tracker.turn_id
        assert tracker.forget_guest("Ruby")
        with pytest.raises(IdentityStoreError):
            tracker.remember_fact("Attends Northeastern", turn_id=turn)
    finally:
        tracker.stop()


def test_sound_bearing_uses_head_rotation_and_speech_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    """Microphone front follows the measured head yaw, not a fixed world direction."""
    from reachy_mini_conversation_app.attention.doa_observation_service import (
        reset_shared_doa_services_for_tests,
    )

    reset_shared_doa_services_for_tests()
    robot = MagicMock()
    robot.client.host = "127.0.0.1"
    robot.client.port = 8000
    robot.get_current_head_pose.return_value = create_head_pose(yaw=0.4, degrees=False)
    reader = SoundDirectionReader(robot)
    try:
        reader._service.inject_for_tests(angle_rad=math.pi / 2, speech_detected=True, ok=True)
        assert reader() == pytest.approx(0.4)
        reader._service.inject_for_tests(angle_rad=math.pi / 2, speech_detected=False, ok=True)
        assert reader() is None
    finally:
        reader.close()
        reset_shared_doa_services_for_tests()
