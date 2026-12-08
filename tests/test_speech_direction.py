"""Offline speech-direction stability and PARCS integration checks."""

import math

import numpy as np
import pytest

from reachy_mini_conversation_app.attention.doa_history import DoASample
from reachy_mini_conversation_app.attention.speech_direction import (
    SpeechDirectionAdapter,
    speech_direction_enabled,
    speech_direction_motors_enabled,
)
from reachy_mini_conversation_app.simulation.speech_direction_demo import replay


def _sample(adapter, stamp, head, voice, *, flag=True, status="LIVE"):
    pose = np.eye(4)
    c, s = math.cos(head), math.sin(head)
    pose[:2, :2] = [[c, -s], [s, c]]
    adapter.observe_pose(stamp, pose)
    return DoASample(stamp, math.pi / 2 + voice - head, flag, status)


def test_default_off(monkeypatch) -> None:
    """Direction analysis and physical use require separate explicit flags."""
    monkeypatch.delenv("REACHY_MINI_SPEECH_DIRECTION", raising=False)
    monkeypatch.delenv("REACHY_MINI_SPEECH_DIRECTION_MOTORS", raising=False)
    assert not speech_direction_enabled() and not speech_direction_motors_enabled()


def test_stationary_person_while_head_moves_with_outlier() -> None:
    """Each sample is transformed with its own pose before rejecting a jump."""
    adapter = SpeechDirectionAdapter(reflect=True)
    samples = [
        _sample(adapter, 10 + index * 0.15, head, voice, flag=index == 0)
        for index, (head, voice) in enumerate(zip((-0.3, -0.1, 0.1, 0.2, 0.32), (0.55, 0.55, -0.8, 0.55, 0.55)))
    ]
    proposal = adapter.propose(samples, {4: 0.55, 6: -0.5}, now=10.6, vad=True)
    assert proposal.track_id == 4 and proposal.evidence == "vad_direction"
    assert proposal.world_yaw_rad == pytest.approx(0.55)
    gap = adapter.propose([], {4: 0.55}, now=10.9, vad=False)
    assert gap.reason == "holding_previous_direction" and gap.track_id is None
    assert adapter.propose([], {4: 0.55}, now=11.4, vad=False).world_yaw_rad is None


def test_firmware_fallback_requires_repeat_and_clear_geometry() -> None:
    """Firmware-only evidence may suggest direction without giving a speaker identity."""
    adapter = SpeechDirectionAdapter(reflect=True)
    first = _sample(adapter, 10, 0, 0.55)
    second = _sample(adapter, 10.25, 0.1, 0.55)
    assert adapter.propose([first], {1: 0.55}, now=10.25, vad=None).track_id is None
    assert adapter.propose([first, second], {1: 0.55}, now=10.25, vad=False).track_id is None
    supported = adapter.propose([first, second], {1: 0.55}, now=10.25, vad=None)
    assert supported.track_id == 1 and supported.evidence == "firmware_direction"
    ambiguous = adapter.propose([first, second], {1: 0.55, 2: 0.59}, now=10.25, vad=None)
    assert ambiguous.reason == "ambiguous_faces" and ambiguous.track_id is None
    assert adapter.propose([first, second], {}, now=10.25, vad=True, assistant_speaking=True).track_id is None
    assert adapter.propose([first, second], {1: 0.55}, now=10.3, vad=None).track_id is None


def test_pose_skew_and_stale_samples_are_rejected() -> None:
    """DoA without contemporary measured pose cannot select a face."""
    adapter = SpeechDirectionAdapter(reflect=True)
    _sample(adapter, 9, 0, 0.55)
    samples = [DoASample(t, 2.1, True, "LIVE") for t in (10.0, 10.2, 10.4)]
    assert adapter.propose(samples, {1: 0.55}, now=10.4, vad=True).track_id is None
    adapter.observe_pose(10.4, np.eye(4))
    stale = [DoASample(t, 2.1, True, "STALE") for t in (10.25, 10.3, 10.4)]
    assert adapter.propose(stale, {1: 0.55}, now=10.4, vad=True).track_id is None


def test_parcs_replay_stabilizes_live_handoffs_and_holds_through_noise() -> None:
    """The existing scheduler, host, and arbitration agree on a three-visitor replay."""
    rows = {item["t"]: item for item in replay()}
    assert rows[2.3]["gaze"]["primary"] == 1
    for now, visitor in ((3.0, 1), (7.1, 2), (11.5, 3)):
        assert rows[now]["addressee"] == visitor
        assert rows[now]["gaze"]["primary"] == visitor
        assert rows[now]["direction"]["reason"] == "assistant_playback"
    assert rows[8.7]["host"] == "interrupted"
    assert rows[10.0]["gaze"]["primary"] == 3 and rows[10.0]["direction"]["track_id"] is None
    assert rows[12.1]["direction"]["reason"] == "overlap"
    assert rows[14.4]["direction"]["reason"] == "offscreen_or_unmatched"
    assert all(not item["gaze"]["movement_eligible"] for item in rows.values())
    assert all(person["role"] != "speaker" for item in rows.values() for person in item["gaze"]["people"])


def test_replay_stationary_speaker_remains_world_aligned_through_head_yaw() -> None:
    """In replay, a stationary speaker stays world-aligned while the head yaws."""
    rows = [row for row in replay() if 1.5 <= row["t"] <= 2.8]
    head_yaws = [row["head_yaw_rad"] for row in rows]
    assert max(head_yaws) - min(head_yaws) > 0.1
    assert {row["direction"]["track_id"] for row in rows} == {1}
    world_yaws = [row["direction"]["world_yaw_rad"] for row in rows]
    assert max(world_yaws) - min(world_yaws) < 0.01


def test_audio_first_requires_current_vad_cluster_and_can_acquire_consistent_face():
    """Audio-first orientation needs a current VAD cluster and can acquire a consistent face."""
    from reachy_mini_conversation_app.attention.speech_direction import acquire_voice_face

    adapter = SpeechDirectionAdapter(reflect=True)
    samples = [_sample(adapter, 10 + i * 0.15, i * 0.1, 0.55, flag=i == 1) for i in range(3)]
    kwargs = {"now": 10.31, "vad": True, "speech_started": 9.95}
    orientation = adapter.propose(samples, {}, **kwargs)
    assert orientation.track_id is None
    assert orientation.orientation_yaw_rad == pytest.approx(0.55)
    assert acquire_voice_face(orientation.orientation_yaw_rad, {4: 0.57}) == 4
    assert acquire_voice_face(orientation.orientation_yaw_rad, {4: -0.57}) is None
    assert acquire_voice_face(orientation.orientation_yaw_rad, {4: 0.57, 5: 0.61}) is None
    assert acquire_voice_face(orientation.orientation_yaw_rad, {4: 0.57, 5: -0.57}) == 4
    visible = adapter.propose(samples, {4: 0.57}, **kwargs)
    assert visible.track_id == 4 and visible.orientation_yaw_rad is None
    assert visible.nearest_face_error_rad == pytest.approx(0.02)
    assert adapter.propose(samples, {}, **kwargs, overlapping=True).orientation_yaw_rad is None
    adapter.reset_observations(10.31)
    assert adapter.propose(samples, {}, **kwargs).orientation_yaw_rad is None


def test_audio_first_does_not_turn_on_unflagged_or_ambiguous_polls():
    """Audio-first orientation does not turn on unflagged or ambiguous polls."""
    adapter = SpeechDirectionAdapter(reflect=True)
    samples = [_sample(adapter, 10 + i * 0.15, 0, 0.55, flag=False) for i in range(3)]
    kwargs = {"now": 10.31, "vad": True, "speech_started": 9.95}
    assert adapter.propose(samples, {}, **kwargs).orientation_yaw_rad is None
    ambiguous = adapter.propose(samples, {1: 0.55, 2: 0.6}, **kwargs)
    assert ambiguous.reason == "ambiguous_faces" and ambiguous.orientation_yaw_rad is None
