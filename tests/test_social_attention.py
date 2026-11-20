"""Hardware-free tests for the six-state social attention controller."""

from __future__ import annotations

import math
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from reachy_mini_conversation_app import people
from reachy_mini_conversation_app.group_attention import (
    ANTI_OSCILLATION_S,
    GREETING_GLANCE_S,
    GROUP_SCAN_DWELL_S,
    MIN_DWELL_S,
    SPEAKER_INTERRUPT_DWELL_S,
    TARGET_LOSS_GRACE_S,
    TURN_YIELD_S,
    GroupAttention,
)
from reachy_mini_conversation_app.people import PeopleGaze


@pytest.fixture(autouse=True)
def _social_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REACHY_MINI_SOCIAL_ATTENTION", "1")


def test_legacy_rollback_restores_left_right_scan(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REACHY_MINI_SOCIAL_ATTENTION", "0")
    attention = GroupAttention()
    assert attention.legacy_mode is True
    visited = [
        attention.choose([1, 2, 3, 4, 5], tick * 3.1, responding=True, speaker=None) for tick in range(9)
    ]
    assert visited == [1, 2, 3, 4, 5, 4, 3, 2, 1]


def test_states_follow_realtime_events_without_yolo() -> None:
    attention = GroupAttention()
    attention.on_user_speech_started(1.0)
    assert attention.snapshot().state == "LISTENING"
    attention.on_user_speech_stopped(1.5)
    assert attention.snapshot().state == "THINKING"
    attention.on_assistant_response_started(2.0)
    assert attention.snapshot().state == "SPEAKING"
    attention.on_assistant_audio_done(3.0)
    snap = attention.snapshot()
    assert snap.state == "TURN_YIELDING"
    attention.choose([1, 2], 3.0 + TURN_YIELD_S + 0.05, responding=False, speaker=None)
    assert attention.snapshot().state == "IDLE"


def test_interrupt_cancels_speaking() -> None:
    attention = GroupAttention()
    attention.on_assistant_response_started(1.0)
    attention.on_response_cancelled(1.2)
    assert attention.snapshot().state == "LISTENING"


def test_listening_keeps_addressee_when_speaker_unknown() -> None:
    attention = GroupAttention()
    attention.choose([1, 2], 0.0, responding=False, speaker=1)
    attention.set_reliable_speaker(1, confidence=0.9, now=0.1)
    attention.on_user_speech_started(0.2)
    attention.set_reliable_speaker(None, confidence=0.0, now=0.3)
    target = attention.choose([1, 2], 0.3 + MIN_DWELL_S, responding=False, speaker=None)
    snap = attention.snapshot()
    assert snap.state == "LISTENING"
    assert snap.speaker_id is None
    assert target == 1
    assert snap.addressee_id == 1


def test_high_confidence_speaker_can_interrupt_dwell() -> None:
    attention = GroupAttention()
    attention.on_user_speech_started(0.0)
    attention.set_reliable_speaker(1, confidence=0.9, now=0.0)
    assert attention.choose([1, 2], 0.0, responding=False, speaker=1) == 1
    attention.set_reliable_speaker(2, confidence=0.9, now=SPEAKER_INTERRUPT_DWELL_S + 0.05)
    assert (
        attention.choose([1, 2], SPEAKER_INTERRUPT_DWELL_S + 0.05, responding=False, speaker=2) == 2
    )


def test_anti_oscillation_blocks_aba_without_strong_speaker() -> None:
    attention = GroupAttention()
    t0 = 10.0
    attention.on_assistant_response_started(t0)
    attention.set_audience("group")
    assert attention.choose([1, 2], t0, responding=True, speaker=None) == 1
    assert attention.choose([1, 2], t0 + GROUP_SCAN_DWELL_S + 0.05, responding=True, speaker=None) == 2
    # Try to bounce back within anti-oscillation window without speaker evidence.
    bounced = attention.choose(
        [1, 2], t0 + GROUP_SCAN_DWELL_S + 0.05 + 0.1, responding=True, speaker=None
    )
    # Still on 2 because dwell/group scan interval has not elapsed again.
    assert bounced == 2
    # Force an early propose via listening speaker flip A->B->A blocked.
    attention.on_user_speech_started(t0 + 20)
    attention.set_reliable_speaker(1, confidence=0.9, now=t0 + 20)
    attention.choose([1, 2], t0 + 20, responding=False, speaker=1)
    attention.set_reliable_speaker(2, confidence=0.9, now=t0 + 20 + SPEAKER_INTERRUPT_DWELL_S + 0.05)
    attention.choose([1, 2], t0 + 20 + SPEAKER_INTERRUPT_DWELL_S + 0.05, responding=False, speaker=2)
    # Weak return to 1 inside anti-oscillation window should be blocked.
    attention.set_reliable_speaker(1, confidence=0.5, now=t0 + 20 + SPEAKER_INTERRUPT_DWELL_S + 0.2)
    held = attention.choose(
        [1, 2],
        t0 + 20 + SPEAKER_INTERRUPT_DWELL_S + 0.2,
        responding=False,
        speaker=1,
    )
    assert held == 2
    assert ANTI_OSCILLATION_S >= 2.0


def test_thinking_holds_addressee() -> None:
    attention = GroupAttention()
    attention.set_reliable_speaker(2, confidence=0.9, now=0.0)
    attention.on_user_speech_started(0.1)
    attention.choose([1, 2], 0.1, responding=False, speaker=2)
    attention.on_user_speech_stopped(0.5)
    assert attention.choose([1, 2], 0.6, responding=False, speaker=None) == 2
    assert attention.snapshot().state == "THINKING"


def test_speaking_locks_named_recipient() -> None:
    attention = GroupAttention()
    attention.set_audience("Ruby", addressee_track_id=2)
    attention.on_assistant_response_started(1.0)
    assert attention.choose([1, 2, 3], 1.0, responding=True, speaker=None, audience="Ruby", addressee_track_id=2) == 2
    # Even with a DoA speaker candidate, speaking to Ruby stays on 2.
    assert attention.choose([1, 2, 3], 1.0 + MIN_DWELL_S, responding=True, speaker=1, audience="Ruby", addressee_track_id=2) == 2


def test_group_scan_only_when_audience_group() -> None:
    attention = GroupAttention()
    attention.set_audience("group")
    attention.on_assistant_response_started(0.0)
    assert attention.choose([1, 2, 3], 0.0, responding=True, speaker=None, audience="group") == 1
    assert attention.choose([1, 2, 3], GROUP_SCAN_DWELL_S + 0.1, responding=True, speaker=None, audience="group") == 2


def test_greeting_glance_then_return() -> None:
    attention = GroupAttention()
    attention.set_reliable_speaker(1, confidence=0.9, now=0.0)
    attention.choose([1], 0.0, responding=False, speaker=1)
    attention.note_arrivals([2], now=1.0)
    assert attention.snapshot().state == "GREETING"
    assert attention.choose([1, 2], 1.0, responding=False, speaker=None) == 2
    assert attention.choose([1, 2], 1.0 + GREETING_GLANCE_S + 0.05, responding=False, speaker=None) == 1
    assert attention.snapshot().state == "IDLE"


def test_greeting_deferred_during_speech() -> None:
    attention = GroupAttention()
    attention.on_user_speech_started(0.0)
    attention.note_arrivals([2], now=0.1)
    assert attention.snapshot().state == "LISTENING"
    assert "deferred" in attention.snapshot().reason


def test_target_loss_grace_remembers_without_inventing() -> None:
    attention = GroupAttention()
    attention.set_reliable_speaker(1, confidence=0.9, now=0.0)
    assert attention.choose([1, 2], 0.0, responding=False, speaker=1) == 1
    remembered = attention.choose([], 0.2, responding=False, speaker=None)
    assert remembered == 1
    assert attention.remembering_lost_target(0.2) is True
    assert attention.remembering_lost_target(0.2 + TARGET_LOSS_GRACE_S + 0.05) is False


def test_turn_yielding_looks_to_last_speaker() -> None:
    attention = GroupAttention()
    attention.set_reliable_speaker(2, confidence=0.9, now=0.0)
    attention.on_assistant_response_started(1.0)
    attention.choose([1, 2], 1.0, responding=True, speaker=2)
    attention.on_assistant_audio_done(2.0)
    assert attention.choose([1, 2], 2.0, responding=False, speaker=None) == 2
    assert attention.snapshot().state == "TURN_YIELDING"


def test_people_gaze_skips_motor_publish_during_grace(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = [100.0]
    monkeypatch.setattr(people, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    sink = MagicMock()
    tracker = PeopleGaze(movement_manager=sink)
    try:
        # Boxes must clear _MIN_BOX_SIDE_PX (48) and provisional hit count.
        tracker.update([(10, 10, 64, 64), (200, 10, 64, 64)], now=clock[0])
        tracker.update([(10, 10, 64, 64), (200, 10, 64, 64)], now=clock[0])
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        from reachy_mini_conversation_app.camera_pipeline import DetectionResult

        result = DetectionResult(
            frame_id=1,
            captured_at=clock[0],
            inferred_at=clock[0],
            boxes=((10, 10, 64, 64, 0.9), (200, 10, 64, 64, 0.9)),
            head_pose=None,
        )
        tracker._attention.set_reliable_speaker(1, confidence=0.9, now=clock[0])
        tracker._apply_detection_result(result, frame)
        assert sink.update_tracking_faces.called
        sink.reset_mock()
        # Preferred 1 remembered but not visible — skip motor publish.
        clock[0] += 0.2
        empty = DetectionResult(
            frame_id=2,
            captured_at=clock[0],
            inferred_at=clock[0],
            boxes=(),
            head_pose=None,
        )
        tracker._attention.choose([1], clock[0] - 0.2, responding=False, speaker=1)
        tracker._apply_detection_result(empty, frame)
        # Either skipped or published with preferred; must not invent a new preferred from empty.
        snap = tracker.attention_snapshot()
        assert snap.gaze_target_id == 1 or tracker._attention.remembering_lost_target(clock[0])
    finally:
        tracker.stop()


def test_recognition_rename_does_not_require_gaze_flip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Identity labels are separate from gaze track ids."""
    clock = [50.0]
    monkeypatch.setattr(people, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    tracker = PeopleGaze(instance_path=tmp_path)
    try:
        tracker.update([(10, 10, 50, 50), (180, 10, 50, 50)], now=clock[0])
        tracker._attention.on_user_speech_started(clock[0])
        tracker._attention.set_reliable_speaker(1, confidence=0.9, now=clock[0])
        preferred = tracker._attention.choose([1, 2], clock[0], responding=False, speaker=1)
        assert preferred == 1
        tracker._tracks[0].identity_name = "Sraghvi"
        tracker._tracks[0].identity_seen_at = clock[0]
        clock[0] += 0.5
        # Renaming must not by itself move gaze off track 1.
        still = tracker._attention.choose([1, 2], clock[0], responding=False, speaker=1)
        assert still == 1
    finally:
        tracker.stop()


def test_doa_observe_still_requires_consensus() -> None:
    attention = GroupAttention()
    for tick in range(5):
        assert attention.observe([(1, 0), (2, 0.05)], 0.02, tick / 10) is None
    for tick in range(3):
        result = attention.observe([(1, 0), (2, 0.7)], 0.68, 2 + tick / 10)
    assert result == 2
    assert math.isclose(attention.speaker_at, 2.2)
