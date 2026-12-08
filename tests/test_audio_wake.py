"""A coordinated Follow Voice wake is submitted from audio, not gated on a fresh camera frame."""

import math
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from reachy_mini_conversation_app import people as people_module
from reachy_mini_conversation_app.people import PeopleGaze


def _gaze(audio_orients: bool):
    gaze = PeopleGaze.__new__(PeopleGaze)
    gaze._tracking_publish_lock = threading.RLock()
    gaze._movement_manager = SimpleNamespace(
        audio_orients_wake=audio_orients,
        group_gaze_motion_busy=lambda: False,
        voice_plan_limits=lambda: {},
    )
    wake = SimpleNamespace(world_yaw=math.radians(30), side=None)
    gaze._eligible_wake = lambda _now: wake
    gaze._social_attention = MagicMock()
    gaze._head_feedback = SimpleNamespace(current_sample=lambda _now: SimpleNamespace(yaw=0.0, matrix=np.eye(4)))
    gaze._wake_seek_reason = ""
    gaze._submit_wake_locked = MagicMock()
    return gaze, wake


@pytest.mark.parametrize("audio_orients", [True, False])
def test_audio_wake_submits_without_frame_only_for_coordinated_trial(monkeypatch, audio_orients):
    """An audio wake is submitted without a face frame only when the coordinated trial orients by audio."""
    monkeypatch.setattr(
        people_module,
        "select_group_gaze",
        lambda *_a, **_k: SimpleNamespace(orientation_yaw_rad=0.5),
    )
    gaze, wake = _gaze(audio_orients)
    gaze._try_audio_wake(set())
    if audio_orients:
        gaze._submit_wake_locked.assert_called_once()
        args = gaze._submit_wake_locked.call_args.args
        assert args[0] is wake and args[4] == "audio"
    else:
        gaze._submit_wake_locked.assert_not_called()


def test_audio_wake_still_requires_motor_feedback(monkeypatch):
    """An audio wake is not submitted when head motor feedback is stale."""
    monkeypatch.setattr(
        people_module,
        "select_group_gaze",
        lambda *_a, **_k: SimpleNamespace(orientation_yaw_rad=0.5),
    )
    gaze, _ = _gaze(True)
    gaze._head_feedback = SimpleNamespace(current_sample=lambda _now: None)
    gaze._try_audio_wake(set())
    gaze._submit_wake_locked.assert_not_called()
    assert gaze._wake_seek_reason == "stale_head_feedback"


@pytest.mark.parametrize(
    ("mic_age", "frame_age", "expected"),
    [(6.0, 0.1, True), (2.0, 0.1, False), (6.0, 3.0, False)],
)
def test_microphone_gap_with_live_video_replaces_the_peer(mic_age, frame_age, expected):
    """Video flowing but no robot microphone PCM for 5 s: the shared WebRTC peer is replaced."""
    gaze = PeopleGaze.__new__(PeopleGaze)
    now = 1000.0
    gaze._last_mic_frame_at = now - mic_age
    gaze._last_capture_ok_at = now - frame_age
    gaze._maybe_recover_camera = MagicMock()
    gaze._maybe_recover_microphone(now)
    if expected:
        gaze._maybe_recover_camera.assert_called_once_with(mic_age, reason="sdk_mic_gap")
    else:
        gaze._maybe_recover_camera.assert_not_called()


def test_short_utterance_wakes_while_listening_but_redirect_needs_the_phrase(monkeypatch):
    """STT mangles a lone "Hey Reachy"; a short call-out wakes, but only the phrase redirects tracking."""
    from reachy_mini_conversation_app.attention.voice_attention import is_wake_phrase, match_attention_phrase

    monkeypatch.setenv("REACHY_MINI_WAKE_SHORT_UTTERANCE", "1")
    for heard in ("Here you go.", "hello"):
        match = match_attention_phrase(heard)
        assert match is not None and match.strength == "strong"
        assert not is_wake_phrase(heard)
    assert match_attention_phrase("What is that thing over there?") is None
    assert is_wake_phrase("Hey Reachy, how are you?") and is_wake_phrase("hey richie")
    monkeypatch.setenv("REACHY_MINI_WAKE_SHORT_UTTERANCE", "0")
    assert match_attention_phrase("Here you go.") is None
