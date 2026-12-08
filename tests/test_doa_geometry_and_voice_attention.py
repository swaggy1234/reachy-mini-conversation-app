"""Hardware-free DoA convention + wake-phrase attention dry-run tests."""

from __future__ import annotations
import math

import numpy as np
import pytest

from reachy_mini_conversation_app.attention.doa_history import reset_doa_history_for_tests
from reachy_mini_conversation_app.attention.doa_geometry import (
    DOA_LEFT_RAD,
    DOA_FRONT_RAD,
    DOA_RIGHT_RAD,
    doa_bin,
    doa_degrees,
    world_yaw_from_doa,
    proposed_gaze_payload,
)
from reachy_mini_conversation_app.attention.voice_attention import (
    VoiceAttentionBridge,
    match_attention_phrase,
)
from reachy_mini_conversation_app.attention.doa_observation_service import (
    SharedDoAService,
    reset_shared_doa_services_for_tests,
)


@pytest.fixture(autouse=True)
def _reset() -> None:
    reset_shared_doa_services_for_tests()
    reset_doa_history_for_tests()
    yield
    reset_shared_doa_services_for_tests()
    reset_doa_history_for_tests()


def test_sdk_angle_bins_left_center_right() -> None:
    """SDK DoA angles bin into LEFT, CENTER and RIGHT."""
    assert doa_bin(DOA_LEFT_RAD) == "LEFT"
    assert doa_bin(DOA_FRONT_RAD) == "CENTER"
    assert doa_bin(DOA_RIGHT_RAD) == "RIGHT"
    assert doa_degrees(DOA_FRONT_RAD) == pytest.approx(90.0)


def test_world_yaw_uses_head_rotation() -> None:
    """World yaw from DoA follows the head rotation."""
    # Identity head pose: front DoA → [1,0,0] → world yaw ≈ 0 (atan2(0,1)).
    eye = np.eye(4)
    assert world_yaw_from_doa(DOA_FRONT_RAD, eye) == pytest.approx(0.0, abs=1e-6)
    # Left DoA → [0,1,0] → +π/2; right → [0,-1,0] → −π/2.
    assert world_yaw_from_doa(DOA_LEFT_RAD, eye) == pytest.approx(math.pi / 2, abs=1e-6)
    assert world_yaw_from_doa(DOA_RIGHT_RAD, eye) == pytest.approx(-math.pi / 2, abs=1e-6)


def test_quiet_proposed_gaze_not_ready() -> None:
    """A quiet DoA reading does not produce a motor-ready gaze proposal."""
    g = proposed_gaze_payload(angle_rad=0.2, speech_detected=False, status="LIVE")
    assert g["ready_for_motor"] is False
    assert g["proposed_world_yaw_rad"] is None
    assert g["speech_detected"] is False


def test_phrase_matching_strong_and_context() -> None:
    """Wake phrases match as strong, greetings alone as context, and unrelated words not at all."""
    assert match_attention_phrase("Hey Reachy, how are you?") is not None
    assert match_attention_phrase("Hey Reachy, how are you?").strength == "strong"
    assert match_attention_phrase("Hey, Richie!").strength == "strong"
    assert match_attention_phrase("Hey Luigi").strength == "strong"  # observed STT for "Hey Reachy"
    assert match_attention_phrase("Eight") is None
    assert match_attention_phrase("Hey").strength == "context"
    assert match_attention_phrase("Reachy").strength == "strong"
    assert match_attention_phrase("Richie").strength == "strong"  # a lone name is a call
    assert match_attention_phrase("Hi") is not None
    assert match_attention_phrase("Hi").strength == "context"
    assert match_attention_phrase("the weather is nice") is None
    # Avoid naive substring: "breachyard" should not match as whole-word Reachy.
    assert match_attention_phrase("breachyard") is None


def test_signed_yaw_left_is_positive_right_is_negative() -> None:
    """RIGHT must not flip to LEFT: world yaw signs are opposite at identity pose."""
    eye = np.eye(4)
    left_yaw = world_yaw_from_doa(DOA_LEFT_RAD, eye)
    right_yaw = world_yaw_from_doa(DOA_RIGHT_RAD, eye)
    front_yaw = world_yaw_from_doa(DOA_FRONT_RAD, eye)
    assert left_yaw > 0.5
    assert right_yaw < -0.5
    assert abs(front_yaw) < 0.05
    assert left_yaw == pytest.approx(-right_yaw, abs=1e-6)


def test_voice_orient_motors_flag_default_off(monkeypatch: pytest.MonkeyPatch) -> None:
    """Voice orient motors are disabled unless their env var is set."""
    from reachy_mini_conversation_app.attention.voice_attention import (
        voice_orient_motors_enabled,
    )

    monkeypatch.delenv("REACHY_MINI_VOICE_ORIENT_MOTORS", raising=False)
    assert voice_orient_motors_enabled() is False
    monkeypatch.setenv("REACHY_MINI_VOICE_ORIENT_MOTORS", "1")
    assert voice_orient_motors_enabled() is True


def test_voice_attention_offscreen_dry_run(monkeypatch: pytest.MonkeyPatch) -> None:
    """An off-screen wake produces a dry-run voice attention event."""
    monkeypatch.setenv("REACHY_MINI_VOICE_ATTENTION", "1")
    svc = SharedDoAService("http://127.0.0.1:9/api/state/doa")
    svc.inject_for_tests(angle_rad=0.2, speech_detected=True, ok=True)
    obs = svc.snapshot()
    bridge = VoiceAttentionBridge()
    event = bridge.observe_transcript(
        "Hey Reachy!",
        doa_obs=obs,
        visible_track_ids=[],
        head_pose_4x4=np.eye(4),
        idle=True,
    )
    assert event is not None
    assert event.target_kind == "offscreen_voice"
    assert event.doa_fresh_for_speech is False  # no VAD interval in this diagnostic-only fixture
    assert event.doa_bin == "LEFT"
    assert event.proposed_world_yaw_rad is not None


def test_stale_doa_does_not_create_offscreen_target(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stale DoA does not create an off-screen target."""
    monkeypatch.setenv("REACHY_MINI_VOICE_ATTENTION", "1")
    svc = SharedDoAService("http://127.0.0.1:9/api/state/doa", stale_after_s=0.2)
    svc.inject_for_tests(
        angle_rad=0.2,
        speech_detected=True,
        ok=True,
        received_mono=__import__("time").monotonic() - 2.0,
    )
    obs = svc.snapshot()
    assert obs.status == "STALE"
    bridge = VoiceAttentionBridge()
    event = bridge.observe_transcript("Hey Reachy", doa_obs=obs, visible_track_ids=[])
    assert event is not None
    assert event.target_kind == "none"
    assert event.doa_fresh_for_speech is False


def test_diagnostics_mark_historical_speech_not_current() -> None:
    """Diagnostics mark a past speech reading as historical, not current."""
    svc = SharedDoAService("http://127.0.0.1:9/api/state/doa")
    svc.inject_for_tests(angle_rad=1.0, speech_detected=True, ok=True)
    svc.inject_for_tests(angle_rad=1.0, speech_detected=False, ok=True)
    diag = svc.snapshot().diagnostics()
    assert diag["speech_detected"] is False
    assert diag["last_speech_is_current"] is False
    assert diag["last_speech_angle_rad"] == pytest.approx(1.0)
    assert diag["localization_confidence"] is None


@pytest.mark.parametrize(
    ("text", "strength"),
    [
        ("Hey Reachy", "strong"),
        ("hey richie", "strong"),
        ("Hey Richey.", "strong"),
        ("Hi Reachy", "strong"),
        # Operator decision (2026-12-06): every observed rendering of "Hey Reachy" wakes.
        ("Heritage.", None),
        ("Harry G.", "strong"),
        ("Hey Ricky", "strong"),
        ("Hey Reggie.", "strong"),
        ("Perry Chi", "strong"),
        ("I love our heritage.", None),
        ("Ricky is here", None),
        ("Richie is late", None),
    ],
)
def test_observed_wireless_stt_wake_aliases_are_address_or_whole_utterance_only(text, strength):
    """Only "Hey Reachy" / "Hey Richie" wake; other mishearings and ordinary speech do not."""
    from reachy_mini_conversation_app.attention.voice_attention import match_attention_phrase

    match = match_attention_phrase(text)
    assert (match.strength if match is not None else None) == strength


def test_every_observed_rendering_of_hey_reachy_wakes() -> None:
    """Every observed STT rendering of "Hey Reachy" is recognised as a wake."""
    from reachy_mini_conversation_app.attention.voice_attention import is_wake_phrase, strip_wake_prefix

    heard = (
        "Hey Richie.",
        "Hey Ricky.",
        "Hey RG.",
        "Hey Luigi.",
        "Harry G.",
        "Harry, gee",
        "her reggie",
        "Every G",
        "Perry Chi",
        "Energy.",
        "Richie.",
        "黑人机。",
        "Hi Reachy",
        "Hello, Ritchie!",
        "Hay Reechy",
        "okay reachy what's up",
        "Hey Reggie, tell them about the lab",
        "Hey, Reg.",
        "Hey, Lu Jing.",
        "Hey, Rachie",
        "Hey Roachie",
        "Hi Reechee",
    )
    for text in heard:
        assert is_wake_phrase(text), text
    for text in (
        "a rich person",
        "I reached the lab",
        "Ricky hello",
        "tell Richie hello",
        "energy is important for robots",
        "the weather is nice",
    ):
        assert not is_wake_phrase(text), text
    assert (
        strip_wake_prefix("Hey Ricky, can you tell them about the PARCS lab?")
        == "can you tell them about the PARCS lab?"
    )
    assert strip_wake_prefix("Harry G.") == ""
    assert strip_wake_prefix("A robot arm") is None
