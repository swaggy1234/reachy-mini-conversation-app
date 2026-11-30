"""Synthetic DoA timing, spatial evidence, and safety regressions."""

import math
from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pytest

from reachy_mini.utils import create_head_pose
from reachy_mini_conversation_app.attention.doa_shadow import assess_interval
from reachy_mini_conversation_app.attention.doa_history import DoAHistoryBuffer, correlate_doa_for_speech_interval
from reachy_mini_conversation_app.attention.voice_attention import VoiceAttentionBridge
from reachy_mini_conversation_app.attention.voice_orient_policy import evaluate_motor_evidence
from reachy_mini_conversation_app.attention.doa_observation_service import SharedDoAService


def _history(angle: float, flagged: bool = False, count: int = 3) -> DoAHistoryBuffer:
    result = DoAHistoryBuffer()
    for i in range(count):
        result.push(angle_rad=angle, speech_detected=flagged, status="LIVE", mono_ts=10 + i * 0.2)
    return result


def test_expired_interval_cannot_be_swapped_with_arrival_time() -> None:
    """A later speaker's fresh measurement cannot revive an expired utterance."""
    result = correlate_doa_for_speech_interval(
        _history(1.0, True), speech_start_mono=2, speech_end_mono=3, transcript_mono=10.5
    )
    assert result["reason"] == "expired_or_invalid_speech_interval"


def test_short_interval_and_stale_speech_flag_do_not_supply_spatial_evidence() -> None:
    """Stale readings and post-interval flags do not corroborate a short burst."""
    history = _history(1.0, True, count=1)
    history.push(angle_rad=1, speech_detected=True, status="STALE", mono_ts=9.9)
    result = correlate_doa_for_speech_interval(
        history, speech_start_mono=9.8, speech_end_mono=9.95, transcript_mono=10.2
    )
    assert result["speech_sample_count"] == 0 and not result["ok"]


@pytest.mark.parametrize(
    ("angle", "head_yaw", "expected"),
    [
        (0.0, 0.0, math.pi / 2),
        (math.pi / 2, 0.4, 0.4),
        (math.pi, -0.35, -math.pi / 2 - 0.35),
    ],
)
def test_shadow_rotates_head_relative_bearing_once(angle: float, head_yaw: float, expected: float) -> None:
    """World bearing includes the head's existing yaw only once."""
    pose = create_head_pose(yaw=head_yaw, degrees=False).astype(np.float64)
    result = assess_interval(
        _history(angle),
        start=10,
        end=10.5,
        now=10.6,
        head_at_start=pose,
        head_at_end=pose,
        bearings={4: expected, 6: expected + 0.8},
    )
    assert result["world_yaw_rad"] == pytest.approx(expected)
    assert result["candidate_track_id"] == 4
    assert result["reason"] == "vad_stt_supported_shadow_no_firmware_flag"
    assert not result["motor_eligible"]


@pytest.mark.parametrize(
    ("extra", "reason"),
    [
        ({"self_speech": True}, "assistant_playback"),
        ({"overlapping": True}, "overlapping_speech"),
        ({"bearings": {1: 0.01, 2: 0.08}}, "ambiguous_faces"),
        ({"bearings": {1: -0.9}}, "no_matching_face"),
        ({"head_at_end": create_head_pose(yaw=30)}, "head_pose_changed"),
    ],
)
def test_shadow_refuses_uncertain_associations(extra, reason: str) -> None:
    """Conflicting and self-speech inputs never choose a candidate."""
    args = {
        "start": 10,
        "end": 10.5,
        "now": 10.6,
        "head_at_start": np.eye(4),
        "head_at_end": np.eye(4),
        "bearings": {1: 0.0},
    }
    args.update(extra)
    result = assess_interval(_history(math.pi / 2, True), **args)
    assert result["reason"] == reason and result["candidate_track_id"] is None


def test_arrival_only_firmware_flag_cannot_arm_motor(monkeypatch: pytest.MonkeyPatch) -> None:
    """A valid raw flag without same-interval history stays diagnostic."""
    monkeypatch.setenv("REACHY_MINI_VOICE_ATTENTION", "1")
    bridge = VoiceAttentionBridge()
    live = SimpleNamespace(status="LIVE", angle_rad=1.0, speech_detected=True, age_s=0.1)
    event = bridge.observe_transcript(
        "Hey Reachy",
        doa_obs=live,
        now=10_000_000.0,
        speech_start_mono=9_999_999.5,
        speech_end_mono=9_999_999.6,
    )
    assert event is not None and not event.doa_fresh_for_speech
    assert not evaluate_motor_evidence(event)["accepted"]


@pytest.mark.parametrize(
    "payload",
    [
        b'{"angle":1.0,"speech_detected":"false"}',
        b'{"angle":null,"speech_detected":true}',
        b'{"angle":NaN,"speech_detected":true}',
    ],
)
def test_invalid_daemon_payload_does_not_refresh_cache(payload: bytes, monkeypatch: pytest.MonkeyPatch) -> None:
    """Strict JSON type and range checks keep invalid reads out of the live cache."""
    service = SharedDoAService("http://example.invalid/api/state/doa")
    monkeypatch.setattr(service._opener, "open", lambda *args, **kwargs: BytesIO(payload))
    service._poll_once()
    assert service.snapshot().status == "UNAVAILABLE"
    assert not service.snapshot().speech_detected
