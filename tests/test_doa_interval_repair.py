"""Synthetic DoA timing, spatial evidence, and safety regressions."""

import math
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
    monkeypatch.setattr(service, "_fetch", lambda: payload)
    service._poll_once()
    assert service.snapshot().status == "UNAVAILABLE"
    assert not service.snapshot().speech_detected


def test_single_speech_flag_seeds_consistent_vad_cluster():
    """A single speech flag seeds a consistent VAD cluster, and an outlier makes it unstable."""
    history = DoAHistoryBuffer()
    for stamp, angle, flagged in [(1.1, 1.19, False), (1.3, 1.20, True), (1.5, 1.21, False)]:
        history.push(angle_rad=angle, speech_detected=flagged, status="LIVE", mono_ts=stamp)
    options = {
        "start": 1,
        "end": 1.6,
        "now": 1.7,
        "head_at_start": np.eye(4),
        "head_at_end": np.eye(4),
        "bearings": {},
    }
    result = assess_interval(history, **options)
    assert result["speech_flag_count"] == 1
    assert result["direction_sample_count"] == 3
    assert "world_yaw_rad" in result
    history.push(angle_rad=2.5, speech_detected=False, status="LIVE", mono_ts=1.55)
    assert assess_interval(history, **options)["reason"] == "unstable_direction"


@pytest.mark.parametrize(
    ("raw_angles", "flagged_indices", "expected_side"),
    [
        ((15, 33, 60), (1,), -1),
        ((15, 33, 60), (0, 2), -1),
        ((120, 147, 165), (1,), 1),
        ((15, 33, 125), (1,), None),
        ((15, 33, 85), (1,), None),
        ((15, 33, 60), (), -1),
        ((15, 33, 85), (), None),
        ((15, 33, 125), (), None),
        ((165, 147, 120), (), 1),
        ((25, 30, 32, 40, 83), (2,), -1),
        ((25, 30, 32, 40, 83), (4,), None),
        ((25, 30, 32, 40, 91), (2,), None),
    ],
)
def test_wide_wake_interval_only_supplies_a_side_when_all_samples_agree(raw_angles, flagged_indices, expected_side):
    """Require same-side speech support even when a near-center poll abstains."""
    history = DoAHistoryBuffer()
    for index, raw in enumerate(raw_angles):
        history.push(
            angle_rad=math.radians(raw),
            speech_detected=index in flagged_indices,
            status="LIVE",
            mono_ts=1.1 + index * 0.2,
        )
    result = assess_interval(
        history,
        start=1.0,
        end=1.95,
        now=2.0,
        head_at_start=np.eye(4),
        head_at_end=np.eye(4),
        bearings={},
        reflect=True,
    )
    assert result.get("wake_side") == expected_side
    assert result["reason"] == ("speech_side_supported" if expected_side is not None else "unstable_direction")
    assert "world_yaw_rad" not in result
    assert result["candidate_track_id"] is None


@pytest.mark.parametrize(("raw_deg", "head_yaw_deg", "expected_deg"), [(144, 2.2, 56.2), (40, 0, -50), (33, 0, -57)])
def test_recorded_wireless_side_readings_replay_through_reflection(raw_deg, head_yaw_deg, expected_deg) -> None:
    """The stationary left and right readings reverse exactly once under reflection."""
    pose = create_head_pose(yaw=head_yaw_deg, degrees=True).astype(np.float64)
    observation = {
        "start": 10.0,
        "end": 10.5,
        "now": 10.6,
        "head_at_start": pose,
        "head_at_end": pose,
        "bearings": {1: math.radians(expected_deg)},
    }
    history = _history(math.radians(raw_deg), flagged=True)
    raw = assess_interval(history, **observation)
    reflected = assess_interval(history, reflect=True, **observation)
    assert raw["candidate_track_id"] is None
    assert reflected["candidate_track_id"] == 1
    assert reflected["angle_rad"] == pytest.approx(math.radians(raw_deg))
    assert reflected["world_yaw_rad"] == pytest.approx(math.radians(expected_deg))


@pytest.mark.parametrize(
    ("polls", "expected_deg"),
    [
        # 2026-12-06 11:44:31: two agreeing speech-flagged polls and one stray room echo (~108°).
        ([(110.0, False), (38.0, True), (35.0, True), (35.0, False), (108.0, True)], 36.5),
        # 11:44:52: speech-flagged polls scattered (35/75/110): no majority, still rejected.
        ([(68.0, False), (35.0, True), (89.0, False), (75.0, True), (75.0, False), (110.0, True)], None),
    ],
)
def test_a_majority_of_speech_flagged_polls_outvotes_a_stray_echo(polls, expected_deg):
    """A majority of speech-flagged polls outvotes a stray echo."""
    history = DoAHistoryBuffer()
    for index, (deg, flagged) in enumerate(polls):
        history.push(angle_rad=math.radians(deg), speech_detected=flagged, status="LIVE", mono_ts=1.1 + index * 0.2)
    result = assess_interval(
        history,
        start=1.0,
        end=1.1 + len(polls) * 0.2,
        now=2.5,
        head_at_start=np.eye(4),
        head_at_end=np.eye(4),
        bearings={},
    )
    if expected_deg is None:
        assert result["reason"] == "unstable_direction" and "world_yaw_rad" not in result
    else:
        assert result["direction_sample_count"] == 2
        assert math.degrees(result["angle_rad"]) == pytest.approx(38.0) or math.degrees(
            result["angle_rad"]
        ) == pytest.approx(35.0)
        assert "world_yaw_rad" in result


def test_speech_interval_correlation_drops_a_stray_echo_by_majority():
    """Speech interval correlation drops a stray echo by majority."""
    history = DoAHistoryBuffer()
    for index, (deg, flagged) in enumerate([(110.0, False), (38.0, True), (35.0, True), (35.0, False), (108.0, True)]):
        history.push(angle_rad=math.radians(deg), speech_detected=flagged, status="LIVE", mono_ts=10.1 + index * 0.2)
    result = correlate_doa_for_speech_interval(
        history, speech_start_mono=10.0, speech_end_mono=11.1, transcript_mono=11.3
    )
    assert result["reason"] == "doa_matched_speech_interval" and result["speech_sample_count"] == 2
    assert result["angle_span_rad"] <= math.radians(10)  # Passes the 0.7 rad consistency gate.


@pytest.mark.parametrize("stale_deg", [75.0, 90.0])
def test_held_angle_before_first_speech_flag_does_not_veto_a_clear_wake(stale_deg):
    """Live 12:33:55: the array held 75° from earlier sound, then flagged the caller at 130°."""
    import math

    import numpy as np

    from reachy_mini_conversation_app.attention.doa_shadow import assess_interval

    history = DoAHistoryBuffer()
    for i in range(8):  # The array held the previous sound's angle before the caller spoke.
        history.push(angle_rad=math.radians(stale_deg), speech_detected=False, status="LIVE", mono_ts=97.0 + 0.4 * i)
    polls = [(stale_deg, False), (130.0, True), (130.0, False), (130.0, False), (130.0, False), (130.0, False)]
    for i, (deg, flag) in enumerate(polls):
        history.push(angle_rad=math.radians(deg), speech_detected=flag, status="LIVE", mono_ts=100.116 + 0.25 * i)
    result = assess_interval(
        history, start=100.0, end=101.5, now=101.6, head_at_start=np.eye(4), head_at_end=np.eye(4), bearings={}
    )
    assert result["reason"] != "unstable_direction"
    assert result["head_relative_yaw_rad"] == pytest.approx(math.radians(-40))


def test_unflagged_angle_after_speech_still_counts_against_stability():
    """An unflagged angle after speech still counts against direction stability."""
    import math

    import numpy as np

    from reachy_mini_conversation_app.attention.doa_shadow import assess_interval

    history = DoAHistoryBuffer()
    polls = [(130.0, True), (130.0, False), (40.0, False), (40.0, False), (130.0, False)]
    for i, (deg, flag) in enumerate(polls):
        history.push(angle_rad=math.radians(deg), speech_detected=flag, status="LIVE", mono_ts=100.1 + 0.25 * i)
    result = assess_interval(
        history, start=100.0, end=101.5, now=101.6, head_at_start=np.eye(4), head_at_end=np.eye(4), bearings={}
    )
    assert result["reason"] == "unstable_direction"


def test_long_segment_is_narrowed_to_the_wake_phrase():
    """Live 15:33:09: background talk merged with "Hey Richie" into one 10.6 s VAD segment."""
    from reachy_mini_conversation_app.people import _wake_phrase_window

    text = "there are so many teams and Kansas City made a bunch of trades this year, hey, richie"
    a, b = _wake_phrase_window(text, 100.0, 110.6)
    assert 108.0 < a < b <= 110.6 and b - a <= 3.5
    a, b = _wake_phrase_window(
        "Hey Reachy, can you tell them about the PARCS lab and its projects please", 100.0, 106.0
    )
    assert a == 100.0 and b < 102.5
    assert _wake_phrase_window("Hey Reachy", 100.0, 101.5) == (100.0, 101.5)
