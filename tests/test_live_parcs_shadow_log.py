"""Offline checks for the operator's shadow preflight recorder."""

import json
from queue import SimpleQueue
from threading import Event

import pytest

from scripts import live_parcs_shadow as monitor


@pytest.fixture
def sdk_shadow():
    """Return an overlay payload in SDK-fed PARCS shadow mode."""
    return {
        "source": "sdk_get_frame",
        "frame_id": 9,
        "camera_age": 0.02,
        "tracks": [{"id": 1, "stale": True}],
        "multiparty": {
            "speech_direction": {"track_id": 1},
            "detected_speaker_id": 1,
            "social": {"primary": 2},
            "social_proposal": {"target": 1, "reason": "arrival_group_center"},
            "parcs_host": {"state": "off", "visit_phase": "waiting"},
            "gaze_mode": "off",
            "dry_run": True,
            "group_gaze_enabled": False,
            "speech_direction_motors": False,
            "capture_timestamp_mono": 10.0,
        },
    }


def test_logger_accepts_idle_arrival_and_cooldown_but_rejects_motion(sdk_shadow):
    """The logger accepts idle, arrival and cooldown phases but rejects motion-owning gaze modes."""
    assert monitor.live_shadow(sdk_shadow)
    sdk_shadow["multiparty"]["parcs_host"]["visit_phase"] = "cooldown"
    assert monitor.live_shadow(sdk_shadow)
    sdk_shadow["multiparty"]["gaze_mode"] = "face"
    assert not monitor.live_shadow(sdk_shadow)


def test_stalled_samples_keep_proposal_but_are_excluded_from_attribution(sdk_shadow):
    """Stalled camera samples keep the proposal but are excluded from attribution."""
    fresh = monitor.observation(sdk_shadow, [1], 10.1, 0.02)
    assert fresh["detector_agreement"] == "match"
    assert fresh["proposed_gaze"] == 1
    assert fresh["face_tracks"] == [{"id": 1, "stale_box": True}]
    stale = monitor.observation(sdk_shadow, [1], 10.5, 0.5)
    assert stale["camera_stalled"]
    assert stale["direction_agreement"] == "stale_observation"


@pytest.mark.asyncio
async def test_audio_observer_keeps_final_transcript_and_one_nonzero_level(monkeypatch):
    """The audio observer keeps the final transcript and one non-zero level."""
    stop = Event()
    queue = SimpleQueue()
    messages = iter(
        [
            {"method": "conversation.activity", "params": {"reason": "user_speech_started"}},
            {"method": "conversation.level", "params": {"role": "user", "rms": 0.2}},
            {"method": "conversation.level", "params": {"role": "user", "rms": 0.3}},
            {"method": "conversation.transcript", "params": {"role": "user", "text": "Hi", "final": True}},
        ]
    )

    class Socket:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            pass

        async def recv(self):
            message = next(messages, None)
            if message is None:
                stop.set()
            return json.dumps(message or {})

    monkeypatch.setattr(monitor.websockets, "connect", lambda *args, **kwargs: Socket())
    await monitor.monitor_audio("ws://test", stop, queue)
    assert [queue.get()[0] for _ in range(queue.qsize())] == [
        "audio_observer_connected",
        "audio_activity",
        "nonzero_audio_level",
        "final_transcript",
    ]
