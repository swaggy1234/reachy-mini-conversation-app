"""Exercise off-camera wake ownership without using a camera or robot."""

from reachy_mini_conversation_app.attention.wake_behavior import GazePhase, WakeRequest, WakeBehavior


def test_one_wake_expires_and_cannot_be_replayed_after_cancellation() -> None:
    """Keep the one-turn latch over cancellation and reject a prior media epoch."""
    behavior = WakeBehavior()
    wake = WakeRequest(10.0, 11.0, -1.0, 9.0, -1, 9.9)
    behavior.set_wake(wake)
    assert behavior.eligible(now=11.1, turn_started=10.0, reconnect_at=9.0, permitted=True) is wake
    assert behavior.eligible(now=11.1, turn_started=10.0, reconnect_at=10.1, permitted=True) is None
    assert behavior.eligible(now=11.7, turn_started=10.0, reconnect_at=9.0, permitted=True) is None
    assert behavior.eligible(now=11.1, turn_started=10.0, reconnect_at=9.0, permitted=False) is None
    assert behavior.begin_acquisition(wake, 11.2).caller_bearing is None
    behavior.cancel()
    behavior.set_wake(wake)
    assert behavior.eligible(now=11.3, turn_started=10.0, reconnect_at=9.0, permitted=True) is None


def test_camera_grace_cannot_extend_localized_speech_or_cross_media_recovery() -> None:
    """Reject an old bearing even if the camera comes back within its own grace period."""
    behavior = WakeBehavior()
    from reachy_mini_conversation_app.attention.doa_shadow import INTERVAL_LOOKBACK_S

    limit = 10.0 + INTERVAL_LOOKBACK_S  # Speech started at 10.0; the camera grace (to 20.0) cannot extend it.
    wake = WakeRequest(10.4, 12.8, -1.0, 9.0, None, 10.0, 20.0)
    behavior.set_wake(wake)
    assert behavior.eligible(now=limit - 0.05, turn_started=10.4, reconnect_at=9.0, permitted=True) is wake
    assert behavior.eligible(now=limit - 0.05, turn_started=10.4, reconnect_at=10.2, permitted=True) is None
    assert behavior.eligible(now=limit + 0.05, turn_started=10.4, reconnect_at=9.0, permitted=True) is None


def test_search_has_a_deadline_and_a_new_camera_epoch_expires_it() -> None:
    """Report physical phases from worker execution and current acquisition evidence."""
    behavior = WakeBehavior()
    wake = WakeRequest(10.0, 11.0, -1.0, 9.0, None, 9.9)
    options = {
        "enabled": True,
        "fault": False,
        "orienting": False,
        "tracking": False,
        "now": 11.4,
        "acquisition_seconds": 2.0,
    }
    assert behavior.phase(**options) is GazePhase.IDLE
    assert behavior.phase(**(options | {"orienting": True})) is GazePhase.ORIENTING
    behavior.begin_acquisition(wake, 11.2)
    assert behavior.acquisition_for(10.0, 9.0, 11.1) is None
    assert behavior.phase(**options) is GazePhase.SEARCHING
    assert behavior.phase(**(options | {"tracking": True})) is GazePhase.TRACKING
    assert behavior.phase(**(options | {"fault": True, "tracking": True})) is GazePhase.FAULT
    assert behavior.phase(**(options | {"enabled": False})) is GazePhase.OFF
    assert behavior.phase(**(options | {"now": 13.3})) is GazePhase.IDLE
    assert behavior.acquisition_for(10.0, 11.3, 11.4) is None
