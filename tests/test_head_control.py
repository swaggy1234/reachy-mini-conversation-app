"""Behavioral checks for tracking trajectories without robot hardware."""

import math

import pytest

from reachy_mini_conversation_app.head_control import TrackingAxis, TrackingSettings


@pytest.mark.parametrize("dt", [0.01, 1 / 60, 0.025])
def test_step_response_respects_speed_and_acceleration(dt: float) -> None:
    """A sudden target change must produce a bounded, convergent trajectory."""
    settings = TrackingSettings()
    axis = TrackingAxis(settings, settings.yaw_limit)
    last_position = last_velocity = 0.0
    for _ in range(round(5 / dt)):
        position = axis.step(0.5, dt)
        velocity = (position - last_position) / dt
        assert abs(velocity) <= settings.max_speed + 1e-9
        assert abs(velocity - last_velocity) <= settings.max_acceleration * dt + 1e-9
        assert -0.01 <= position <= 0.55
        last_position, last_velocity = position, velocity
    assert abs(position - 0.5) < 0.025


def test_stale_input_decelerates_then_holds() -> None:
    """Lost detections cannot leave the robot integrating an old error."""
    settings = TrackingSettings(ki=0.2)
    axis = TrackingAxis(settings, settings.yaw_limit)
    for _ in range(30):
        axis.step(0.8, 0.01)
    previous_velocity = axis.velocity
    for _ in range(100):
        axis.step(None, 0.01)
        assert abs(axis.velocity - previous_velocity) <= settings.max_acceleration * 0.01 + 1e-9
        previous_velocity = axis.velocity
    position = axis.position
    assert axis.step(None, 0.01) == position
    assert axis.velocity == 0


def test_long_control_stall_does_not_catch_up() -> None:
    """A delayed tick cannot cause a large accumulated movement."""
    axis = TrackingAxis(TrackingSettings(), 0.9)
    for _ in range(20):
        axis.step(0.5, 0.01)
    previous_position = axis.position
    axis.step(0.5, 5.0)
    assert abs(axis.position - previous_position) <= 0.6 * 0.05


def test_target_switch_preserves_velocity_and_clears_integral() -> None:
    """Changing people must not cause a velocity jump or retain accumulated error."""
    settings = TrackingSettings(ki=0.5)
    axis = TrackingAxis(settings, 0.9)
    for _ in range(100):
        axis.step(0.4, 0.01)
    velocity = axis.velocity
    position = axis.position
    axis.clear_error()
    assert axis.velocity == velocity
    assert axis.position == position
    axis.step(-0.4, 0.01)
    assert abs(axis.velocity - velocity) <= settings.max_acceleration * 0.01 + 1e-9


def test_unreachable_target_does_not_wind_up() -> None:
    """A saturated target must not delay reversal through integral windup."""
    axis = TrackingAxis(TrackingSettings(ki=0.5), 0.45)
    for _ in range(2000):
        assert axis.step(10.0, 0.01) <= 0.45
    for _ in range(100):
        axis.step(0.0, 0.01)
    assert axis.position < 0.2


def test_initial_pose_outside_tracking_range_does_not_snap() -> None:
    """Reacquiring from a gesture should start at its ending pose."""
    axis = TrackingAxis(TrackingSettings(), 0.45)
    axis.reset(0.7)
    position = axis.step(0.0, 0.01)
    assert 0.699 < position <= 0.7


def test_motion_brakes_before_angle_limit() -> None:
    """Even a high gain must not reach the travel limit at speed."""
    settings = TrackingSettings(kp=20.0, filter_tau=0.0, deadzone=0.0)
    axis = TrackingAxis(settings, 0.45)
    previous_velocity = 0.0
    for _ in range(300):
        axis.step(2.0, 0.01)
        assert abs(axis.velocity - previous_velocity) <= settings.max_acceleration * 0.01 + 1e-9
        assert axis.position <= 0.45
        previous_velocity = axis.velocity
    assert abs(axis.position - 0.45) < 0.001


@pytest.mark.parametrize("value", [-1.0, math.nan, math.inf])
def test_invalid_settings_are_rejected(value: float) -> None:
    """Nonfinite or negative gains must not enter the control loop."""
    with pytest.raises(ValueError):
        TrackingSettings(kp=value)
