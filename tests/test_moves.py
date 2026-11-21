import math
import time
import threading
from unittest.mock import MagicMock
from collections.abc import Callable

import numpy as np
import pytest

from reachy_mini.utils import create_head_pose
from reachy_mini_conversation_app.moves import (
    BreathingMove,
    MovementManager,
    LoopFrequencyStats,
    clone_full_body_pose,
)
from reachy_mini_conversation_app.head_control import TrackingSettings
from reachy_mini_conversation_app.dance_emotion_moves import GotoQueueMove


def _wait_for(predicate: Callable[[], bool], timeout: float = 1.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return False


def test_stop_can_skip_neutral_reset(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sleep shutdown should stop the movement loop without undoing the sleep pose."""
    robot = MagicMock()
    robot.get_current_head_pose.return_value = np.eye(4)
    robot.get_current_joint_positions.return_value = ([0.0] * 7, [0.0, 0.0])
    manager = MovementManager(robot)
    started = threading.Event()

    def fake_working_loop() -> None:
        started.set()
        while not manager._stop_event.is_set():
            time.sleep(0.001)

    monkeypatch.setattr(manager, "working_loop", fake_working_loop)

    manager.start()
    assert started.wait(timeout=1.0)

    manager.stop(reset_to_neutral=False)

    assert manager._thread is None
    robot.goto_target.assert_not_called()


def test_head_tracking_uses_app_controller_while_speaking() -> None:
    """Tracking owns idle head motion without starting a second daemon controller."""
    robot = MagicMock()
    robot.get_current_head_pose.return_value = np.eye(4)
    robot.get_current_joint_positions.return_value = ([0.0] * 7, [0.0, 0.0])
    robot.look_at_image.return_value = create_head_pose(yaw=20)
    manager = MovementManager(robot, TrackingSettings(settle_time=0.0))
    manager.start()
    try:
        manager.set_head_tracking(True)
        assert _wait_for(lambda: manager._head_tracking)
        manager.update_tracking_faces([(1, 400.0, 240.0)], time.monotonic())
        manager.set_speaking(True)
        assert _wait_for(lambda: manager._is_speaking)
        assert _wait_for(lambda: float(manager._last_commanded_pose[0][1, 0]) > 0.001)
        manager.set_speaking(False)
        assert _wait_for(lambda: not manager._is_speaking)
        robot.start_head_tracking.assert_not_called()
        robot.look_at_image.assert_called_once_with(400, 240, perform_movement=False)
        manager.set_head_tracking(False)
        assert _wait_for(lambda: not manager._head_tracking)
    finally:
        manager.stop(reset_to_neutral=False)

    assert robot.stop_head_tracking.call_count == 2


def test_tracking_retains_person_through_brief_miss() -> None:
    """A second visible face cannot steal the target during a brief detection gap."""
    robot = MagicMock()
    robot.get_current_head_pose.return_value = np.eye(4)
    robot.look_at_image.return_value = np.eye(4)
    manager = MovementManager(robot)
    manager._handle_command("set_head_tracking", True, 1.0)
    manager.update_tracking_faces([(1, 200.0, 200.0), (2, 400.0, 200.0)], 1.0)
    manager.update_tracking_faces([(2, 400.0, 200.0)], 1.1)
    assert robot.look_at_image.call_count == 1
    manager.update_tracking_faces([(2, 400.0, 200.0)], 1.6)
    robot.look_at_image.assert_called_with(400, 200, perform_movement=False)
    robot.set_target.assert_not_called()


def test_tracking_toggle_failure_does_not_claim_head() -> None:
    """A daemon that cannot release tracking must not run two controllers."""
    robot = MagicMock()
    robot.stop_head_tracking.side_effect = RuntimeError("offline")
    manager = MovementManager(robot)
    manager._handle_command("set_head_tracking", True, 1.0)
    manager.update_tracking_faces([(1, 200.0, 200.0)], 1.0)
    assert not manager._head_tracking
    robot.look_at_image.assert_not_called()


def test_tracking_gesture_handoff_and_stale_resume() -> None:
    """A gesture starts at the held gaze; resuming tracking needs a fresh observation."""
    robot = MagicMock()
    robot.get_current_head_pose.return_value = create_head_pose(yaw=20)
    manager = MovementManager(robot)
    manager._handle_command("set_head_tracking", True, 1.0)
    pose = manager._get_primary_pose(1.0)
    held = manager._apply_head_tracking(pose, 1.0)
    manager._issue_control_command(*held)
    move = GotoQueueMove(target_head_pose=create_head_pose(yaw=-20))
    manager.queue_move(move)
    manager._poll_signals(1.1)
    manager._update_primary_motion(1.1)
    start = manager._apply_head_tracking(manager._get_primary_pose(1.1), 1.1)
    np.testing.assert_allclose(start[0], held[0])
    manager._apply_head_tracking(manager._get_primary_pose(1.6), 1.6)
    expected = move.evaluate(0.2)[0]
    playing = manager._apply_head_tracking(manager._get_primary_pose(1.8), 1.8)
    np.testing.assert_allclose(playing[0], expected, atol=1e-12)
    manager._issue_control_command(*playing)
    manager.state.current_move = None
    manager._tracking_observation = (1, 0.5, 0.0, 1.7)
    resumed = manager._apply_head_tracking(manager._get_primary_pose(1.9), 1.9)
    np.testing.assert_allclose(resumed[0], playing[0], atol=1e-12)
    held_again = manager._apply_head_tracking(manager._get_primary_pose(1.92), 1.92)
    np.testing.assert_allclose(held_again[0], playing[0], atol=1e-12)


def test_startup_scan_turns_base_then_holds_without_bobbing() -> None:
    """A single bounded sweep preserves head attitude and stops when nobody appears."""
    robot = MagicMock()
    robot.get_current_head_pose.return_value = create_head_pose(pitch=8, roll=3)
    manager = MovementManager(robot)
    manager._handle_command("set_head_tracking", True, 0.0)
    commands = []
    for tick in range(1801):
        now = tick / 60
        pose = manager._apply_head_tracking(manager._get_primary_pose(now), now)
        manager._issue_control_command(*pose)
        commands.append(pose)
    assert min(pose[2] for pose in commands) < -0.35
    assert max(pose[2] for pose in commands) > 0.35
    for head, _antennas, body in commands:
        expected = create_head_pose(pitch=8, roll=3, yaw=np.rad2deg(body))
        np.testing.assert_allclose(head, expected, atol=1e-6)
    for pose in commands[:40]:
        assert pose[2] == 0
    np.testing.assert_allclose(commands[-1][0], commands[-60][0], atol=1e-8)
    assert manager._gaze_mode == "holding"
    robot.disable_wobbling.assert_called_once()
    robot.set_automatic_body_yaw.assert_called_once_with(False)
    manager.request_face_search()
    manager._poll_signals(31.0)
    assert manager._gaze_mode == "settling"


def test_face_interrupts_search_without_stopping_base_abruptly() -> None:
    """Acquisition decelerates the base instead of snapping from scan to tracking."""
    robot = MagicMock()
    robot.get_current_head_pose.return_value = np.eye(4)
    manager = MovementManager(robot, TrackingSettings(settle_time=0))
    manager._handle_command("set_head_tracking", True, 0.0)
    previous_body = previous_velocity = 0.0
    for tick in range(181):
        now = tick / 60
        if tick >= 60:
            manager._tracking_observation = (1, 0.2, 0.0, now)
        pose = manager._apply_head_tracking(manager._get_primary_pose(now), now)
        manager._issue_control_command(*pose)
        velocity = (pose[2] - previous_body) * 60
        assert abs(velocity - previous_velocity) <= 0.6 / 60 + 1e-8
        previous_body, previous_velocity = pose[2], velocity
    assert manager._gaze_mode == "tracking"
    assert abs(previous_velocity) < 1e-8


def test_projection_compensates_for_detection_delay() -> None:
    """The face ray is anchored to frame receipt, not the later inference completion."""
    robot = MagicMock()
    robot.get_current_head_pose.return_value = create_head_pose(yaw=0.4, degrees=False)
    robot.look_at_image.return_value = create_head_pose(yaw=0.6, degrees=False)
    manager = MovementManager(robot)
    manager._handle_command("set_head_tracking", True, 0.0)
    manager.update_tracking_faces([(1, 400.0, 240.0)], 1.0, create_head_pose(yaw=0.1, degrees=False))
    assert manager._tracking_observation is not None
    assert manager._tracking_observation[1] == pytest.approx(0.3)


def test_first_command_preserves_awake_pose() -> None:
    """Starting the worker must not briefly command its neutral constructor pose."""
    robot = MagicMock()
    head = create_head_pose(pitch=8, yaw=20)
    robot.get_current_head_pose.return_value = head
    robot.get_current_joint_positions.return_value = ([0.2] + [0.0] * 6, [0.1, -0.1])
    manager = MovementManager(robot)
    manager.start()
    try:
        assert _wait_for(lambda: robot.set_target.called)
        first = robot.set_target.call_args_list[0].kwargs
        np.testing.assert_allclose(first["head"], head, atol=1e-6)
        assert first["body_yaw"] == 0.2
    finally:
        manager.stop(reset_to_neutral=False)


def test_clone_full_body_pose_is_a_deep_copy() -> None:
    """Cloning a pose must not alias the head-pose array of the original."""
    head = create_head_pose(0, 0, 0, 0, 0, 0, degrees=True)
    original = (head, (1.0, 2.0), 3.0)
    clone = clone_full_body_pose(original)
    head[0, 0] = 999.0
    assert clone[0][0, 0] != 999.0
    assert clone[1] == (1.0, 2.0)
    assert clone[2] == 3.0


def test_loop_frequency_stats_reset_keeps_last_potential() -> None:
    """Reset clears accumulators but preserves last/potential frequency."""
    stats = LoopFrequencyStats(mean=5.0, m2=2.0, min_freq=1.0, count=10, last_freq=59.0, potential_freq=61.0)
    stats.reset()
    assert stats.mean == 0.0
    assert stats.m2 == 0.0
    assert stats.count == 0
    assert stats.min_freq == float("inf")
    assert stats.last_freq == 59.0
    assert stats.potential_freq == 61.0


def test_breathing_move_interpolates_then_breathes() -> None:
    """Phase 1 starts at the given antennas; phase 2 keeps body yaw neutral."""
    move = BreathingMove(
        interpolation_start_pose=create_head_pose(0, 0, 0, 0, 0, 0, degrees=True),
        interpolation_start_antennas=(0.3, -0.3),
        interpolation_duration=1.0,
    )
    head_start, antennas_start, body_yaw_start = move.evaluate(0.0)
    assert head_start is not None
    np.testing.assert_allclose(antennas_start, [0.3, -0.3])
    assert body_yaw_start == 0.0

    head_breathe, antennas_breathe, body_yaw_breathe = move.evaluate(5.0)
    assert head_breathe is not None
    assert antennas_breathe is not None and antennas_breathe.shape == (2,)
    assert body_yaw_breathe == 0.0


def test_is_idle_reflects_listening_and_activity() -> None:
    """is_idle is False while listening and True once past the inactivity delay."""
    manager = MovementManager(MagicMock())

    manager._shared_is_listening = True
    assert manager.is_idle() is False

    manager._shared_is_listening = False
    manager._shared_last_activity_time = manager._now()
    assert manager.is_idle() is False

    manager._shared_last_activity_time = manager._now() - 10.0
    assert manager.is_idle() is True


def test_handle_command_queue_and_clear() -> None:
    """queue_move appends real moves, ignores bad payloads, and clear empties the queue."""
    manager = MovementManager(MagicMock())
    now = manager._now()
    move = GotoQueueMove(target_head_pose=create_head_pose(0, 0, 0, 0, 0, 0, degrees=True))

    manager._handle_command("queue_move", move, now)
    assert list(manager.move_queue) == [move]

    manager._handle_command("queue_move", "not-a-move", now)
    assert list(manager.move_queue) == [move]

    manager._handle_command("clear_queue", None, now)
    assert len(manager.move_queue) == 0
    assert manager.state.current_move is None


@pytest.mark.parametrize("target", [-0.65, 0.65])
def test_base_relaxes_neck_without_changing_camera_aim(target: float) -> None:
    """Base assistance preserves world aim and bounds speed and acceleration."""
    robot = MagicMock()
    robot.get_current_head_pose.return_value = np.eye(4)
    manager = MovementManager(robot, TrackingSettings(settle_time=0))
    manager._handle_command("set_head_tracking", True, 0.0)
    previous_body = previous_velocity = 0.0
    for tick in range(601):
        now = tick / 60
        manager._tracking_observation = (1, target, 0.0, now)
        pose = manager._apply_head_tracking(manager._get_primary_pose(now), now)
        manager._issue_control_command(*pose)
        velocity = (pose[2] - previous_body) * 60
        assert abs(velocity) <= 0.3 + 1e-8
        assert abs(velocity - previous_velocity) <= 0.6 / 60 + 1e-8
        previous_body, previous_velocity = pose[2], velocity
    yaw = np.arctan2(pose[0][1, 0], pose[0][0, 0])
    assert yaw == pytest.approx(target, abs=0.02)
    assert abs(yaw - pose[2]) < np.deg2rad(9)
    assert not manager._base_assisting
    assert abs(previous_velocity) < 1e-8


def test_base_assistance_stops_when_face_observations_expire() -> None:
    """Losing the face decelerates the assisting base to rest."""
    robot = MagicMock()
    robot.get_current_head_pose.return_value = np.eye(4)
    manager = MovementManager(robot, TrackingSettings(settle_time=0))
    manager._handle_command("set_head_tracking", True, 0.0)
    for tick in range(181):
        now = tick / 60
        if tick < 100:
            manager._tracking_observation = (1, 0.65, 0.0, now)
        pose = manager._apply_head_tracking(manager._get_primary_pose(now), now)
        manager._issue_control_command(*pose)
        if tick == 99:
            assert manager._base_assisting
    assert not manager._base_assisting
    assert manager._tracking_body.velocity == 0


def test_group_target_switch_preserves_bounded_head_motion() -> None:
    """An explicit new speaker overrides face stickiness without snapping the head."""
    robot = MagicMock()
    robot.get_current_head_pose.return_value = np.eye(4)
    robot.look_at_image.side_effect = lambda u, v, **kwargs: create_head_pose(
        yaw=0.6 if u > 300 else -0.6, degrees=False
    )
    manager = MovementManager(robot, TrackingSettings(settle_time=0))
    manager._handle_command("set_head_tracking", True, 0.0)
    previous_yaw = previous_velocity = 0.0
    for tick in range(301):
        now = tick / 60
        person = 1 if tick < 150 else 2
        manager.update_tracking_faces([(1, 400, 200), (2, 200, 200)], now, preferred_person=person)
        pose = manager._apply_head_tracking(manager._get_primary_pose(now), now)
        manager._issue_control_command(*pose)
        yaw = np.arctan2(pose[0][1, 0], pose[0][0, 0])
        velocity = (yaw - previous_yaw) * 60
        assert abs(velocity) <= manager.tracking_settings.max_speed + 1e-8
        assert abs(velocity - previous_velocity) <= manager.tracking_settings.max_acceleration / 60 + 1e-8
        previous_yaw, previous_velocity = yaw, velocity
    assert manager._tracking_person == 2
    assert previous_yaw < -0.3


def test_publish_world_gaze_uses_same_controller_and_clamps() -> None:
    """Voice orient publishes a bounded step through MovementManager — no second writer."""
    robot = MagicMock()
    robot.get_current_head_pose.return_value = np.eye(4)
    robot.get_current_joint_positions.return_value = ([0.0] * 7, [0.0, 0.0])
    manager = MovementManager(robot, TrackingSettings(settle_time=0.0, yaw_limit=0.85))
    manager._handle_command("set_head_tracking", True, 0.0)
    manager._last_commanded_pose = (np.eye(4), (0.0, 0.0), 0.0)
    # Far RIGHT proposed (−90°) from identity: first-test step caps ~15°, not full snap.
    result = manager.publish_world_gaze(-math.pi / 2, 0.0, hold_s=2.0, max_step_rad=math.radians(15))
    assert result["published"] is True
    obs = manager._tracking_observation
    assert obs is not None
    assert obs[0] == manager._voice_orient_person_id
    assert abs(result["step_deg"]) == pytest.approx(15.0, abs=0.1)
    assert result["commanded_yaw_rad"] == pytest.approx(-math.radians(15), abs=1e-3)
    # Second publish while turn active: one-wake one-turn.
    again = manager.publish_world_gaze(-math.pi / 2, 0.0, hold_s=2.0, max_step_rad=math.radians(15))
    assert again["published"] is False
    assert again["decision"] == "reject_one_turn_already_active"
    # Face handoff clears voice hold.
    robot.look_at_image.return_value = create_head_pose(yaw=10)
    manager.update_tracking_faces([(7, 320.0, 240.0)], time.monotonic())
    assert manager._voice_orient_deadline == 0.0
    assert manager._voice_orient_turn_active is False
    assert manager._tracking_person == 7


def test_publish_world_gaze_skipped_when_tracking_off() -> None:
    robot = MagicMock()
    manager = MovementManager(robot)
    result = manager.publish_world_gaze(0.5)
    assert result["published"] is False
    robot.set_target.assert_not_called()


def test_cancel_voice_orient_clears_aim() -> None:
    robot = MagicMock()
    robot.get_current_head_pose.return_value = np.eye(4)
    manager = MovementManager(robot, TrackingSettings(settle_time=0.0))
    manager._handle_command("set_head_tracking", True, 0.0)
    manager._last_commanded_pose = (np.eye(4), (0.0, 0.0), 0.0)
    assert manager.publish_world_gaze(0.4, max_step_rad=0.2)["published"] is True
    manager._handle_command("cancel_voice_orient", None, 1.0)
    assert manager._voice_orient_turn_active is False
    assert manager._voice_orient_deadline == 0.0


def test_stale_voice_hold_expires_then_holds_center() -> None:
    """After voice hold expires with no face, controller returns to holding (comfort)."""
    robot = MagicMock()
    robot.get_current_head_pose.return_value = np.eye(4)
    manager = MovementManager(robot, TrackingSettings(settle_time=0.0, stale_after=0.3))
    manager._handle_command("set_head_tracking", True, 0.0)
    now = 10.0
    manager._tracking_observation = (-2, 0.5, 0.0, now)
    manager._voice_orient_deadline = now + 0.6
    manager._voice_orient_turn_active = True
    manager._tracking_person = -2
    pose = manager._apply_head_tracking(manager._get_primary_pose(now + 0.5), now + 0.5)
    assert manager._gaze_mode == "tracking"
    later = now + 2.0
    manager._apply_head_tracking(manager._get_primary_pose(later), later)
    assert manager._gaze_mode == "holding"
    assert manager._voice_orient_turn_active is False
    _ = pose
