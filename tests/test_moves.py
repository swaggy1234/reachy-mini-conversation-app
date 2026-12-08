import json
import math
import time
import threading
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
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
from reachy_mini_conversation_app.robot_feedback import HeadPoseFeedback, MeasuredHeadPose
from reachy_mini_conversation_app.dance_emotion_moves import GotoQueueMove


def _wait_for(predicate: Callable[[], bool], timeout: float = 1.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return False


def _fresh_motor_sample(now: float) -> MeasuredHeadPose:
    return MeasuredHeadPose(now, np.eye(4), 0.0, 0.0, (0.0, 0.0))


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
    manager.request_head_smoke_test(lambda now: None, lambda now: False)

    manager.stop(reset_to_neutral=False)

    assert manager._thread is None
    assert manager._command_queue.empty()
    robot.goto_target.assert_not_called()


def test_stationary_launch_runs_worker_without_any_motion_writes() -> None:
    """Even explicit gaze, smoke-test and shutdown requests cannot write to motors."""
    from reachy_mini.io.protocol import MotorControlMode
    from reachy_mini_conversation_app.people import PeopleGaze

    robot = MagicMock()
    robot.get_current_head_pose.return_value = np.eye(4)
    robot.get_current_joint_positions.return_value = ([0.0] * 7, [0.0, 0.0])
    robot.client.get_status.return_value.state = "running"
    robot.client.get_status.return_value.backend_status.motor_control_mode = MotorControlMode.Enabled
    manager = MovementManager(robot, supervised_head_test=True, stationary=True)
    assert manager.prepare_for_start() is False
    manager.start()
    try:
        people = PeopleGaze(robot=robot, movement_manager=manager)
        assert people.set_operator_gaze_mode("off")["ok"]
        assert not people.set_operator_gaze_mode("voice", offscreen=True)["ok"]
        manager.queue_move(GotoQueueMove(target_head_pose=create_head_pose(yaw=15)))
        manager.request_head_smoke_test(lambda now: None, lambda now: True)
        assert people.emergency_stop_motion()["ok"]
        assert _wait_for(lambda: manager.get_status()["operator_mode"] == "off")
        with pytest.raises(RuntimeError, match="supervised diagnostics"):
            manager.sleep_robot()
    finally:
        manager.stop()

    assert manager.get_status()["stationary"]
    assert manager.get_status()["head_smoke_result"] == "disabled"
    assert not manager.move_queue
    assert all(
        getattr(robot, method).call_count == 0
        for method in (
            "set_target",
            "goto_target",
            "goto_sleep",
            "wake_up",
            "enable_motors",
            "disable_wobbling",
            "stop_head_tracking",
            "set_automatic_body_yaw",
        )
    )


def test_no_startup_motion_waits_for_an_explicit_mode_and_fresh_face() -> None:
    """With no startup motion, nothing moves until an explicit mode and a fresh face arrive."""
    from reachy_mini.io.protocol import MotorControlMode

    robot = MagicMock()
    robot.get_current_head_pose.return_value = np.eye(4)
    robot.get_current_joint_positions.return_value = ([0.0] * 7, [0.0, 0.0])
    robot.client.get_status.return_value.state = "running"
    robot.client.get_status.return_value.backend_status.motor_control_mode = MotorControlMode.Enabled
    robot.look_at_image.return_value = create_head_pose(yaw=15)
    manager = MovementManager(robot, TrackingSettings(settle_time=0), no_startup_motion=True)

    assert not manager.prepare_for_start()
    manager.start()
    try:
        manager.request_gaze_mode("off")
        assert _wait_for(lambda: manager.get_status()["operator_mode"] == "off")
        robot.stop_head_tracking.assert_not_called()
        robot.set_automatic_body_yaw.assert_not_called()
        manager.request_gaze_mode("face")
        assert _wait_for(lambda: manager.get_status()["operator_mode"] == "face")
        manager.update_tracking_faces([(1, 400.0, 240.0)], time.monotonic() - 5, operator_mode="face")
        robot.set_target.assert_not_called()
        manager.update_tracking_faces([(1, 400.0, 240.0)], time.monotonic(), operator_mode="face")
        assert _wait_for(lambda: manager.get_status()["last_gaze_command"] is not None)
    finally:
        manager.stop(reset_to_neutral=False)

    robot.set_target.assert_called()
    robot.goto_target.assert_not_called()
    robot.enable_motors.assert_not_called()
    robot.wake_up.assert_not_called()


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


@pytest.mark.parametrize(
    ("fault", "expected"),
    (
        (None, "settled_candidate"),
        ("no_robot_hold", "robot_side_hold_unavailable"),
        ("no_pose", "preflight_rejected"),
        ("stale", "stale_head_feedback"),
        ("different_epoch", "stale_head_feedback"),
        ("camera", "stale_sdk_camera"),
        ("undertracking", "tracking_error"),
        ("not_settled", "settle_timeout"),
        ("reverse", "unexpected_head_yaw"),
        ("tilt", "unexpected_head_tilt"),
        ("body", "unexpected_body_yaw"),
        ("write", "control_or_feedback_error"),
        ("operator_stop", "stop_motion"),
    ),
)
def test_supervised_head_test_holds_on_abort_and_never_repeats(monkeypatch, fault, expected) -> None:
    """Exercise submission, measured feedback, emergency stop, and the one-test latch."""
    from reachy_mini.io.protocol import MotorControlMode
    from reachy_mini_conversation_app.people import PeopleGaze

    robot = MagicMock()
    robot.get_current_head_pose.return_value = np.eye(4)
    robot.get_current_joint_positions.return_value = ([0.0] * 7, [0.0, 0.0])
    robot.client.get_status.return_value.state = "running"
    robot.client.get_status.return_value.backend_status.motor_control_mode = MotorControlMode.Enabled
    robot.client.get_status.return_value.backend_status.control_loop_stats = (
        {}
        if fault == "no_robot_hold"
        else {
            "sdk_target_lease": {
                "protocol": 2,
                "state": "CONTROL_HEALTHY",
                "manual_recovery_required": False,
            }
        }
    )
    manager = MovementManager(robot, supervised_head_test=True)
    people = PeopleGaze(robot=robot, movement_manager=manager)
    clock = [10.0]
    manager._now = lambda: clock[0]
    assert manager.prepare_for_start() is False
    robot.goto_target.assert_not_called()
    robot.enable_motors.assert_not_called()
    robot.wake_up.assert_not_called()
    assert people.set_operator_gaze_mode("off")["ok"]
    assert not people.set_operator_gaze_mode("voice", offscreen=True)["ok"]
    manager.queue_move(GotoQueueMove(target_head_pose=create_head_pose(yaw=25)))
    manager._poll_signals(clock[0])
    assert not manager.move_queue

    feedback = HeadPoseFeedback()
    if fault != "no_pose":
        feedback.observe(clock[0], np.eye(4))
    camera_fresh = [True]
    manager.request_head_smoke_test(feedback.current_sample, lambda now: camera_fresh[0])
    manager._poll_signals(clock[0])
    submitted = []
    while manager.get_status()["head_smoke_result"] == "running":
        assert clock[0] < 13, "diagnostic never reached an end state"
        clock[0] += 0.02
        elapsed = clock[0] - 10.0
        yaw = submitted[-1] if submitted else 0.0
        measured_yaw = 0.0 if fault == "undertracking" else yaw
        if fault == "not_settled":
            measured_yaw = max(0.0, yaw - math.radians(2.5))
        pitch = 0.0
        if elapsed > 0.4:
            if fault == "camera":
                camera_fresh[0] = False
            elif fault == "reverse":
                measured_yaw = math.radians(-3)
            elif fault == "tilt":
                pitch = math.radians(3)
            elif fault == "body":
                robot.get_current_joint_positions.return_value = ([math.radians(3)] + [0.0] * 6, [0.0, 0.0])
            elif fault == "write":
                robot.set_target.side_effect = ConnectionError("lost SDK control")
            elif fault == "operator_stop":

                class LocalTestServer(ThreadingHTTPServer):
                    def __init__(self, address, handler):
                        super().__init__((address[0], 0), handler)

                monkeypatch.setattr("reachy_mini_conversation_app.face_preview.ThreadingHTTPServer", LocalTestServer)
                monkeypatch.setattr(people._preview._doa_hint, "start", lambda: None)
                people._preview.start()
                conn = HTTPConnection(*people._preview._server.server_address, timeout=2)
                try:
                    conn.request("POST", "/api/emergency_stop", body=b"")
                    response = conn.getresponse()
                    assert response.status == 200
                    assert "clear_move_queue" in json.load(response)["actions"]
                finally:
                    conn.close()
                    people._preview.stop()
        if elapsed <= 0.4 or fault != "stale":
            feedback.observe(
                clock[0],
                create_head_pose(yaw=measured_yaw, pitch=pitch, degrees=False),
                epoch=10.4 if elapsed > 0.4 and fault == "different_epoch" else None,
            )
        manager._poll_signals(clock[0])
        manager._issue_control_command(*manager._get_primary_pose(clock[0]))
        last_head = manager._last_commanded_pose[0]
        submitted.append(math.atan2(float(last_head[1, 0]), float(last_head[0, 0])))
    assert manager.get_status()["head_smoke_result"] == expected
    if fault is None:
        assert submitted[-1] == pytest.approx(math.radians(5))
        assert (np.diff(submitted) <= math.radians(5) / 1.2 * 0.02 + 1e-6).all()
    elif submitted:
        assert submitted[-1] == submitted[-2]
        if fault == "not_settled":
            assert submitted[-1] == pytest.approx(math.radians(5))
        else:
            assert submitted[-1] < math.radians(5)
    else:
        robot.set_target.assert_not_called()
    robot.set_target.side_effect = None
    manager.request_head_smoke_test(feedback.current_sample, lambda now: True)
    manager._poll_signals(clock[0])
    assert manager.get_status()["head_smoke_result"] == expected
    assert manager._head_smoke_test is None
    assert manager.state.current_move is None
    count = robot.set_target.call_count
    manager._issue_control_command(*manager._get_primary_pose(clock[0]))
    assert robot.set_target.call_count == count


def test_tracking_retains_person_through_brief_miss() -> None:
    """A second visible face cannot steal the target during a brief detection gap."""
    robot = MagicMock()
    robot.get_current_head_pose.return_value = np.eye(4)
    robot.look_at_image.return_value = np.eye(4)
    manager = MovementManager(robot)
    manager._handle_command("set_head_tracking", True, 1.0)
    manager._now = lambda: 1.1
    manager.update_tracking_faces([(1, 200.0, 200.0), (2, 400.0, 200.0)], 1.0)
    manager.update_tracking_faces([(2, 400.0, 200.0)], 1.1)
    assert robot.look_at_image.call_count == 1
    manager._now = lambda: 1.6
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


def test_startup_without_faces_holds_the_base() -> None:
    """Startup settling must not start a blind sweep."""
    robot = MagicMock()
    robot.get_current_head_pose.return_value = np.eye(4)
    manager = MovementManager(robot)
    manager._handle_command("set_head_tracking", True, 0.0)
    for tick in range(181):
        now = tick / 60
        pose = manager._apply_head_tracking(manager._get_primary_pose(now), now)
        manager._issue_control_command(*pose)
        np.testing.assert_array_equal(pose[0], np.eye(4))
        assert pose[2] == 0
    assert manager._gaze_mode == "holding"
    robot.disable_wobbling.assert_called_once()
    robot.set_automatic_body_yaw.assert_called_once_with(False)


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
    manager._now = lambda: 1.1
    manager.update_tracking_faces([(1, 400.0, 240.0)], 1.0, create_head_pose(yaw=0.1, degrees=False))
    assert manager._tracking_observation is not None
    assert manager._tracking_observation[1] == pytest.approx(0.3)
    assert manager._tracking_observation[3] == 1.0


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
        manager._now = lambda: now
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
        manager._now = lambda: now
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
    now = 0.0
    manager._now = lambda: now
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
    """World gaze is not published while head tracking is off."""
    robot = MagicMock()
    manager = MovementManager(robot)
    result = manager.publish_world_gaze(0.5)
    assert result["published"] is False
    robot.set_target.assert_not_called()


def test_cancel_voice_orient_clears_aim() -> None:
    """Cancelling a voice orient clears its aim."""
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


def test_group_only_gaze_holds_on_camera_loss_and_resumes_from_gesture_pose() -> None:
    """Group-only gaze holds on camera loss and resumes from the gesture pose."""
    robot = MagicMock()
    robot.get_current_head_pose.return_value = np.eye(4)
    robot.look_at_image.return_value = create_head_pose(yaw=37)
    manager = MovementManager(robot, TrackingSettings(settle_time=0))
    now = 10.0
    manager._now = lambda: now
    manager._handle_command("set_head_tracking", True, now)
    manager._handle_command("exclusive_group_gaze", True, now)

    def tick():
        manager._update_primary_motion(now)
        manager._issue_control_command(*manager._apply_head_tracking(manager._get_primary_pose(now), now))
        return manager._last_commanded_pose

    for frame in range(120):
        now = 10 + frame / 60
        manager.update_tracking_faces([(1, 400, 200)], now, preferred_person=1, group_selected=True)
        held = tick()
    assert manager._tracking_body.velocity > 0
    now += manager.tracking_settings.stale_after + 0.01
    # A fresh ordinary face-follow publication cannot replace the expired group target.
    manager.update_tracking_faces([(2, 200, 200)], now, preferred_person=2)
    assert manager._tracking_person == 1
    frozen = tick()
    np.testing.assert_array_equal(frozen[0], held[0])
    assert frozen[2] == held[2]
    assert manager._tracking_body.velocity == 0
    assert not manager._breathing_active

    gesture = GotoQueueMove(target_head_pose=create_head_pose(roll=15, pitch=10, yaw=-15))
    manager.move_queue.append(gesture)
    np.testing.assert_allclose(tick()[0], frozen[0], atol=1e-12)
    now = manager.state.move_start_time + gesture.duration - 0.1
    manager.update_tracking_faces([(2, 200, 200)], now, preferred_person=2, group_selected=True)
    last_gesture_pose = tick()
    now += 0.11
    np.testing.assert_array_equal(tick()[0], last_gesture_pose[0])
    now += 1 / 60
    manager.update_tracking_faces([(2, 200, 200)], now, preferred_person=2, group_selected=True)
    np.testing.assert_allclose(tick()[0], last_gesture_pose[0], atol=1e-12)
    now += 1 / 60
    following = tick()
    assert not np.array_equal(following[0], last_gesture_pose[0])
    assert manager._tracking_applied_person == 2
    assert manager.get_status()["last_gaze_command"]["track_id"] == 2
    assert not robot.look_at_image.call_args.kwargs["perform_movement"]
    manager.clear_tracking_aim()  # no fresh selected visitor remains
    now += 1 / 60
    np.testing.assert_array_equal(tick()[0], following[0])
    assert manager.get_status()["last_gaze_command"] is None


def test_sdk_heartbeat_recovery_holds_until_a_fresh_face_observation() -> None:
    """A resumed write holds position and drops targets from the failed interval."""
    from reachy_mini.io.protocol import MotorControlMode

    robot = MagicMock()
    robot.get_current_head_pose.return_value = np.eye(4)
    robot.look_at_image.return_value = create_head_pose(yaw=25)
    robot.client.get_status.return_value.state = "running"
    robot.client.get_status.return_value.backend_status.motor_control_mode = MotorControlMode.Enabled
    manager = MovementManager(robot, TrackingSettings(settle_time=0))
    now = 10.0
    manager._now = lambda: now
    manager._handle_command("operator_gaze_mode", ("face", False), now)

    def tick() -> None:
        manager._issue_control_command(*manager._apply_head_tracking(manager._get_primary_pose(now), now))

    manager.update_tracking_faces([(1, 400, 200)], now, operator_mode="face")
    tick()
    now += 0.05
    tick()
    held_head = robot.set_target.call_args.kwargs["head"].copy()
    assert manager.get_status()["last_gaze_command"]["track_id"] == 1

    robot.set_target.side_effect = ConnectionError("Lost connection with the server.")
    now += 0.05
    tick()
    assert manager.get_status()["gaze_rejection"] == "sdk_set_target_failed"
    assert manager.get_status()["last_gaze_command"] is None
    voice = manager.publish_world_gaze(0.3, offscreen_frame_at=now, offscreen_measured_yaw=lambda: 0.0)
    assert not voice["published"] and voice["decision"] == "reject_sdk_control_unavailable"

    robot.set_target.side_effect = None
    now += 0.04
    manager.update_tracking_faces([(2, 400, 200)], now, operator_mode="face")
    now += 0.01
    tick()
    assert manager.get_status()["gaze_rejection"] is None
    np.testing.assert_array_equal(robot.set_target.call_args.kwargs["head"], held_head)
    now += 0.05
    tick()
    assert manager.get_status()["last_gaze_command"] is None
    np.testing.assert_array_equal(robot.set_target.call_args.kwargs["head"], held_head)

    manager.update_tracking_faces([(2, 400, 200)], now, operator_mode="face")
    tick()
    assert manager.get_status()["last_gaze_command"]["track_id"] == 2


def test_supervised_shadow_rejects_tracking_and_idle_motion() -> None:
    """Supervised shadow mode rejects tracking and idle motion."""
    robot = MagicMock()
    manager = MovementManager(robot, supervised_shadow=True)
    now = manager._now() + 30
    manager._handle_command("set_head_tracking", True, now)
    manager._handle_command("exclusive_group_gaze", True, now)
    manager._update_primary_motion(now)
    assert not manager.is_idle()
    assert manager.state.current_move is None
    assert not manager.move_queue
    status = manager.get_status()
    assert status["supervised_shadow"]
    assert not status["head_tracking_active"]
    assert not status["exclusive_group_gaze_active"]
    assert not status["breathing_active"]
    robot.stop_head_tracking.assert_not_called()
    robot.set_target.assert_not_called()


@pytest.mark.parametrize(
    "mode,active,exclusive",
    [
        ("off", False, False),
        ("shadow", False, False),
        ("face", True, False),
        ("voice", True, True),
        ("social", True, True),
    ],
)
def test_operator_mode_sets_exactly_one_worker_owner(mode, active, exclusive):
    """Each operator mode sets exactly one worker as motion owner."""
    from reachy_mini.io.protocol import MotorControlMode

    robot = MagicMock()
    robot.get_current_head_pose.return_value = np.eye(4)
    robot.client.get_status.return_value.state = "running"
    robot.client.get_status.return_value.backend_status.motor_control_mode = MotorControlMode.Enabled
    manager = MovementManager(robot)
    manager.set_motion_feedback_source(_fresh_motor_sample)
    manager.request_gaze_mode("shadow")
    manager._poll_signals(1)
    manager.request_gaze_mode(mode)
    assert manager.get_status()["operator_mode"] == "shadow"
    manager._poll_signals(2)
    status = manager.get_status()
    assert status["operator_mode"] == mode
    assert status["head_tracking_active"] is active
    assert status["exclusive_group_gaze_active"] is exclusive

    manager.set_head_tracking(not active)
    manager.set_exclusive_group_gaze(not exclusive)
    manager._poll_signals(3)
    assert manager.head_tracking_enabled() is active
    assert manager.get_status()["exclusive_group_gaze_active"] is exclusive
    robot.set_target.assert_not_called()


def test_operator_cannot_arm_disabled_daemon_motors():
    """The operator cannot arm gaze when the daemon motors are disabled."""
    from reachy_mini.io.protocol import MotorControlMode

    robot = MagicMock()
    robot.client.get_status.return_value.state = "running"
    robot.client.get_status.return_value.backend_status.motor_control_mode = MotorControlMode.Disabled
    manager = MovementManager(robot)
    manager.request_gaze_mode("social")
    manager._poll_signals(2)
    status = manager.get_status()
    assert status["operator_mode"] == "off"
    assert status["gaze_rejection"] == "daemon_motors_disabled"
    robot.enable_motors.assert_not_called()
    robot.set_target.assert_not_called()


def test_operator_offscreen_turn_shares_voice_owner_and_expires_before_write():
    """An operator off-screen turn shares the voice owner and expires before writing."""
    from reachy_mini.io.protocol import MotorControlMode

    robot = MagicMock()
    robot.get_current_head_pose.return_value = np.eye(4)
    robot.client.get_status.return_value.state = "running"
    robot.client.get_status.return_value.backend_status.motor_control_mode = MotorControlMode.Enabled
    manager = MovementManager(robot, TrackingSettings(settle_time=0))
    manager.set_motion_feedback_source(_fresh_motor_sample)
    now = 10.0
    manager._now = lambda: now
    manager.request_gaze_mode("social")
    manager._poll_signals(now)
    assert manager.publish_world_gaze(0.7, offscreen_frame_at=now)["decision"] == "reject_offscreen_gate_closed"
    manager.request_gaze_mode("voice", offscreen=True)
    manager._poll_signals(now)
    assert (
        manager.publish_world_gaze(0.7, offscreen_frame_at=now - 0.7)["decision"] == "reject_stale_camera_or_gesture"
    )
    assert manager.publish_world_gaze(0.7, offscreen_frame_at=now)["decision"] == "reject_stale_head_feedback"
    assert manager.publish_world_gaze(0.7, offscreen_frame_at=now, offscreen_measured_yaw=lambda: 0.0)["published"]
    manager.clear_tracking_aim(preserve_offscreen=True)
    assert manager._tracking_observation[0] == -2
    manager._apply_head_tracking(manager._get_primary_pose(now), now)
    now += 0.05
    pose = manager._apply_head_tracking(manager._get_primary_pose(now), now)
    assert pose[0][1, 0] > 0
    assert pose[2] == 0
    now += 0.6
    manager._issue_control_command(*pose)
    np.testing.assert_array_equal(robot.set_target.call_args.kwargs["head"], np.eye(4))
    assert manager.get_status()["gaze_rejection"] == "stale_or_invalidated_aim"


def test_face_publications_cannot_cross_operator_ownership_changes():
    """Face publications cannot cross a change of operator ownership."""
    from reachy_mini.io.protocol import MotorControlMode

    robot = MagicMock()
    robot.get_current_head_pose.return_value = np.eye(4)
    robot.look_at_image.return_value = create_head_pose(yaw=20)
    robot.client.get_status.return_value.state = "running"
    robot.client.get_status.return_value.backend_status.motor_control_mode = MotorControlMode.Enabled
    manager = MovementManager(robot)
    manager.set_motion_feedback_source(_fresh_motor_sample)
    manager._now = lambda: 10.0
    manager.request_gaze_mode("social")
    manager._poll_signals(10.0)
    face = [(1, 400, 200)]
    manager.update_tracking_faces(face, 10.0, operator_mode="face")
    manager.update_tracking_faces(face, 10.0, preferred_person=1, group_selected=True, operator_mode="voice")
    robot.look_at_image.assert_not_called()
    manager.update_tracking_faces(face, 10.0, preferred_person=1, group_selected=True, operator_mode="social")
    robot.look_at_image.assert_called_once_with(400, 200, perform_movement=False)
    manager.request_gaze_mode("shadow")
    assert manager._tracking_observation is None
    manager._poll_signals(10.0)
    assert not manager.head_tracking_enabled()
    robot.set_target.assert_not_called()


@pytest.mark.parametrize("mode", ("voice", "face"))
def test_offscreen_turn_cancels_if_feedback_expires_before_motor_write(mode):
    """A fresh camera frame cannot keep an off-camera target alive after pose feedback drops."""
    from reachy_mini.io.protocol import MotorControlMode

    robot = MagicMock()
    robot.get_current_head_pose.return_value = np.eye(4)
    robot.client.get_status.return_value.state = "running"
    robot.client.get_status.return_value.backend_status.motor_control_mode = MotorControlMode.Enabled
    manager = MovementManager(robot, TrackingSettings(settle_time=0))
    manager.set_motion_feedback_source(_fresh_motor_sample)
    clock = [10.0]
    manager._now = lambda: clock[0]
    manager.request_gaze_mode(mode, offscreen=True)
    manager._poll_signals(clock[0])
    ready = MagicMock(return_value=0.0)
    assert manager.publish_world_gaze(-0.2, offscreen_frame_at=clock[0], offscreen_measured_yaw=ready)["published"]
    manager._apply_head_tracking(manager._get_primary_pose(clock[0]), clock[0])
    clock[0] += 0.05
    pose = manager._apply_head_tracking(manager._get_primary_pose(clock[0]), clock[0])
    assert pose[0][1, 0] < 0
    ready.return_value = None
    manager._issue_control_command(*pose)
    assert manager.get_status()["gaze_rejection"] == "stale_head_feedback"
    assert manager._tracking_observation is None
    robot.set_target.assert_not_called()


@pytest.mark.parametrize("loss", ("stale", "epoch_changed", "sdk_write_failed"))
def test_voice_feedback_loss_discards_motion_and_requires_explicit_rearm(loss):
    """Preserve the latch through feedback recovery and never replay the submitted target."""
    from reachy_mini.io.protocol import StopMoveCmd, MotorControlMode

    robot = MagicMock()
    robot.get_current_head_pose.return_value = np.eye(4)
    robot.client.get_status.return_value.state = "running"
    robot.client.get_status.return_value.backend_status.motor_control_mode = MotorControlMode.Enabled
    manager = MovementManager(robot)
    clock = [10.0]
    sample = [_fresh_motor_sample(clock[0])]
    manager._now = lambda: clock[0]
    manager.set_motion_feedback_source(lambda _now: sample[0])
    manager.request_gaze_mode("voice", offscreen=True)
    manager._poll_signals(clock[0])
    assert manager.publish_world_gaze(0.3, offscreen_frame_at=clock[0], offscreen_measured_yaw=lambda: 0.0)[
        "published"
    ]
    old_pose = (create_head_pose(yaw=4).astype(np.float32), (0.0, 0.0), 0.0)
    manager._issue_control_command(*old_pose)
    move = GotoQueueMove(target_head_pose=create_head_pose(yaw=15))
    manager.state.current_move = move
    manager.queue_move(move)
    manager.request_gaze_mode("voice", offscreen=True)
    clock[0] += 0.25
    if loss != "stale":
        sample[0] = MeasuredHeadPose(clock[0], np.eye(4), 1.0 if loss == "epoch_changed" else 0.0, 0.0, (0.0, 0.0))
    if loss == "sdk_write_failed":
        robot.set_target.side_effect = ConnectionError("SDK socket disconnected")
        robot.client.send_command.side_effect = ConnectionError("SDK socket disconnected")

    manager._issue_control_command(*old_pose)
    assert robot.set_target.call_count == (2 if loss == "sdk_write_failed" else 1)
    robot.client.send_command.assert_called_once_with(StopMoveCmd())
    assert manager.get_status()["motion_hold"] == "waiting_for_verified_feedback"
    assert manager.state.current_move is None
    manager._poll_signals(clock[0])
    assert not manager.move_queue
    assert manager._tracking_observation is None
    assert manager.publish_world_gaze(0.3)["decision"] == "reject_motion_fault_latched"

    robot.set_target.reset_mock(side_effect=True)
    manager._issue_control_command(*old_pose)
    robot.set_target.assert_not_called()
    clock[0] += 0.05
    measured_head = create_head_pose(yaw=2)
    sample[0] = MeasuredHeadPose(clock[0], measured_head, 2.0, 0.15, (0.1, -0.2))
    robot.client.send_command.side_effect = None
    manager._issue_control_command(*old_pose)
    manager._issue_control_command(*old_pose)
    assert robot.client.send_command.call_count == (2 if loss == "sdk_write_failed" else 1)
    robot.set_target.assert_called_once()
    np.testing.assert_array_equal(robot.set_target.call_args.kwargs["head"], measured_head)
    assert robot.set_target.call_args.kwargs["body_yaw"] == 0.15
    assert robot.set_target.call_args.kwargs["antennas"] == (0.1, -0.2)
    assert manager.get_status()["motion_hold"] == "hold_submitted_unverified"
    assert manager.get_status()["motion_fault"] is not None

    manager.request_gaze_mode("voice", offscreen=True)
    manager._poll_signals(clock[0])
    assert manager.get_status()["motion_fault"] is None
    assert manager._tracking_observation is None
    assert manager.publish_world_gaze(0.3, offscreen_frame_at=clock[0], offscreen_measured_yaw=lambda: 0.0)[
        "published"
    ]


def test_motor_sample_requires_new_joint_and_pose_messages():
    """A cached encoder message cannot qualify a head pose for a hold."""
    feedback = HeadPoseFeedback()
    pose_received = MagicMock()
    pose_received.wait.return_value = True
    joint_received = threading.Event()
    read_joints = MagicMock(return_value=([0.15] + [0.0] * 6, [0.1, -0.2]))
    joint_received.set()  # This cached joint notification is from before sample().
    feedback.sample(pose_received, lambda: np.eye(4), read_joints, joint_received)
    assert feedback.current_sample(time.monotonic()) is not None
    assert feedback.current_motor_sample(time.monotonic()) is None
    read_joints.assert_not_called()

    def receive_pair(_timeout):
        joint_received.set()
        return True

    pose_received.wait.side_effect = receive_pair
    feedback.sample(pose_received, lambda: np.eye(4), read_joints, joint_received)
    sample = feedback.current_motor_sample(time.monotonic())
    assert sample is not None
    assert sample.body_yaw == 0.15 and sample.antennas == (0.1, -0.2)


def test_sdk_feedback_retains_received_pairs_and_invalidates_a_joint_gap(monkeypatch):
    """A receipt survives cleared SDK events, but a genuinely old joint does not."""
    from reachy_mini.io.protocol import HeadPoseMsg, JointPositionsMsg
    from reachy_mini_conversation_app import robot_feedback

    now = [10.0]
    monkeypatch.setattr(robot_feedback.time, "monotonic", lambda: now[0])
    sdk = MagicMock()
    feedback = HeadPoseFeedback()
    unsubscribe = feedback.subscribe_sdk(sdk)
    joints = JointPositionsMsg(
        type="joint_positions", head_joint_positions=[0.15] + [0.0] * 6, antennas_joint_positions=[0.1, -0.2]
    )
    pose = HeadPoseMsg(type="head_pose", head_pose=np.eye(4).tolist())

    sdk._dispatch(joints)
    sdk.joint_position_received.clear()
    now[0] = 10.01
    sdk._dispatch(pose)
    initial = feedback.current_motor_sample(now[0])
    assert initial is not None and initial.timestamp == 10.0
    assert initial.body_yaw == 0.15 and initial.antennas == (0.1, -0.2)

    for now[0] in (10.06, 10.12, 10.181):
        sdk._dispatch(pose)
    assert feedback.current_sample(now[0]) is not None
    assert feedback.current_motor_sample(now[0]) is None

    sdk._dispatch(joints)
    now[0] = 10.19
    sdk._dispatch(pose)
    recovered = feedback.current_motor_sample(now[0])
    assert recovered is not None and recovered.feedback_epoch > initial.feedback_epoch

    unsubscribe()
    sdk._dispatch(joints)
    sdk._dispatch(pose)
    assert feedback.current_motor_sample(10.25) == recovered


def test_feedback_gap_is_logged_when_epoch_advances(caplog: pytest.LogCaptureFixture) -> None:
    """A continuity break is visible in the app log with its measured length."""
    feedback = HeadPoseFeedback()
    with caplog.at_level("INFO", logger="reachy_mini_conversation_app.robot_feedback"):
        feedback.observe(10.0, np.eye(4), body_yaw=0.0, antennas=(0.0, 0.0))
        feedback.observe(10.05, np.eye(4), body_yaw=0.0, antennas=(0.0, 0.0))
        assert "feedback gap" not in caplog.text
        feedback.observe(10.5, np.eye(4), body_yaw=0.0, antennas=(0.0, 0.0))
    assert "SDK pose feedback gap 450 ms; continuity epoch advanced" in caplog.text
    assert feedback.epoch == pytest.approx(10.05 + 0.18)


@pytest.mark.parametrize(
    "outcome",
    (
        "handoff",
        "left_handoff",
        "outside_envelope",
        "left_outside_envelope",
        "timeout",
        "moved_during_gap",
        "gap_before_wake",
        "stale_after_wake",
        "camera_gap_before_wake",
        "camera_stale_after_wake",
    ),
)
def test_supervised_voice_trial_arms_with_pcm_and_limits_one_wake_and_handoff(outcome):
    """Exercise the one-shot worker boundary without live audio, camera, or motors."""
    side = 1 if outcome.startswith("left_") else -1  # +1 is the robot's left (positive yaw).
    outcome = outcome.removeprefix("left_")
    from reachy_mini.io.protocol import MotorControlMode

    robot = MagicMock()
    base = create_head_pose(x=4, yaw=2, pitch=3, roll=-2, mm=True)
    robot.get_current_head_pose.return_value = base
    robot.client.get_status.return_value.state = "running"
    robot.client.get_status.return_value.backend_status.motor_control_mode = MotorControlMode.Enabled
    clock = [10.0]
    measured = [base]
    camera = [True]
    worker = MovementManager(robot, TrackingSettings(settle_time=0), supervised_voice_trial=True)
    worker._now = lambda: clock[0]
    worker.set_motion_feedback_source(lambda now: MeasuredHeadPose(now, measured[0], 0.0, 0.15, (0.1, -0.2)))

    def tick():
        worker._poll_signals(clock[0])
        worker._issue_control_command(*worker._apply_head_tracking(worker._get_primary_pose(clock[0]), clock[0]))
        if robot.set_target.call_args is not None:
            measured[0] = robot.set_target.call_args.kwargs["head"]
        clock[0] += 0.02

    assert not worker.prepare_for_start()
    worker.request_gaze_mode("voice", offscreen=True)
    tick()
    assert worker.get_status()["voice_trial_result"] == "awaiting_arm"
    worker.request_voice_trial_arm(lambda _now: camera[0], lambda _now: True)
    tick()
    assert worker.get_status()["voice_trial_result"] == "armed"
    robot.wake_up.assert_not_called()
    robot.goto_target.assert_not_called()
    robot.enable_motors.assert_not_called()
    robot.stop_head_tracking.assert_not_called()
    robot.disable_wobbling.assert_not_called()
    robot.set_automatic_body_yaw.assert_not_called()
    robot.set_target.assert_not_called()
    assert not worker.trial_accepts_wake(10.0, reserve=True)
    if outcome in {"moved_during_gap", "gap_before_wake"}:
        # A pre-wake link gap holds without writing, then re-verifies the measured ARM pose.
        worker.set_motion_feedback_source(lambda _now: None)
        for _ in range(10):
            tick()
        assert worker.get_status()["voice_trial_result"] == "armed"
        robot.set_target.assert_not_called()
        if outcome == "moved_during_gap":
            worker.set_motion_feedback_source(_fresh_motor_sample)
            tick()
            assert worker.get_status()["voice_trial_result"] == "unexpected_trial_pose"
            robot.set_target.assert_not_called()
            return
        worker.set_motion_feedback_source(lambda now: MeasuredHeadPose(now, measured[0], 1.0, 0.15, (0.1, -0.2)))
        tick()
        assert worker.get_status()["voice_trial_result"] == "armed"
        robot.set_target.assert_not_called()
    if outcome == "camera_gap_before_wake":
        # A camera stall before any wake writes nothing and keeps listening.
        camera[0] = False
        for _ in range(10):
            tick()
        assert worker.get_status()["voice_trial_result"] == "armed"
        robot.set_target.assert_not_called()
        camera[0] = True
        tick()
        assert worker.get_status()["voice_trial_result"] == "armed"
    path = (
        "handoff"
        if outcome in {"gap_before_wake", "stale_after_wake", "camera_gap_before_wake", "camera_stale_after_wake"}
        else outcome
    )

    speech_at = clock[0]
    assert worker.trial_accepts_wake(speech_at, reserve=True)
    clock[0] += 0.02
    assert not worker.trial_accepts_wake(clock[0], reserve=True)
    result = worker.publish_world_gaze(
        math.radians(45 * side),
        offscreen_frame_at=clock[0],
        offscreen_speech_at=speech_at,
        offscreen_measured_yaw=lambda: math.atan2(measured[0][1, 0], measured[0][0, 0]),
    )
    assert result["published"] and result["commanded_yaw_deg"] == pytest.approx(2.0 + 5.0 * side)
    assert not worker.trial_accepts_wake(speech_at)
    for _ in range(20):
        worker.refresh_offscreen_camera(clock[0])
        tick()
    assert robot.set_target.call_count > 0
    assert worker.get_status()["voice_trial_result"] == "seeking"
    if outcome == "stale_after_wake":
        # After a wake, a feedback gap holds the last target (nothing new is written); a gap longer than
        # the grace ends the turn without latching a motion fault, so continuous mode can listen again.
        calls = robot.set_target.call_count
        worker.set_motion_feedback_source(lambda _now: None)
        for _ in range(10):
            worker.refresh_offscreen_camera(clock[0])
            tick()
        assert worker.get_status()["voice_trial_result"] == "seeking"
        assert robot.set_target.call_count == calls
        clock[0] += 3.2
        worker.refresh_offscreen_camera(clock[0])
        tick()
        status = worker.get_status()
        assert status["voice_trial_result"] == "feedback_gap_timeout"
        assert status["motion_fault"] is None
        assert robot.set_target.call_count == calls
        return
    if outcome == "camera_stale_after_wake":
        # After a wake, a camera stall still ends the trial with no further targets.
        calls = robot.set_target.call_count
        camera[0] = False
        for _ in range(5):
            tick()
        assert worker.get_status()["voice_trial_result"] == "stale_sdk_camera"
        # The only further write is the existing hold at the measured position.
        assert robot.set_target.call_count <= calls + 1
        hold = robot.set_target.call_args.kwargs
        np.testing.assert_allclose(hold["head"], measured[0], atol=1e-7)
        assert hold["antennas"] == (0.1, -0.2) and hold["body_yaw"] == 0.15
        return
    if path != "timeout":
        faces = [(7, 400, 200)]
        robot.look_at_image.return_value = create_head_pose(yaw=2 + side * (3 if path == "handoff" else 12))
        worker.update_tracking_faces(faces, clock[0], preferred_person=7, group_selected=True, operator_mode="voice")
        assert worker.get_status()["voice_trial_result"] == "seeking"
        worker.update_tracking_faces(
            faces,
            clock[0],
            preferred_person=7,
            group_selected=True,
            operator_mode="voice",
            matched_wake_caller=True,
        )
        if path == "handoff":
            assert worker.get_status()["voice_trial_result"] == "face_handoff"
    for _ in range(125):
        worker.refresh_offscreen_camera(clock[0])
        tick()
    assert (
        worker.get_status()["voice_trial_result"]
        == {
            "handoff": "face_handoff_settled",
            "outside_envelope": "caller_outside_trial_envelope",
            "timeout": "no_face_within_trial_envelope",
        }[path]
    )
    for call in robot.set_target.call_args_list:
        command = call.kwargs["head"]
        yaw = math.degrees(math.atan2(command[1, 0], command[0, 0]))
        assert min(2.0, 2.0 + 5.0 * side) - 1e-5 <= yaw <= max(2.0, 2.0 + 5.0 * side) + 1e-5
        np.testing.assert_allclose(command[:3, 3], base[:3, 3], atol=1e-7)
        np.testing.assert_allclose(command[2], base[2], atol=1e-7)
        assert call.kwargs["antennas"] == (0.1, -0.2) and call.kwargs["body_yaw"] == 0.15
    calls = robot.set_target.call_count
    worker.request_voice_trial_arm(lambda _now: True, lambda _now: True)
    tick()
    assert robot.set_target.call_count == calls


def test_supervised_voice_trial_rejects_missing_microphone_pcm():
    """A supervised voice trial is rejected when microphone PCM is missing."""
    from reachy_mini.io.protocol import MotorControlMode

    robot = MagicMock()
    robot.client.get_status.return_value.state = "running"
    robot.client.get_status.return_value.backend_status.motor_control_mode = MotorControlMode.Enabled
    manager = MovementManager(robot, supervised_voice_trial=True)
    manager.set_motion_feedback_source(_fresh_motor_sample)
    manager.request_voice_trial_arm(lambda _now: True, lambda _now: False)
    manager._poll_signals(time.monotonic())
    assert manager.get_status()["voice_trial_result"] == "sdk_microphone_not_ready"
    assert not manager.get_status()["head_tracking_active"]
    robot.set_target.assert_not_called()


def test_voice_orientation_completion_requires_measured_settling(monkeypatch):
    """A published SDK target cannot by itself mark a measured orientation complete."""
    from reachy_mini.io.protocol import MotorControlMode

    monkeypatch.delenv("REACHY_MINI_VOICE_ORIENT_MAX_STEP_DEG", raising=False)
    robot = MagicMock()
    robot.get_current_head_pose.return_value = np.eye(4)
    robot.client.get_status.return_value.state = "running"
    robot.client.get_status.return_value.backend_status.motor_control_mode = MotorControlMode.Enabled
    manager = MovementManager(robot, TrackingSettings(settle_time=0))
    manager.set_motion_feedback_source(_fresh_motor_sample)
    clock = [100.0]
    measured = [0.0]
    manager._now = lambda: clock[0]
    manager.request_gaze_mode("voice", offscreen=True)
    manager._poll_signals(clock[0])
    assert manager.publish_world_gaze(
        math.radians(-5),
        hold_s=4,
        offscreen_frame_at=clock[0],
        offscreen_measured_yaw=lambda: measured[0],
    )["published"]
    assert not manager.get_status()["voice_orientation_reached"]
    for tick in range(145):
        clock[0] = 100.0 + tick / 60.0
        manager.refresh_offscreen_camera(clock[0])
        pose = manager._apply_head_tracking(manager._get_primary_pose(clock[0]), clock[0])
        manager._issue_control_command(*pose)
        head = robot.set_target.call_args.kwargs["head"]
        measured[0] = math.atan2(head[1, 0], head[0, 0])
    assert manager.get_status()["voice_orientation_reached"]


@pytest.mark.parametrize("tracks_feedback", (True, False))
def test_offscreen_trajectory_uses_fresh_camera_without_retargeting(monkeypatch, tracks_feedback):
    """A normal wake can travel beyond 5°, but not continue driving against lagging feedback."""
    from reachy_mini.io.protocol import MotorControlMode

    monkeypatch.delenv("REACHY_MINI_VOICE_ORIENT_MAX_STEP_DEG", raising=False)
    robot = MagicMock()
    robot.get_current_head_pose.return_value = np.eye(4)
    robot.client.get_status.return_value.state = "running"
    robot.client.get_status.return_value.backend_status.motor_control_mode = MotorControlMode.Enabled
    manager = MovementManager(robot, TrackingSettings(settle_time=0))
    manager.set_motion_feedback_source(_fresh_motor_sample)
    clock = [100.0]
    manager._now = lambda: clock[0]
    manager.request_gaze_mode("voice", offscreen=True)
    manager._poll_signals(clock[0])
    measured = [0.0]
    result = manager.publish_world_gaze(
        1.06, hold_s=4.0, offscreen_frame_at=clock[0], offscreen_measured_yaw=lambda: measured[0]
    )
    assert result["commanded_yaw_rad"] == pytest.approx(0.85)
    observation = manager._tracking_observation
    yaw_trace = []
    for tick in range(180):
        clock[0] = 100.0 + tick / 60.0
        if tick % 5 == 0:
            manager.refresh_offscreen_camera(clock[0])
        pose = manager._apply_head_tracking(manager._get_primary_pose(clock[0]), clock[0])
        manager._issue_control_command(*pose)
        head = robot.set_target.call_args.kwargs["head"]
        yaw_trace.append(math.atan2(head[1, 0], head[0, 0]))
        if tracks_feedback:
            measured[0] = yaw_trace[-1]
            assert manager._tracking_observation is observation
        elif manager.get_status()["gaze_rejection"] == "offscreen_tracking_error":
            assert manager._tracking_observation is None
            assert yaw_trace[-1] == yaw_trace[-2]
            manager.refresh_offscreen_camera(clock[0])
            assert manager._tracking_observation is None
            break
    if tracks_feedback:
        speed = np.diff(yaw_trace) * 60
        assert yaw_trace[-1] > math.radians(40)
        assert max(yaw_trace) <= 0.850001
        assert min(speed) >= -0.0001
        assert max(speed) <= manager.tracking_settings.max_speed + 0.0001
        assert max(abs(np.diff(speed))) * 60 <= manager.tracking_settings.max_acceleration + 0.001
        clock[0] += manager.tracking_settings.stale_after + 0.01
        manager.refresh_offscreen_camera(clock[0])
        pose = manager._apply_head_tracking(manager._get_primary_pose(clock[0]), clock[0])
        manager._issue_control_command(*pose)
        assert manager._tracking_observation is None
        assert manager.get_status()["gaze_rejection"] == "stale_camera_during_voice_turn"
    else:
        assert manager.get_status()["gaze_rejection"] == "offscreen_tracking_error"


def _coordinated_orient_worker(
    orient_deg, *, start_yaw_deg=44.7, start_body_deg=30.6, step_deg=15.0, body_follows=True
):
    """Build a supervised coordinated worker whose measured pose follows its own commands."""
    from reachy_mini.io.protocol import MotorControlMode

    robot = MagicMock()
    base = create_head_pose(x=4, yaw=start_yaw_deg, pitch=3, roll=-2, mm=True)
    robot.get_current_head_pose.return_value = base
    robot.client.get_status.return_value.state = "running"
    robot.client.get_status.return_value.backend_status.motor_control_mode = MotorControlMode.Enabled
    clock = [10.0]
    measured = {"head": base, "body": math.radians(start_body_deg)}
    worker = MovementManager(
        robot,
        TrackingSettings(settle_time=0),
        supervised_voice_trial=True,
        coordinated_body=True,
        trial_step_rad=math.radians(step_deg),
        orient_test_rad=math.radians(orient_deg),
    )
    worker._now = lambda: clock[0]
    worker.set_motion_feedback_source(
        lambda now: MeasuredHeadPose(
            now, measured["head"], 0.0, measured["body"], measured.get("antennas", (0.1, -0.2))
        )
    )

    def tick():
        worker._poll_signals(clock[0])
        worker._issue_control_command(*worker._apply_head_tracking(worker._get_primary_pose(clock[0]), clock[0]))
        worker.refresh_offscreen_camera(clock[0])
        if robot.set_target.call_args is not None:
            measured["head"] = robot.set_target.call_args.kwargs["head"]
            if body_follows:
                measured["body"] = robot.set_target.call_args.kwargs["body_yaw"]
            measured["antennas"] = tuple(robot.set_target.call_args.kwargs["antennas"])  # Antennas follow.
        clock[0] += 0.02

    assert not worker.prepare_for_start()
    worker.request_gaze_mode("voice", offscreen=True)
    tick()
    worker.request_voice_trial_arm(lambda _now: True, lambda _now: True)
    return worker, robot, tick, measured, base


def _yaw_deg(matrix):
    return math.degrees(math.atan2(matrix[1, 0], matrix[0, 0]))


@pytest.mark.parametrize("orient_deg", (-15.0, 15.0))
def test_coordinated_orient_test_turns_body_with_head_near_center(orient_deg):
    """The neck leads the turn (at most 25° past its ARM angle on the body); the body follows and re-centres it."""
    worker, robot, tick, measured, base = _coordinated_orient_worker(orient_deg)
    tick()
    assert worker.get_status()["voice_trial_result"] == "seeking"
    for _ in range(400):
        tick()
        if worker.get_status()["voice_trial_result"] != "seeking":
            break
    assert worker.get_status()["voice_trial_result"] == "orient_settled"
    target = 44.7 + orient_deg
    body_target = target - 14.1  # The ARM neck offset (44.7° - 30.6°) is restored once the body arrives.
    assert _yaw_deg(measured["head"]) == pytest.approx(target, abs=2.0)
    assert math.degrees(measured["body"]) == pytest.approx(body_target, abs=2.0)
    previous_body = 30.6
    for call in robot.set_target.call_args_list:
        command = call.kwargs
        yaw, body = _yaw_deg(command["head"]), math.degrees(command["body_yaw"])
        assert min(44.7, target) - 1e-4 <= yaw <= max(44.7, target) + 1e-4
        assert min(30.6, body_target) - 1e-4 <= body <= max(30.6, body_target) + 1e-4
        lead = math.copysign(1.0, orient_deg) * (yaw - body - 14.1)
        assert -1e-4 <= lead <= 25.0 + 1e-4  # The neck leads toward the turn, never away from it.
        assert abs(body - previous_body) <= math.degrees(0.3 * 0.02) + 1e-3  # Existing body speed limit.
        previous_body = body
        assert command["antennas"] == (0.1, -0.2)
        np.testing.assert_allclose(command["head"][2, 3], base[2, 3], atol=1e-7)
        np.testing.assert_allclose(command["head"][2, :3], base[2, :3], atol=1e-6)
    assert robot.set_target.call_count > 10
    robot.set_automatic_body_yaw.assert_called_with(False)


def test_coordinated_orient_test_rejects_out_of_reach_target_without_motion():
    """A turn past both limits (body at its ±125° limit, head at its head-to-body limit) is refused at ARM."""
    from reachy_mini_conversation_app.moves import _BODY_YAW_LIMIT_RAD

    body_limit = math.degrees(_BODY_YAW_LIMIT_RAD)
    worker, robot, tick, _measured, _base = _coordinated_orient_worker(
        15.0,
        start_yaw_deg=body_limit + 48.0,
        start_body_deg=body_limit,
        step_deg=15.0,
    )
    for _ in range(5):
        tick()
    assert worker.get_status()["voice_trial_result"] == "trial_envelope_outside_limits"
    robot.set_target.assert_not_called()


def test_coordinated_orient_test_stops_on_body_tracking_error():
    """A body that does not follow ends the trial; the feedback-regulated command never runs ahead of it."""
    worker, robot, tick, measured, _base = _coordinated_orient_worker(-15.0, body_follows=False)
    for _ in range(300):
        tick()
        if worker.get_status()["voice_trial_result"] != "seeking":
            break
    status = worker.get_status()
    assert status["voice_trial_result"] == "orient_not_following"
    assert status["motion_fault"] == "orient_not_following"
    commanded = [math.degrees(call.kwargs["body_yaw"]) for call in robot.set_target.call_args_list]
    # The command stayed within the 5° feedback lead of the stuck body, far from the 16.5° target.
    assert min(commanded) >= 30.6 - 5.0 - 1e-3


@pytest.mark.parametrize("side", (-1, 1))
def test_coordinated_follow_voice_wake_turns_body_finds_face_and_keeps_tracking(side):
    """End to end through the real wake path: wake -> feedback-regulated body turn -> stall -> face -> tracking.

    The simulated robot reaches each command after the measured ~0.32 s delay, and its head falls 2.5°
    short of any head-relative (neck) motion, like the physical servo residual. Camera freshness is
    refreshed only while frames "arrive", as people.py does.
    """
    from reachy_mini.io.protocol import MotorControlMode

    robot = MagicMock()
    start_yaw, start_body = (44.7, 30.6) if side < 0 else (-20.0, -10.0)
    twist = start_yaw - start_body
    base = create_head_pose(x=4, yaw=start_yaw, pitch=3, roll=-2, mm=True)
    robot.get_current_head_pose.return_value = base
    robot.client.get_status.return_value.state = "running"
    robot.client.get_status.return_value.backend_status.motor_control_mode = MotorControlMode.Enabled
    clock = [10.0]
    camera = [True]
    residual = 2.5
    sent = []
    leads = []
    head_leads = []
    measured = {"head": base, "body": math.radians(start_body)}
    feedback_on = [True]
    worker = MovementManager(
        robot,
        TrackingSettings(settle_time=0.35),
        supervised_voice_trial=True,
        coordinated_body=True,
        trial_step_rad=math.radians(90),
    )
    worker._now = lambda: clock[0]
    worker.set_motion_feedback_source(
        lambda now: (
            MeasuredHeadPose(now, measured["head"], 0.0, measured["body"], measured.get("antennas", (0.1, -0.2)))
            if feedback_on[0]
            else None
        )
    )

    def tick():
        before = len(robot.set_target.call_args_list)
        worker._poll_signals(clock[0])
        worker._issue_control_command(*worker._apply_head_tracking(worker._get_primary_pose(clock[0]), clock[0]))
        if camera[0]:
            worker.refresh_offscreen_camera(clock[0])
        if len(robot.set_target.call_args_list) > before:
            command = robot.set_target.call_args.kwargs
            leads.append(abs(math.degrees(command["body_yaw"] - measured["body"])))
            head_leads.append(abs(_yaw_deg(command["head"]) - _yaw_deg(measured["head"])))
            sent.append(command)
            delayed = sent[max(0, len(sent) - 1 - 16)]  # ~0.32 s WiFi/daemon/servo delay.
            body = math.degrees(delayed["body_yaw"])
            neck = _yaw_deg(delayed["head"]) - body
            moved = neck - twist
            neck -= math.copysign(min(residual, abs(moved)), moved)  # Servo residual on neck motion only.
            head = np.array(delayed["head"], dtype=np.float64)
            head[:3, :3] = create_head_pose(yaw=body + neck - _yaw_deg(delayed["head"]))[:3, :3] @ head[:3, :3]
            measured["head"] = head
            measured["body"] = delayed["body_yaw"]
            measured["antennas"] = tuple(delayed["antennas"])
        clock[0] += 0.02

    assert not worker.prepare_for_start()
    worker.request_gaze_mode("voice", offscreen=True)
    tick()
    worker.request_voice_trial_arm(lambda _now: camera[0], lambda _now: True)
    tick()
    assert worker.get_status()["voice_trial_result"] == "armed"
    bearing = start_yaw + side * 75.0  # Caller well outside the camera view.
    from reachy_mini_conversation_app.moves import _BODY_YAW_LIMIT_RAD

    body_limit = math.degrees(_BODY_YAW_LIMIT_RAD)
    body_target = max(-body_limit, min(body_limit, bearing - twist))  # Body travel limit (±125°).
    neck_limit = math.degrees(TrackingSettings().yaw_limit)
    # Body phase: the head rides at its ARM angle. Past the body limit the head continues on the body.
    gaze = max(body_target - neck_limit, min(body_target + neck_limit, bearing))
    head_phase = abs(gaze - (body_target + twist)) > 2.0
    assert not head_phase  # With ±125° of body travel the body alone reaches a 75° caller on either side.
    speech_at = clock[0]
    assert worker.trial_accepts_wake(speech_at, reserve=True)
    clock[0] += 0.02
    result = worker.publish_world_gaze(
        math.radians(bearing),
        offscreen_frame_at=clock[0],
        offscreen_speech_at=speech_at,
        offscreen_measured_yaw=lambda: math.atan2(measured["head"][1, 0], measured["head"][0, 0]),
    )
    assert result["published"] and result["commanded_yaw_deg"] == pytest.approx(gaze)
    for _ in range(100):
        tick()
    assert side * (math.degrees(measured["body"]) - start_body) > 8  # Visibly rotating toward the voice.
    # A 2 s WebRTC stall does not pause the audio-oriented turn: motor feedback, not frames, regulates it.
    camera[0] = False
    worker.clear_tracking_aim(preserve_offscreen=True)  # people.py expires visual evidence on the stall.
    calls, body_before = robot.set_target.call_count, math.degrees(measured["body"])
    for _ in range(100):
        tick()
    assert worker.get_status()["voice_trial_result"] == "seeking"
    assert robot.set_target.call_count > calls
    assert side * (math.degrees(measured["body"]) - body_before) > 5
    camera[0] = True
    for _ in range(900):
        tick()
        if (
            abs(math.degrees(measured["body"]) - body_target) < 1.5
            and abs(_yaw_deg(measured["head"]) - gaze) <= residual + 1.5
        ):
            break
    status = worker.get_status()
    assert status["voice_trial_result"] == "seeking" and status["motion_fault"] is None
    assert math.degrees(measured["body"]) == pytest.approx(body_target, abs=1.5)
    # Full reach: the head ends on the voice gaze, short only by the simulated servo residual and the
    # ~1.1° settling band of the shared tracking axis (well inside the camera's field of view).
    assert _yaw_deg(measured["head"]) == pytest.approx(gaze, abs=residual + 1.5)
    # Feedback regulation: the body command never led the measured body by more than 5°. While the body
    # moves, the neck leads toward the voice by at most 25° past its ARM angle (natural gaze shift), paced
    # at most 5° ahead of the measured head (face-tracking controller, feedback-paced).
    assert max(leads) <= 5.0 + 1e-6
    for command in sent:
        neck = _yaw_deg(command["head"]) - math.degrees(command["body_yaw"])
        if abs(math.degrees(command["body_yaw"]) - body_target) > 2.0:  # Body still travelling.
            # Pacing on the lagging measured head may briefly trail the body by up to the servo residual.
            assert -(residual + 0.5) <= side * (neck - twist) <= 25.0 + 1e-3
    assert max(head_leads) <= 5.0 + 1e-4  # float32 head pose
    # The caller is 6° past the commanded gaze; the detector matches them, and face tracking takes over.
    face_yaw = [gaze + side * 6.0]
    robot.look_at_image.side_effect = lambda *_a, **_k: create_head_pose(yaw=face_yaw[0])
    worker.update_tracking_faces(
        [(7, 400, 200)],
        clock[0],
        preferred_person=7,
        group_selected=True,
        operator_mode="voice",
        matched_wake_caller=True,
    )
    status = worker.get_status()
    assert status["voice_trial_result"] == "face_tracking" and status["motion_fault"] is None
    assert worker.voice_trial_graduated
    # The multiparty gaze policy owns the gaze through the existing face tracking controller.
    # The caller walks further; the group-gaze aims (people.py "social" mode) keep head and body following.
    for step in range(300):
        face_yaw[0] = gaze + side * (6.0 + min(15.0, step * 0.1))
        worker.update_tracking_faces(
            [(7, 400, 200)],
            clock[0],
            preferred_person=7,
            group_selected=True,
            operator_mode="social",
        )
        tick()
    assert worker.get_status()["motion_fault"] is None
    assert _yaw_deg(measured["head"]) == pytest.approx(face_yaw[0], abs=residual + 2.0)
    # A 4.8 s Wi-Fi motor-feedback stall while tracking (live 2026-12-07 15:00:37 latched stale_head_feedback)
    # holds with no motor writes and no fault, then tracking resumes on re-verified feedback.
    feedback_on[0] = False
    calls, stall = robot.set_target.call_count, clock[0]
    while clock[0] - stall < 5.0:
        worker.update_tracking_faces(
            [(7, 400, 200)],
            clock[0],
            preferred_person=7,
            group_selected=True,
            operator_mode="social",
        )
        tick()
    assert worker.get_status()["motion_fault"] is None and robot.set_target.call_count == calls
    feedback_on[0] = True
    for _ in range(20):
        worker.update_tracking_faces(
            [(7, 400, 200)],
            clock[0],
            preferred_person=7,
            group_selected=True,
            operator_mode="social",
        )
        tick()
    assert worker.get_status()["motion_fault"] is None
    for call in robot.set_target.call_args_list:
        body = math.degrees(call.kwargs["body_yaw"])
        assert abs(body) <= body_limit + 1e-6  # Body travel limit (±125°).
        assert abs(_yaw_deg(call.kwargs["head"]) - body) <= math.degrees(0.85) + 1e-6
        # Curiosity display: wiggle plus the voice-side ear-perk, bounded around the ARM angles.
        first, second = call.kwargs["antennas"]
        assert abs(first - 0.1) <= math.radians(18 + 14) + 1e-9 and abs(second + 0.2) <= math.radians(18 + 14) + 1e-9
    # Face tracking stays in control (the handoff status must not read as "trial over").
    assert worker.get_status()["voice_trial_result"] == "face_tracking"
    # A camera gap right after the handoff (people.py expires visual evidence) is not the caller leaving.
    worker.clear_tracking_aim(preserve_offscreen=True)
    gap_start = clock[0]
    # Even a long stall (no frames arrive) keeps face tracking: absence is judged on frames that arrive.
    while clock[0] - gap_start < 5.0:
        worker._continuous_rearm(clock[0])
        tick()
    assert worker.get_status()["voice_trial_result"] == "face_tracking" and worker.voice_trial_graduated
    # The first frame after the stall is not 5 s of absence: the count restarts when frames resume.
    worker.note_detection_frame(clock[0])
    worker._continuous_rearm(clock[0])
    assert worker.get_status()["voice_trial_result"] == "face_tracking" and worker.voice_trial_graduated
    # The caller leaves the view: after 3 s of fresh frames without the face, tracking ends and Follow
    # Voice listens again.
    for _ in range(200):
        worker.note_detection_frame(clock[0])
        worker._continuous_rearm(clock[0])
        tick()
    assert worker.get_status()["voice_trial_result"] == "face_lost"
    assert not worker.voice_trial_graduated
    calls = robot.set_target.call_count
    for _ in range(20):
        worker._continuous_rearm(clock[0])
        tick()
    assert robot.set_target.call_count == calls
    # STOP / mode change ends writes.
    worker.request_gaze_mode("off")
    tick()
    calls = robot.set_target.call_count
    for _ in range(20):
        tick()
    assert robot.set_target.call_count == calls


@pytest.mark.parametrize("failure", ["feedback_lost", "body_stuck"])
def test_audio_oriented_turn_during_camera_stall_still_stops_on_motor_feedback(failure):
    """With frames stalled, motor feedback alone still ends the turn and stops writes."""
    from reachy_mini.io.protocol import MotorControlMode

    robot = MagicMock()
    base = create_head_pose(yaw=0.0, mm=True)
    robot.get_current_head_pose.return_value = base
    robot.client.get_status.return_value.state = "running"
    robot.client.get_status.return_value.backend_status.motor_control_mode = MotorControlMode.Enabled
    clock, camera, feedback = [10.0], [True], [True]
    measured = {"head": base, "body": 0.0}
    worker = MovementManager(
        robot,
        TrackingSettings(settle_time=0.35),
        supervised_voice_trial=True,
        coordinated_body=True,
        trial_step_rad=math.radians(90),
    )
    worker._now = lambda: clock[0]
    worker.set_motion_feedback_source(
        lambda now: (
            MeasuredHeadPose(now, measured["head"], 0.0, measured["body"], measured.get("antennas", (0.1, -0.2)))
            if feedback[0]
            else None
        )
    )

    def tick():
        before = robot.set_target.call_count
        worker._poll_signals(clock[0])
        worker._issue_control_command(*worker._apply_head_tracking(worker._get_primary_pose(clock[0]), clock[0]))
        if camera[0]:
            worker.refresh_offscreen_camera(clock[0])
        if robot.set_target.call_count > before and not (failure == "body_stuck" and not camera[0]):
            measured["head"] = np.array(robot.set_target.call_args.kwargs["head"], dtype=np.float64)
            measured["body"] = robot.set_target.call_args.kwargs["body_yaw"]
            measured["antennas"] = tuple(robot.set_target.call_args.kwargs["antennas"])  # Antennas follow.
        clock[0] += 0.02

    assert not worker.prepare_for_start()
    worker.request_gaze_mode("voice", offscreen=True)
    tick()
    worker.request_voice_trial_arm(lambda _now: camera[0], lambda _now: True)
    tick()
    speech_at = clock[0]
    assert worker.trial_accepts_wake(speech_at, reserve=True)
    clock[0] += 0.02
    assert worker.publish_world_gaze(
        math.radians(70),
        offscreen_frame_at=clock[0],
        offscreen_speech_at=speech_at,
        offscreen_measured_yaw=lambda: math.atan2(measured["head"][1, 0], measured["head"][0, 0]),
    )["published"]
    for _ in range(50):
        tick()
    assert worker.get_status()["voice_trial_result"] == "seeking"
    camera[0] = False
    feedback[0] = failure != "feedback_lost"
    for _ in range(100):
        tick()
    if failure == "feedback_lost":
        clock[0] += 3.2  # Past the Wi-Fi gap grace: the turn ends quietly (no new writes during the gap).
        tick()
    status = worker.get_status()
    expected = "feedback_gap_timeout" if failure == "feedback_lost" else "orient_not_following"
    assert status["voice_trial_result"] == expected
    calls = robot.set_target.call_count
    for _ in range(50):
        tick()
    assert robot.set_target.call_count == calls


def _armed_coordinated_listener():
    from reachy_mini.io.protocol import MotorControlMode

    robot = MagicMock()
    base = create_head_pose(yaw=0.0, mm=True)
    robot.get_current_head_pose.return_value = base
    robot.client.get_status.return_value.state = "running"
    robot.client.get_status.return_value.backend_status.motor_control_mode = MotorControlMode.Enabled
    clock, feedback = [10.0], [True]
    measured = {"head": base, "body": 0.0}
    epoch = [1.0]
    worker = MovementManager(
        robot,
        TrackingSettings(settle_time=0.35),
        supervised_voice_trial=True,
        coordinated_body=True,
        trial_step_rad=math.radians(90),
    )
    worker._now = lambda: clock[0]
    worker.set_motion_feedback_source(
        lambda now: (
            MeasuredHeadPose(now, measured["head"], epoch[0], measured["body"], measured.get("antennas", (0.1, -0.2)))
            if feedback[0]
            else None
        )
    )

    def tick():
        before = robot.set_target.call_count
        worker._poll_signals(clock[0])
        worker._issue_control_command(*worker._apply_head_tracking(worker._get_primary_pose(clock[0]), clock[0]))
        worker.refresh_offscreen_camera(clock[0])
        if robot.set_target.call_count > before and not measured.get("freeze"):
            measured["head"] = np.array(robot.set_target.call_args.kwargs["head"], dtype=np.float64)
            measured["body"] = robot.set_target.call_args.kwargs["body_yaw"]
            measured["antennas"] = tuple(robot.set_target.call_args.kwargs["antennas"])  # Antennas follow.
        clock[0] += 0.02

    assert not worker.prepare_for_start()
    worker.request_gaze_mode("voice", offscreen=True)
    tick()
    worker.request_voice_trial_arm(lambda _now: True, lambda _now: True)
    tick()
    assert worker.get_status()["voice_trial_result"] == "armed"
    return worker, robot, clock, feedback, epoch, measured, tick


def test_feedback_gap_during_pending_wake_holds_then_turns_after_reverified_feedback():
    """A feedback gap during a pending wake holds, then turns once feedback is re-verified."""
    worker, robot, clock, feedback, epoch, measured, tick = _armed_coordinated_listener()
    speech_at = clock[0]
    assert worker.trial_accepts_wake(speech_at, reserve=True)
    # The link drops while the wake is being transcribed: nothing moves, the window stays open.
    feedback[0] = False
    calls = robot.set_target.call_count
    for _ in range(50):
        tick()
    assert worker.get_status()["voice_trial_result"] == "armed"
    assert robot.set_target.call_count == calls
    # A wake cannot move the robot without fresh feedback.
    assert not worker.publish_world_gaze(
        math.radians(60),
        offscreen_frame_at=clock[0],
        offscreen_speech_at=speech_at,
        offscreen_measured_yaw=lambda: None,
    )["published"]
    assert robot.set_target.call_count == calls
    # Feedback returns on a new epoch at the ARM pose: re-verified, then the retained wake turns the body.
    feedback[0], epoch[0] = True, 2.0
    tick()
    assert worker.get_status()["voice_trial_result"] == "armed"
    result = worker.publish_world_gaze(
        math.radians(60),
        offscreen_frame_at=clock[0],
        offscreen_speech_at=speech_at,
        offscreen_measured_yaw=lambda: math.atan2(measured["head"][1, 0], measured["head"][0, 0]),
    )
    assert result["published"]
    for _ in range(100):
        tick()
    assert worker.get_status()["motion_fault"] is None
    assert math.degrees(measured["body"]) > 5
    # After the wake is committed, a short feedback gap holds the last target (no new writes), then the
    # turn resumes on re-verified feedback from the new epoch without a motion fault.
    feedback[0] = False
    tick()
    calls = robot.set_target.call_count
    for _ in range(20):
        tick()
    assert robot.set_target.call_count == calls
    assert worker.get_status()["voice_trial_result"] == "seeking"
    feedback[0], epoch[0] = True, 3.0
    for _ in range(5):
        tick()
    assert robot.set_target.call_count > calls
    assert worker.get_status()["motion_fault"] is None


def test_expired_wake_reservation_does_not_block_the_next_wake():
    """An expired wake reservation does not block the next wake."""
    worker, _robot, clock, _feedback, _epoch, _measured, tick = _armed_coordinated_listener()
    first = clock[0]
    assert worker.trial_accepts_wake(first, reserve=True)  # Its bearing is later rejected; no wake is published.
    clock[0] += 1.0
    assert not worker.trial_accepts_wake(clock[0], reserve=True)  # Still inside the first wake's window.
    from reachy_mini_conversation_app.moves import _WAKE_WINDOW_S

    clock[0] = first + _WAKE_WINDOW_S + 0.5
    second = clock[0] - 0.4
    assert worker.trial_accepts_wake(second, reserve=True)


def test_coordinated_mode_rejects_large_step_without_flag():
    """Steps above 5° stay unavailable unless coordinated body motion is enabled."""
    with pytest.raises(ValueError):
        MovementManager(MagicMock(), supervised_voice_trial=True, trial_step_rad=math.radians(15))
    with pytest.raises(ValueError):
        MovementManager(MagicMock(), supervised_voice_trial=True, orient_test_rad=math.radians(5))


@pytest.mark.parametrize("target", [-1.5, 1.5])
def test_coordinated_base_assist_extends_face_tracking_reach(target: float) -> None:
    """With coordinated body motion, the existing base assist carries the gaze past the old 48.7° room limit."""
    from reachy_mini_conversation_app.moves import _BODY_YAW_LIMIT_RAD

    robot = MagicMock()
    robot.get_current_head_pose.return_value = np.eye(4)
    manager = MovementManager(robot, TrackingSettings(settle_time=0), coordinated_body=True)
    manager._handle_command("set_head_tracking", True, 0.0)
    neck_limit = TrackingSettings().yaw_limit
    previous_body = 0.0
    for tick in range(901):
        now = tick / 60
        manager._now = lambda: now
        manager._tracking_observation = (1, target, 0.0, now)
        pose = manager._apply_head_tracking(manager._get_primary_pose(now), now)
        manager._issue_control_command(*pose)
        yaw = np.arctan2(pose[0][1, 0], pose[0][0, 0])
        assert abs(yaw - pose[2]) <= neck_limit + 1e-6  # Head limit now applies relative to the body.
        assert abs(pose[2]) <= _BODY_YAW_LIMIT_RAD + 1e-9  # Body travel limit (±125°).
        assert abs(pose[2] - previous_body) * 60 <= 0.3 + 1e-8
        previous_body = pose[2]
    assert yaw == pytest.approx(target, abs=0.03)
    # The body carries the gaze (within its ±125° travel); the head stays within its limit of the body.
    assert abs(pose[2]) <= _BODY_YAW_LIMIT_RAD + 1e-9 and abs(pose[2]) > 1.0


def test_room_relative_head_limit_is_unchanged_without_coordinated_flag() -> None:
    """Default tracking keeps the existing ±48.7° room-relative head limit."""
    robot = MagicMock()
    robot.get_current_head_pose.return_value = np.eye(4)
    manager = MovementManager(robot, TrackingSettings(settle_time=0))
    manager._handle_command("set_head_tracking", True, 0.0)
    for tick in range(901):
        now = tick / 60
        manager._now = lambda: now
        manager._tracking_observation = (1, 1.5, 0.0, now)
        pose = manager._apply_head_tracking(manager._get_primary_pose(now), now)
        manager._issue_control_command(*pose)
    assert np.arctan2(pose[0][1, 0], pose[0][0, 0]) == pytest.approx(TrackingSettings().yaw_limit, abs=0.02)


def test_continuous_follow_voice_never_clears_a_motion_fault_without_operator_and_verified_recovery():
    """After a fault the worker stays stopped; only an explicit, verified clearance lets it listen again."""
    from reachy_mini.io.protocol import MotorControlMode

    robot = MagicMock()
    base = create_head_pose(yaw=3, mm=True)  # Within the re-centring band: listens at once.
    robot.get_current_head_pose.return_value = base
    robot.client.get_status.return_value.state = "running"
    robot.client.get_status.return_value.backend_status.motor_control_mode = MotorControlMode.Enabled
    clock = [10.0]
    feedback = [True]
    worker = MovementManager(
        robot,
        TrackingSettings(settle_time=0),
        supervised_voice_trial=True,
        coordinated_body=True,
        trial_step_rad=math.radians(45),
        continuous_follow_voice=True,
    )
    worker._now = lambda: clock[0]
    worker.set_motion_feedback_source(
        lambda now: MeasuredHeadPose(now, base, 0.0, 0.0, (0.1, -0.2)) if feedback[0] else None
    )

    def tick(n=1):
        for _ in range(n):
            worker._poll_signals(clock[0])
            worker._continuous_rearm(clock[0])
            worker._issue_control_command(*worker._apply_head_tracking(worker._get_primary_pose(clock[0]), clock[0]))
            clock[0] += 0.02

    worker.prepare_for_start()
    worker.request_gaze_mode("voice", offscreen=True)
    worker.request_voice_trial_arm(lambda _now: True, lambda _now: True)
    tick()
    assert worker.get_status()["voice_trial_result"] == "armed" and worker.voice_trial_generation == 1
    with worker._status_lock:
        worker._latch_motion_fault("stale_head_feedback", clock[0])
    tick(500)  # 10 s: no automatic re-arm or clearance.
    assert worker.get_status()["motion_fault"] == "stale_head_feedback" and worker.voice_trial_generation == 1
    feedback[0] = False
    assert worker.clear_motion_fault() == "feedback_not_recovered"
    feedback[0] = True
    assert worker.clear_motion_fault() == "verifying_stationary"
    clock[0] += 0.4
    assert worker.clear_motion_fault() == "cleared"
    tick(5)
    assert worker.get_status()["voice_trial_result"] == "armed" and worker.voice_trial_generation == 2


def test_only_a_lost_connection_fault_clears_itself_after_verified_recovery():
    """A failed SDK write (lost connection) resumes once feedback is back and the robot is still; others never do."""
    from reachy_mini.io.protocol import MotorControlMode

    robot = MagicMock()
    base = create_head_pose(yaw=3, mm=True)
    robot.get_current_head_pose.return_value = base
    robot.client.get_status.return_value.state = "running"
    robot.client.get_status.return_value.backend_status.motor_control_mode = MotorControlMode.Enabled
    clock = [10.0]
    feedback = [True]
    worker = MovementManager(
        robot,
        TrackingSettings(settle_time=0),
        supervised_voice_trial=True,
        coordinated_body=True,
        trial_step_rad=math.radians(45),
        continuous_follow_voice=True,
    )
    worker._now = lambda: clock[0]
    worker.set_motion_feedback_source(
        lambda now: MeasuredHeadPose(now, base, 0.0, 0.0, (0.1, -0.2)) if feedback[0] else None
    )

    def tick(n=1):
        for _ in range(n):
            worker._poll_signals(clock[0])
            worker._auto_clear_connection_fault(clock[0])
            worker._continuous_rearm(clock[0])
            worker._issue_control_command(*worker._apply_head_tracking(worker._get_primary_pose(clock[0]), clock[0]))
            clock[0] += 0.02

    worker.prepare_for_start()
    worker.request_gaze_mode("voice", offscreen=True)
    worker.request_voice_trial_arm(lambda _now: True, lambda _now: True)
    tick()
    assert worker.voice_trial_generation == 1

    # Any other fault stays latched however long the loop runs with healthy feedback.
    with worker._status_lock:
        worker._latch_motion_fault("stale_head_feedback", clock[0])
    tick(500)
    assert worker.get_status()["motion_fault"] == "stale_head_feedback" and worker.voice_trial_generation == 1
    clock[0] += 0.4
    worker.clear_motion_fault()
    clock[0] += 0.4
    assert worker.clear_motion_fault() == "cleared"
    tick(5)
    assert worker.voice_trial_generation == 2

    # A lost connection holds while feedback is missing ...
    feedback[0] = False
    clock[0] += 0.1
    with worker._status_lock:
        worker._latch_motion_fault("sdk_set_target_failed", clock[0])
    tick(250)
    assert worker.get_status()["motion_fault"] == "sdk_set_target_failed" and worker.voice_trial_generation == 2
    # ... and clears itself once fresh feedback shows the robot standing still.
    feedback[0] = True
    tick(100)
    assert worker.get_status()["motion_fault"] is None
    assert worker.voice_trial_generation == 3


def _continuous_worker(start_yaw_deg: float, start_body_deg: float, camera_fresh: bool = True):
    from reachy_mini.io.protocol import MotorControlMode

    robot = MagicMock()
    base = create_head_pose(yaw=start_yaw_deg, mm=True)
    robot.get_current_head_pose.return_value = base
    robot.client.get_status.return_value.state = "running"
    robot.client.get_status.return_value.backend_status.motor_control_mode = MotorControlMode.Enabled
    clock = [10.0]
    measured = {"head": base, "body": math.radians(start_body_deg)}
    worker = MovementManager(
        robot,
        TrackingSettings(settle_time=0.35),
        supervised_voice_trial=True,
        coordinated_body=True,
        trial_step_rad=math.radians(90),
        continuous_follow_voice=True,
    )
    worker._now = lambda: clock[0]
    worker.set_motion_feedback_source(
        lambda now: MeasuredHeadPose(
            now, measured["head"], 1.0, measured["body"], measured.get("antennas", (0.1, -0.2))
        )
    )

    def tick(n=1):
        for _ in range(n):
            before = robot.set_target.call_count
            worker._poll_signals(clock[0])
            worker._continuous_rearm(clock[0])
            worker._issue_control_command(*worker._apply_head_tracking(worker._get_primary_pose(clock[0]), clock[0]))
            worker.refresh_offscreen_camera(clock[0])
            # people.py clears the aim on every frame without a face when no wake acquisition is active.
            worker.clear_tracking_aim(preserve_offscreen=True)
            if robot.set_target.call_count > before:
                measured["head"] = np.array(robot.set_target.call_args.kwargs["head"], dtype=np.float64)
                measured["body"] = robot.set_target.call_args.kwargs["body_yaw"]
                measured["antennas"] = tuple(robot.set_target.call_args.kwargs["antennas"])  # Antennas follow.
            clock[0] += 0.02

    assert not worker.prepare_for_start()
    worker.request_gaze_mode("voice", offscreen=True)
    tick()
    worker.request_voice_trial_arm(lambda _now: camera_fresh, lambda _now: True)
    return worker, robot, clock, measured, tick


@pytest.mark.parametrize("camera_fresh", [True, False])
def test_continuous_follow_voice_recentres_body_and_head_before_listening(camera_fresh):
    """Parked at the left extreme (body 54°, head twisted 16° further), it returns to centre, then listens.

    Re-centring is regulated by motor feedback, so a frozen camera does not stop it.
    """
    worker, robot, clock, measured, tick = _continuous_worker(70.0, 54.0, camera_fresh)
    tick()
    assert worker.get_status()["voice_trial_result"] == "seeking"  # Re-centring, not listening yet.
    assert not worker.trial_accepts_wake(clock[0] - 0.01)
    for _ in range(2000):
        tick()
        if worker.get_status()["voice_trial_result"] == "armed":
            break
    status = worker.get_status()
    assert status["voice_trial_result"] == "armed" and status["motion_fault"] is None
    assert abs(math.degrees(measured["body"])) <= 2.0
    assert abs(_yaw_deg(measured["head"])) <= 4.0
    for call in robot.set_target.call_args_list:
        body = math.degrees(call.kwargs["body_yaw"])
        assert abs(body) <= math.degrees(1.0) + 1e-6
        assert abs(_yaw_deg(call.kwargs["head"]) - body) <= math.degrees(TrackingSettings().yaw_limit) + 1e-6


def test_continuous_no_face_timeout_is_not_a_fault_and_listens_again():
    """A continuous-mode no-face timeout is not a fault and listening resumes."""
    worker, _robot, clock, measured, tick = _continuous_worker(0.0, 0.0)
    tick()
    assert worker.get_status()["voice_trial_result"] == "armed"
    speech_at = clock[0]
    assert worker.trial_accepts_wake(speech_at, reserve=True)
    clock[0] += 0.02
    assert worker.publish_world_gaze(
        math.radians(40),
        offscreen_frame_at=clock[0],
        offscreen_speech_at=speech_at,
        offscreen_measured_yaw=lambda: math.atan2(measured["head"][1, 0], measured["head"][0, 0]),
    )["published"]
    seen = set()
    for _ in range(3000):
        tick()
        seen.add(worker.get_status()["voice_trial_result"])
        if "no_face_within_trial_envelope" in seen and worker.get_status()["voice_trial_result"] == "armed":
            break
    assert "no_face_within_trial_envelope" in seen
    status = worker.get_status()
    assert status["motion_fault"] is None and status["voice_trial_result"] == "armed"
    assert abs(math.degrees(measured["body"])) <= 2.0  # Re-centred before listening again.


def test_wake_during_group_gaze_tracking_redirects_without_recentre():
    """After a handoff the multiparty gaze owns the gaze; a new wake re-arms Follow Voice for that same speech."""
    worker, robot, clock, measured, tick = _continuous_worker(0.0, 0.0)
    tick()
    assert worker.get_status()["voice_trial_result"] == "armed"
    generation = worker.voice_trial_generation
    speech_at = clock[0] - 0.5
    assert not worker.request_voice_redirect(speech_at)  # Only during gaze tracking after a handoff.
    with worker._status_lock:
        worker._graduate_voice_trial_locked(clock[0])
    assert worker.voice_trial_graduated and worker._operator_mode == "social" and worker._exclusive_group_gaze
    # Group gaze tracking moved the robot off-centre (a face-lost would re-centre from here).
    measured["head"], measured["body"] = create_head_pose(yaw=50.0, mm=True), math.radians(40.0)
    from reachy_mini_conversation_app.moves import _WAKE_WINDOW_S

    assert not worker.request_voice_redirect(clock[0] - _WAKE_WINDOW_S - 1.0)  # Older than the wake window.
    assert worker.request_voice_redirect(speech_at)
    tick()
    status = worker.get_status()
    assert worker.voice_trial_generation == generation + 1 and not worker.voice_trial_graduated
    assert status["voice_trial_result"] == "armed" and status["motion_fault"] is None  # Listening, not re-centring.
    assert worker.trial_accepts_wake(speech_at, reserve=True)  # The redirecting utterance is the wake.
    calls = robot.set_target.call_count
    tick(20)
    assert robot.set_target.call_count == calls  # Nothing moves until the wake's bearing is submitted.


def _tilt_deg(matrix):
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, -float(matrix[2, 0])))))
    return pitch, math.degrees(math.atan2(float(matrix[2, 1]), float(matrix[2, 2]))), float(matrix[2, 3]) * 1000


def _woken_from_sunk_head(target_deg=40.0):
    worker, robot, clock, measured, tick = _continuous_worker(0.0, 0.0)
    # The robot rests sunk 16 mm and looking up 15° (measured on the robot, 2026-12-05).
    measured["head"] = create_head_pose(z=-16, pitch=-15, mm=True, degrees=True)
    tick()
    assert worker.get_status()["voice_trial_result"] == "armed"
    speech_at = clock[0]
    assert worker.trial_accepts_wake(speech_at, reserve=True)
    clock[0] += 0.02
    assert worker.publish_world_gaze(
        math.radians(target_deg),
        offscreen_frame_at=clock[0],
        offscreen_speech_at=speech_at,
        offscreen_measured_yaw=lambda: math.atan2(measured["head"][1, 0], measured["head"][0, 0]),
    )["published"]
    return worker, robot, clock, measured, tick


def test_wake_lifts_the_head_with_a_curious_tilt_and_looks_around_without_a_face(monkeypatch):
    """A wake lifts the head with a curious tilt and looks around when no face is found."""
    monkeypatch.setenv("REACHY_MINI_VOICE_CURIOUS_POSTURE", "1")
    worker, robot, clock, measured, tick = _woken_from_sunk_head()
    yaws = []
    for _ in range(1500):
        tick()
        trial = worker._voice_trial
        if trial is None:
            break
        if trial.scan_started is not None:
            yaws.append(_yaw_deg(robot.set_target.call_args.kwargs["head"]))
    assert yaws, "never looked around at the sound bearing"
    tilts = [_tilt_deg(call.kwargs["head"]) for call in robot.set_target.call_args_list]
    assert max(z for _p, _r, z in tilts) == pytest.approx(0.0, abs=0.1)  # Lifted to the neutral height.
    # While turning: looking slightly up, tilted toward the sound; looking around: further up.
    assert any(abs(p + 8.0) <= 0.5 and abs(r - 6.0) <= 0.5 for p, r, _z in tilts)
    assert any(abs(p + 12.0) <= 0.5 for p, _r, _z in tilts)
    target = 40.0
    assert max(yaws) >= target + 8.0 and min(yaws) <= target - 8.0  # Looked to both sides of the bearing.
    status = worker.get_status()
    assert status["motion_fault"] is None  # The no-face search ends without a fault.
    previous = None
    for call in robot.set_target.call_args_list:
        pitch, roll, _z = _tilt_deg(call.kwargs["head"])
        assert -15.0 - 1e-3 <= pitch <= 0.0 and abs(roll) <= 6.0 + 1e-3  # Tilt stays bounded.
        if previous is not None:
            assert abs(pitch - previous[0]) <= 0.5 and abs(roll - previous[1]) <= 0.5  # Slewed, never jumps.
        previous = (pitch, roll)


@pytest.mark.parametrize("curious", ["0", "1"])
def test_unexpected_head_tilt_still_stops_a_woken_turn(monkeypatch, curious):
    """An unexpected head tilt still stops a woken turn."""
    monkeypatch.setenv("REACHY_MINI_VOICE_CURIOUS_POSTURE", curious)
    worker, robot, clock, measured, tick = _woken_from_sunk_head()
    tick(30)
    assert worker._voice_trial is not None and worker.get_status()["motion_fault"] is None
    # The head drifts 5° in roll away from every recent command: the envelope stops the turn.
    worker.set_motion_feedback_source(
        lambda now: MeasuredHeadPose(
            now,
            robot.set_target.call_args.kwargs["head"] @ create_head_pose(roll=5, degrees=True),
            1.0,
            robot.set_target.call_args.kwargs["body_yaw"],
            (0.1, -0.2),
        )
    )
    tick(5)
    assert worker._voice_trial is None
    assert worker.get_status()["voice_trial_result"] == "unexpected_trial_pose"


def test_default_turn_cocks_the_head_toward_the_voice_and_still_looks_around(monkeypatch):
    """Default: pitch and height keep their ARM values; the head cocks (roll only) toward the voice, slewed."""
    monkeypatch.delenv("REACHY_MINI_VOICE_CURIOUS_POSTURE", raising=False)
    worker, robot, clock, measured, tick = _woken_from_sunk_head()
    yaws = []
    for _ in range(1500):
        tick()
        trial = worker._voice_trial
        if trial is None:
            break
        if trial.scan_started is not None:
            yaws.append(_yaw_deg(robot.set_target.call_args.kwargs["head"]))
    assert yaws and max(yaws) >= 48.0 and min(yaws) <= 32.0
    assert worker.get_status()["motion_fault"] is None
    previous_roll = 0.0
    for call in robot.set_target.call_args_list:
        pitch, roll, z = _tilt_deg(call.kwargs["head"])
        assert pitch == pytest.approx(-15.0, abs=0.05)  # Pitch unchanged (the robot's pitch deadband is large).
        assert z == pytest.approx(-16.0, abs=0.05)  # Position held (moving it trips the tilt check on the robot).
        assert -0.05 <= roll <= 9.0 + 0.05  # Head cock toward the voice (robot's left), never past 9°.
        assert abs(roll - previous_roll) <= 8.0 * 0.1 + 0.05  # Slewed at 8°/s, never jumps.
        previous_roll = roll
    assert previous_roll == pytest.approx(9.0, abs=0.1)


def test_turn_recentres_a_head_left_off_to_the_side(monkeypatch):
    """Opt-in posture: a head left 25 mm to the side (measured 2026-12-05) moves back over the body centre."""
    monkeypatch.setenv("REACHY_MINI_VOICE_CURIOUS_POSTURE", "1")
    worker, robot, clock, measured, tick = _continuous_worker(0.0, 0.0)
    measured["head"] = create_head_pose(x=15, y=-25, z=-12, pitch=-15, mm=True, degrees=True)
    tick()
    speech_at = clock[0]
    assert worker.trial_accepts_wake(speech_at, reserve=True)
    clock[0] += 0.02
    assert worker.publish_world_gaze(
        math.radians(40),
        offscreen_frame_at=clock[0],
        offscreen_speech_at=speech_at,
        offscreen_measured_yaw=lambda: math.atan2(measured["head"][1, 0], measured["head"][0, 0]),
    )["published"]
    tick(200)  # 4 s
    head = robot.set_target.call_args.kwargs["head"]
    assert math.hypot(float(head[0, 3]), float(head[1, 3])) * 1000 <= 0.1 and abs(float(head[2, 3])) * 1000 <= 0.1
    assert worker.get_status()["motion_fault"] is None


def _auto_arm_worker(**kwargs):
    from reachy_mini.io.protocol import MotorControlMode

    robot = MagicMock()
    robot.get_current_head_pose.return_value = create_head_pose()
    robot.client.get_status.return_value.state = "running"
    robot.client.get_status.return_value.backend_status.motor_control_mode = MotorControlMode.Enabled
    worker = MovementManager(
        robot,
        TrackingSettings(settle_time=0),
        supervised_voice_trial=True,
        coordinated_body=True,
        trial_step_rad=math.radians(90),
        continuous_follow_voice=True,
        **kwargs,
    )
    worker._now = lambda: 10.0
    worker.set_motion_feedback_source(lambda now: MeasuredHeadPose(now, create_head_pose(), 0.0, 0.0, (0.0, 0.0)))
    return robot, worker


def test_auto_arm_startup_settles_the_robot_before_the_worker():
    """Auto-arm startup settles the robot before the worker only when opted in."""
    robot, worker = _auto_arm_worker(startup_wake=True)
    worker.prepare_for_start()
    robot.enable_motors.assert_called()
    robot.goto_target.assert_called_once()
    # Without the opt-in the supervised trial keeps its startup motion lock.
    robot, worker = _auto_arm_worker()
    assert worker.prepare_for_start() is False
    robot.enable_motors.assert_not_called()
    robot.goto_target.assert_not_called()


def test_auto_arm_retries_a_preflight_rejection_but_never_a_motion_fault():
    """Auto-arm retries after a preflight rejection but never after a motion fault."""
    robot, worker = _auto_arm_worker(startup_wake=True)
    worker.request_gaze_mode("voice", offscreen=True)
    worker._poll_signals(10.0)
    worker.request_voice_trial_arm(lambda _now: True, lambda _now: False)
    worker._poll_signals(10.0)
    assert worker.get_status()["voice_trial_result"] == "sdk_microphone_not_ready"
    worker.retry_voice_trial_preflight()
    worker._poll_signals(10.0)
    assert worker.get_status()["voice_trial_result"] == "awaiting_arm"
    worker.request_voice_trial_arm(lambda _now: True, lambda _now: True)
    worker._poll_signals(10.0)
    assert worker.get_status()["voice_trial_result"] == "armed"
    # A motion fault is never cleared by the auto-arm retry.
    worker._voice_trial_result = "sdk_microphone_not_ready"
    worker._voice_trial = None
    worker._motion_fault = "feedback_lost"
    worker.retry_voice_trial_preflight()
    worker._poll_signals(10.0)
    assert worker.get_status()["voice_trial_result"] == "sdk_microphone_not_ready"


def test_curious_antennas_wiggle_after_a_wake_and_rest_once_the_face_is_found():
    """The curious antennas wiggle after a wake and come to rest once the face is found."""
    from reachy_mini_conversation_app.moves import _VoiceTrial, _antennas_match

    _robot, worker = _auto_arm_worker()
    rest = (0.1, -0.2)
    trial = _VoiceTrial((np.eye(4, dtype=np.float32), rest, 0.0), 0.0, lambda _now: True, 100.0, listen_at=0.0)
    trial.wake_at = 10.0
    commands = []
    for index in range(40):  # 0.8 s of the wiggle at 50 Hz
        commands.append(worker._curious_antennas(trial, rest, 10.0 + index * 0.02))
    offsets = [left - rest[0] for left, _right in commands]
    assert max(abs(o) for o in offsets) > math.radians(8)  # Visibly wiggles.
    assert all(abs(o) <= math.radians(18) + 1e-9 for o in offsets)
    assert all(abs((left - rest[0]) + (right - rest[1])) < 1e-9 for left, right in commands)  # Mirrored.
    # Measured antennas lagging the command are accepted; antennas far from any recent command are not.
    assert _antennas_match(trial, commands[-10], 10.78)
    assert not _antennas_match(trial, (rest[0] + 0.6, rest[1] - 0.6), 10.78)
    # Once the caller's face is found the antennas ease back to rest at a bounded rate.
    trial.face_id = 7
    for index in range(40):
        last = worker._curious_antennas(trial, rest, 10.8 + index * 0.02)
    assert last == pytest.approx(rest)


@pytest.mark.parametrize("side", (-1, 1))
def test_ear_perk_turns_the_voice_side_antenna_outward(side):
    """The ear perk turns the antenna on the voice's side outward."""
    from reachy_mini_conversation_app.moves import _VoiceTrial

    _robot, worker = _auto_arm_worker()
    rest = (-0.1745, 0.1745)  # SDK (right, left): each points 10° outward.
    trial = _VoiceTrial((np.eye(4, dtype=np.float32), rest, 0.0), 0.0, lambda _now: True, 100.0, listen_at=0.0)
    trial.wake_at, trial.side = 10.0, side
    for index in range(150):  # Past the wiggle: only the perk remains.
        right, left = worker._curious_antennas(trial, rest, 10.0 + index * 0.02)
    if side > 0:  # Voice on the robot's left: the left antenna turns further outward (more positive).
        assert left == pytest.approx(rest[1] + math.radians(14)) and right == pytest.approx(rest[0])
    else:  # Voice on the robot's right: the right antenna turns further outward (more negative).
        assert right == pytest.approx(rest[0] - math.radians(14)) and left == pytest.approx(rest[1])


def test_world_aim_moves_toward_a_remembered_bearing_only_after_the_handoff():
    """The world aim moves toward a remembered bearing only after the voice-turn handoff."""
    robot, worker = _auto_arm_worker()
    worker._head_tracking = True
    worker._operator_mode, worker._exclusive_group_gaze = "social", True
    # During an unfinished voice turn the remembered-audience aim is refused.
    assert not worker.update_tracking_world(-100, math.radians(-30), 10.0, group_selected=True, operator_mode="social")
    worker._voice_trial_graduated = True
    assert not worker.update_tracking_world(
        -100, math.radians(-30), 10.0, group_selected=False, operator_mode="social"
    )
    assert worker.update_tracking_world(-100, math.radians(-30), 10.0, group_selected=True, operator_mode="social")
    assert worker._tracking_observation[:3] == (-100, pytest.approx(math.radians(-30)), 0.0)
    worker._motion_fault = "feedback_lost"
    assert not worker.update_tracking_world(-100, math.radians(-30), 10.0, group_selected=True, operator_mode="social")


def test_feedback_gap_resume_still_stops_if_the_returned_pose_is_wrong():
    """Ride-through re-verifies: a pose that drifted during the gap is still a motion fault."""
    worker, robot, clock, feedback, epoch, measured, tick = _armed_coordinated_listener()
    speech_at = clock[0]
    assert worker.trial_accepts_wake(speech_at, reserve=True)
    clock[0] += 0.02
    assert worker.publish_world_gaze(
        math.radians(60),
        offscreen_frame_at=clock[0],
        offscreen_speech_at=speech_at,
        offscreen_measured_yaw=lambda: math.atan2(measured["head"][1, 0], measured["head"][0, 0]),
    )["published"]
    for _ in range(30):
        tick()
    feedback[0] = False
    for _ in range(10):
        tick()
    c, s = math.cos(math.radians(-30)), math.sin(math.radians(-30))
    measured["head"] = np.array(((c, -s, 0, 0), (s, c, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))) @ measured["head"]
    measured["freeze"] = True
    feedback[0], epoch[0] = True, 3.0
    for _ in range(5):
        tick()
    assert worker.get_status()["motion_fault"] is not None
    assert worker.get_status()["voice_trial_result"] != "seeking"


def test_a_face_in_view_while_listening_starts_group_gaze_tracking_without_a_wake():
    """A face in view while listening starts group gaze tracking without a wake."""
    worker, robot, clock, feedback, epoch, measured, tick = _armed_coordinated_listener()
    assert not worker.adopt_visible_face(7, clock[0])  # Single-trial (non-continuous) sessions never adopt.
    worker._continuous = True
    assert worker.adopt_visible_face(7, clock[0])
    status = worker.get_status()
    assert worker.voice_trial_graduated and status["voice_trial_result"] == "face_tracking"
    assert status["motion_fault"] is None


def test_face_adoption_never_overrides_a_reserved_wake_or_stale_feedback():
    """Face adoption never overrides a reserved wake or stale feedback."""
    worker, robot, clock, feedback, epoch, measured, tick = _armed_coordinated_listener()
    worker._continuous = True
    assert worker.trial_accepts_wake(clock[0], reserve=True)
    assert not worker.adopt_visible_face(7, clock[0])
    worker, robot, clock, feedback, epoch, measured, tick = _armed_coordinated_listener()
    worker._continuous = True
    feedback[0] = False
    assert not worker.adopt_visible_face(7, clock[0])
    assert not worker.adopt_visible_face(7, clock[0] - 5.0)


def test_recentre_from_a_steeply_pitched_head_levels_it_and_tolerates_sag():
    """Live 12:50:29: tracking left the head at -28° pitch; re-centring held it and a 2.5° sag faulted."""
    worker, robot, clock, measured, tick = _continuous_worker(-46.0, -36.0)
    base = create_head_pose(yaw=-46.0, pitch=-28.0, degrees=True, mm=True).astype(np.float64)
    measured["head"] = base
    robot.get_current_head_pose.return_value = base
    worker.request_voice_trial_arm(lambda _now: True, lambda _now: True)
    sag = np.array(
        (
            (math.cos(math.radians(-2.5)), 0, math.sin(math.radians(-2.5)), 0),
            (0, 1, 0, 0),
            (-math.sin(math.radians(-2.5)), 0, math.cos(math.radians(-2.5)), 0),
            (0, 0, 0, 1),
        )
    )
    pitches = []
    for _ in range(3000):
        before = robot.set_target.call_count
        worker._poll_signals(clock[0])
        worker._continuous_rearm(clock[0])
        worker._issue_control_command(*worker._apply_head_tracking(worker._get_primary_pose(clock[0]), clock[0]))
        worker.clear_tracking_aim(preserve_offscreen=True)
        if robot.set_target.call_count > before:
            head = np.array(robot.set_target.call_args.kwargs["head"], dtype=np.float64)
            pitches.append(math.degrees(math.asin(-head[2, 0])))
            measured["head"] = head @ sag  # The real head sags 2.5° below every command.
            measured["body"] = robot.set_target.call_args.kwargs["body_yaw"]
            measured["antennas"] = tuple(robot.set_target.call_args.kwargs["antennas"])
        clock[0] += 0.02
        if worker.get_status()["voice_trial_result"] == "armed":
            break
    status = worker.get_status()
    assert status["motion_fault"] is None and status["voice_trial_result"] == "armed"
    assert pitches and abs(pitches[-1]) < 3.0  # The head was levelled on the way back.


def test_turn_measured_yaw_blip_after_a_gap_holds_then_resumes_without_a_fault():
    """Live 13:02:00/13:04:42: the turn's measured-yaw source stayed empty after a gap (faulted, then timed out)."""
    worker, robot, clock, feedback, epoch, measured, tick = _armed_coordinated_listener()
    speech_at = clock[0]
    assert worker.trial_accepts_wake(speech_at, reserve=True)
    clock[0] += 0.02
    blip = [False]
    assert worker.publish_world_gaze(
        math.radians(40),
        offscreen_frame_at=clock[0],
        offscreen_speech_at=speech_at,
        offscreen_measured_yaw=lambda: None if blip[0] else math.atan2(measured["head"][1, 0], measured["head"][0, 0]),
    )["published"]
    for _ in range(30):
        tick()
    blip[0] = True  # The wake-time source stays empty (pinned to the old epoch); main feedback is fresh.
    calls = robot.set_target.call_count
    for _ in range(10):
        tick()
    # The turn re-binds to verified main feedback and keeps moving, without a fault.
    assert robot.set_target.call_count > calls
    assert worker.get_status()["motion_fault"] is None
    status = worker.get_status()
    assert status["motion_fault"] is None and status["voice_trial_result"] == "seeking"


def test_turn_that_stalls_short_of_the_bearing_still_looks_around():
    """Live 13:12:31: the head lagged ~5° behind every command and parked short of 65°, never searching."""
    worker, robot, clock, feedback, epoch, measured, tick = _armed_coordinated_listener()
    worker._continuous = True
    speech_at = clock[0]
    assert worker.trial_accepts_wake(speech_at, reserve=True)
    clock[0] += 0.02
    assert worker.publish_world_gaze(
        math.radians(65),
        offscreen_frame_at=clock[0],
        offscreen_speech_at=speech_at,
        offscreen_measured_yaw=lambda: math.atan2(measured["head"][1, 0], measured["head"][0, 0]),
    )["published"]
    c, s = math.cos(math.radians(-4.5)), math.sin(math.radians(-4.5))  # Parks past the 4° "arrived" band.
    lag = np.array(((c, -s, 0, 0), (s, c, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)))
    measured["freeze"] = True  # This loop sets the lagging measurement itself.
    yaws = []
    for _ in range(800):
        before = robot.set_target.call_count
        worker._poll_signals(clock[0])
        worker._issue_control_command(*worker._apply_head_tracking(worker._get_primary_pose(clock[0]), clock[0]))
        worker.refresh_offscreen_camera(clock[0])
        if robot.set_target.call_count > before:
            head = np.array(robot.set_target.call_args.kwargs["head"], dtype=np.float64)
            yaws.append(math.degrees(math.atan2(head[1, 0], head[0, 0])))
            measured["head"] = lag @ head if yaws[-1] > 5 else head
            measured["body"] = robot.set_target.call_args.kwargs["body_yaw"]
            measured["antennas"] = tuple(robot.set_target.call_args.kwargs["antennas"])
        clock[0] += 0.02
        trial = worker._voice_trial
        if trial is not None and trial.scan_started is not None:
            break
    trial = worker._voice_trial
    assert trial is not None and trial.scan_started is not None, (
        yaws[-1],
        worker.get_status()["voice_trial_result"],
        worker.get_status()["motion_fault"],
    )
    assert worker.get_status()["motion_fault"] is None


def test_no_face_at_the_heard_bearing_then_checks_the_mirror_direction_behind():
    """After an empty look-around at the heard bearing, the turn re-aims at the mirror direction behind.

    The array reads 0-180°: a voice 150° behind-left reads as 30° front-left. After one full look-around
    at 30° with nobody there, the turn re-aims at the mirror (150°) without a fault, keeping the body within
    90° (live 2026-12-07: the base stalled near the 110° limit) and letting the head cover the rest.
    """
    from reachy_mini_conversation_app.moves import _MIRROR_BODY_LIMIT_RAD

    worker, robot, clock, feedback, epoch, measured, tick = _armed_coordinated_listener()
    worker._trial_step_rad = math.pi
    speech_at = clock[0]
    assert worker.trial_accepts_wake(speech_at, reserve=True)
    clock[0] += 0.02
    assert worker.publish_world_gaze(
        math.radians(30),
        offscreen_frame_at=clock[0],
        offscreen_speech_at=speech_at,
        offscreen_measured_yaw=lambda: math.atan2(measured["head"][1, 0], measured["head"][0, 0]),
    )["published"]
    mirrored_at, peak_body = None, 0.0
    for i in range(6000):
        tick()
        trial = worker._voice_trial
        if trial is None:
            break
        if trial.mirror_tried and mirrored_at is None:
            mirrored_at = i
            assert math.degrees(trial.target_yaw) > 100  # Re-aimed behind on the same (left) side.
        peak_body = max(peak_body, measured["body"])
        if mirrored_at is not None and math.degrees(measured["body"]) > 85:
            break
    status = worker.get_status()
    assert mirrored_at is not None, status
    assert status["motion_fault"] is None
    assert 85 < math.degrees(measured["body"]) and peak_body <= _MIRROR_BODY_LIMIT_RAD + 1e-6


def test_wake_straight_ahead_with_nobody_in_view_turns_around():
    """A straight-ahead wake with nobody in view turns around, the body staying within 90°.

    Live 2026-12-07 14:00: "Hey Reachy" read as straight ahead (the array cannot tell front from back) with no
    face in view, and the wake ended without a turn.
    """
    from reachy_mini_conversation_app.moves import _MIRROR_BODY_LIMIT_RAD

    worker, robot, clock, feedback, epoch, measured, tick = _armed_coordinated_listener()
    worker._trial_step_rad = math.pi
    speech_at = clock[0]
    assert worker.trial_accepts_wake(speech_at, reserve=True)
    clock[0] += 0.02
    current = math.atan2(measured["head"][1, 0], measured["head"][0, 0])
    result = worker.publish_world_gaze(
        current + math.radians(1),
        offscreen_frame_at=clock[0],
        offscreen_speech_at=speech_at,
        offscreen_measured_yaw=lambda: math.atan2(measured["head"][1, 0], measured["head"][0, 0]),
        nobody_in_view=True,
    )
    assert result["published"], result
    assert math.degrees(worker._voice_trial.target_yaw) > 120  # Around toward behind, not a 1° nudge.
    peak_body = 0.0
    for _ in range(6000):
        tick()
        peak_body = max(peak_body, measured["body"])
        if worker._voice_trial is None or math.degrees(measured["body"]) > 85:
            break
    assert worker.get_status()["motion_fault"] is None
    assert math.degrees(peak_body) > 85 and peak_body <= _MIRROR_BODY_LIMIT_RAD + 1e-6


def test_wake_straight_ahead_with_someone_in_view_does_not_turn_around():
    """A straight-ahead wake with someone in view does not turn around."""
    worker, robot, clock, feedback, epoch, measured, tick = _armed_coordinated_listener()
    worker._trial_step_rad = math.pi
    speech_at = clock[0]
    assert worker.trial_accepts_wake(speech_at, reserve=True)
    clock[0] += 0.02
    current = math.atan2(measured["head"][1, 0], measured["head"][0, 0])
    result = worker.publish_world_gaze(
        current + math.radians(1),
        offscreen_frame_at=clock[0],
        offscreen_speech_at=speech_at,
        offscreen_measured_yaw=lambda: math.atan2(measured["head"][1, 0], measured["head"][0, 0]),
    )
    trial = worker._voice_trial
    assert not result["published"] or (trial is not None and abs(math.degrees(trial.target_yaw - current)) < 12)


# --- Neck-height ratchet (live 2026-12-08: commanded z -4.4 → -8.8 → -15.0 → -16.9 mm in one session) ---

_SAG_M = 0.0016  # The robot's head sits ~1.6 mm below the commanded height under load.


def _sagging_worker(start_z_m: float = -0.0044):
    worker, robot, clock, measured, tick = _continuous_worker(0.0, 0.0)
    measured["head"] = measured["head"].copy()
    measured["head"][2, 3] = start_z_m

    def sagging_tick(n=1):
        for _ in range(n):
            before = robot.set_target.call_count
            tick()
            if robot.set_target.call_count > before:
                measured["head"] = measured["head"].copy()
                measured["head"][2, 3] = float(robot.set_target.call_args.kwargs["head"][2, 3]) - _SAG_M

    sagging_tick()
    assert worker.get_status()["voice_trial_result"] == "armed"
    return worker, robot, clock, measured, sagging_tick


def _wake_cycle(worker, clock, measured, tick):
    speech_at = clock[0]
    assert worker.trial_accepts_wake(speech_at, reserve=True)
    clock[0] += 0.02
    assert worker.publish_world_gaze(
        math.radians(40),
        offscreen_frame_at=clock[0],
        offscreen_speech_at=speech_at,
        offscreen_measured_yaw=lambda: math.atan2(measured["head"][1, 0], measured["head"][0, 0]),
    )["published"]
    seen = set()
    for _ in range(3000):
        tick()
        seen.add(worker.get_status()["voice_trial_result"])
        if "no_face_within_trial_envelope" in seen and worker.get_status()["voice_trial_result"] == "armed":
            return
    raise AssertionError(f"cycle did not re-arm: {seen}")


def test_follow_voice_keeps_its_commanded_height_across_repeated_wakes():
    """Repeated wakes with a sagging head: every ARM holds the first ARM's height instead of ratcheting down."""
    worker, robot, clock, measured, tick = _sagging_worker()
    first = worker._arm_height_m
    assert first is not None and math.isclose(first, -0.0044, abs_tol=1e-6)
    for _ in range(4):
        _wake_cycle(worker, clock, measured, tick)
        assert math.isclose(worker._arm_height_m, first, abs_tol=1e-6)
        tick(5)
        assert math.isclose(float(robot.set_target.call_args.kwargs["head"][2, 3]), first, abs_tol=1e-6)
    assert worker.get_status()["motion_fault"] is None


def test_without_the_fix_the_sagging_head_ratchets_down(monkeypatch):
    """Regression guard: with the held height disabled the old behaviour (adopt the measured height) returns."""
    import reachy_mini_conversation_app.moves as moves

    monkeypatch.setattr(moves, "_ARM_HEIGHT_SAG_TOLERANCE_M", -1.0)
    worker, _robot, clock, measured, tick = _sagging_worker()
    heights = [worker._arm_height_m]
    for _ in range(3):
        _wake_cycle(worker, clock, measured, tick)
        heights.append(worker._arm_height_m)
    assert all(b < a - 0.001 for a, b in zip(heights, heights[1:]))


@pytest.mark.parametrize(
    ("measured_z", "expected"),
    [
        (-0.0060, -0.0044),  # Sagged 1.6 mm: keep the held height.
        (-0.0044, -0.0044),  # No sag.
        (-0.0200, -0.0200),  # Dropped far more than sag: the posture changed; adopt the measured height.
        (0.0000, 0.0000),  # Rose (wake_up, a hand lift): adopt the measured height.
    ],
)
def test_arm_start_height_only_corrects_sag(measured_z, expected):
    """The arm start height only corrects sag, keeping the measured rotation and position."""
    worker = MovementManager(MagicMock(), TrackingSettings(), supervised_voice_trial=True)
    worker._arm_height_m = -0.0044
    pose = create_head_pose(yaw=20.0, pitch=-7.0, roll=3.0, mm=True)
    pose[2, 3] = measured_z
    start = worker._arm_start_head(pose)
    assert math.isclose(float(start[2, 3]), expected, abs_tol=1e-6)
    np.testing.assert_allclose(start[:3, :3], pose[:3, :3], atol=1e-6)  # Rotation stays measured.
    np.testing.assert_allclose(start[:2, 3], pose[:2, 3], atol=1e-6)


def test_first_arm_and_nonfinite_height_use_the_measured_pose():
    """The first arm and a non-finite height use the measured pose."""
    worker = MovementManager(MagicMock(), TrackingSettings(), supervised_voice_trial=True)
    pose = create_head_pose(yaw=0.0, mm=True)
    pose[2, 3] = -0.007
    assert math.isclose(float(worker._arm_start_head(pose)[2, 3]), -0.007, abs_tol=1e-6)
    worker._arm_height_m = -0.004
    pose[2, 3] = math.nan
    assert math.isnan(float(worker._arm_start_head(pose)[2, 3]))


def test_motion_fault_clears_the_held_height():
    """A motion fault clears the held height."""
    worker, _robot, clock, _measured, _tick = _sagging_worker()
    assert worker._arm_height_m is not None
    with worker._status_lock:
        worker._latch_motion_fault("unexpected_trial_pose", clock[0])
    assert worker._arm_height_m is None and worker.get_status()["motion_fault"] == "unexpected_trial_pose"


def test_stale_feedback_rejects_the_arm_without_touching_the_held_height():
    """Stale feedback rejects the arm without touching the held height."""
    worker, robot, clock, measured, tick = _sagging_worker()
    held = worker._arm_height_m
    worker.set_motion_feedback_source(lambda now: None)
    with worker._status_lock:
        worker._voice_trial = None
        worker._voice_trial_result = "idle"
    calls = robot.set_target.call_count
    worker._handle_command("voice_trial_arm", (lambda _n: True, lambda _n: True), clock[0])
    assert worker.get_status()["voice_trial_result"] != "armed"
    assert worker._arm_height_m == held and robot.set_target.call_count == calls


def test_operator_stop_clears_the_held_height():
    """STOP (gaze mode off) ends the trial with a fault; the next ARM starts from the measured posture."""
    worker, _robot, clock, measured, tick = _sagging_worker()
    assert math.isclose(worker._arm_height_m, -0.0044, abs_tol=1e-6)
    measured["head"] = measured["head"].copy()
    measured["head"][2, 3] = -0.0060  # Sagged by 1.6 mm: a plain re-ARM would keep -4.4 mm.
    worker.request_gaze_mode("off")
    worker._handle_command(*worker._command_queue.get_nowait(), clock[0])
    assert worker._arm_height_m is None and worker.get_status()["voice_trial_result"] == "operator_stop"
    tick()  # Continuous mode re-ARMs from the measured posture.
    assert math.isclose(worker._arm_height_m, -0.0060, abs_tol=1e-6)


# --- Upright restore (live 2026-12-08: the head stayed lowered at -18 mm; the ratchet fix only stopped drift) ---


def _settled_manager(lowered_z_m: float, after_settle_z_m: float):
    """Build a manager whose lowered head the blocking startup settle leaves at after_settle_z_m."""
    robot = MagicMock()
    lowered = np.eye(4)
    lowered[2, 3] = lowered_z_m
    robot.get_current_head_pose.return_value = lowered
    manager = MovementManager(robot, TrackingSettings())
    assert manager.prepare_for_start() is False
    robot.goto_target.assert_called_once()
    np.testing.assert_allclose(robot.goto_target.call_args.kwargs["head"], np.eye(4))
    settled = np.eye(4)
    settled[2, 3] = after_settle_z_m
    robot.get_current_head_pose.return_value = settled
    robot.get_current_joint_positions.return_value = ([0.0] * 7, [0.0, 0.0])
    return manager, robot


def test_startup_settle_restores_and_holds_the_upright_height():
    """A sagged head after the settle is commanded at the upright height."""
    manager, _robot = _settled_manager(-0.018, -0.0016)
    assert manager._arm_height_baseline_m == 0.0 and manager._arm_height_m == 0.0
    manager.start()
    try:
        # Tracking copies the last commanded pose: it now carries the upright height, not the sagged one.
        assert math.isclose(float(manager._last_commanded_pose[0][2, 3]), 0.0, abs_tol=1e-9)
        assert math.isclose(float(manager.state.last_primary_pose[0][2, 3]), 0.0, abs_tol=1e-9)
    finally:
        manager.stop(reset_to_neutral=False)


def test_startup_does_not_force_a_head_that_did_not_rise():
    """A head still far below neutral after the settle keeps its measured height (investigate, never force)."""
    manager, _robot = _settled_manager(-0.018, -0.012)
    manager.start()
    try:
        assert math.isclose(float(manager._last_commanded_pose[0][2, 3]), -0.012, abs_tol=1e-6)
    finally:
        manager.stop(reset_to_neutral=False)


def test_without_a_startup_settle_there_is_no_upright_baseline():
    """With startup motion disabled nothing is assumed about the height."""
    robot = MagicMock()
    robot.get_current_head_pose.return_value = np.eye(4)
    manager = MovementManager(robot, TrackingSettings(), no_startup_motion=True)
    assert manager.prepare_for_start() is False
    robot.goto_target.assert_not_called()
    assert manager._arm_height_baseline_m is None and manager._arm_height_m is None


def test_stop_returns_to_the_upright_height_and_a_fault_forgets_it():
    """STOP re-ARMs upright; a motion fault falls back to the measured posture."""
    worker, _robot, clock, measured, tick = _sagging_worker(-0.0016)
    worker._hold_upright_height()
    measured["head"] = measured["head"].copy()
    measured["head"][2, 3] = -0.0030  # Sagged below upright, within tolerance.
    worker.request_gaze_mode("off")
    worker._handle_command(*worker._command_queue.get_nowait(), clock[0])
    assert worker._arm_height_m == 0.0 and worker.get_status()["voice_trial_result"] == "operator_stop"
    tick()  # Continuous mode re-ARMs: upright, not the sagged measurement.
    assert math.isclose(worker._arm_height_m, 0.0, abs_tol=1e-9)
    with worker._status_lock:
        worker._latch_motion_fault("unexpected_trial_pose", clock[0])
    assert worker._arm_height_m is None
