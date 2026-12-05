from types import SimpleNamespace
from unittest.mock import MagicMock, call

import numpy as np

from reachy_mini.reachy_mini import SLEEP_HEAD_POSE
from reachy_mini_conversation_app.moves import MovementManager
from reachy_mini_conversation_app import daemon_api, app_lifecycle
from reachy_mini_conversation_app.tools.core_tools import ToolDependencies


def test_request_stop_current_app_posts_to_daemon(monkeypatch) -> None:
    """The app stop request should call the connected Reachy daemon endpoint."""

    class FakeResponse:
        def __enter__(self) -> "FakeResponse":
            return self

        def __exit__(self, *_args: object) -> None:
            pass

        def read(self) -> bytes:
            return b"{}"

    def fake_urlopen(request, timeout):
        assert request.full_url == "http://192.168.1.42:8000/api/apps/stop-current-app"
        assert request.get_method() == "POST"
        assert timeout == 2.0
        return FakeResponse()

    monkeypatch.setattr(daemon_api.urllib.request, "urlopen", fake_urlopen)
    robot = SimpleNamespace(client=SimpleNamespace(host="192.168.1.42", port=8000))

    assert app_lifecycle.request_stop_current_app(robot, MagicMock())


def test_wake_up_if_sleeping_enables_motors_before_wake_up() -> None:
    """Startup should enable sleeping motors before playing the wake-up movement."""
    robot = MagicMock()
    robot.get_current_head_pose.return_value = SLEEP_HEAD_POSE.copy()

    assert MovementManager(robot).prepare_for_start()

    robot.get_current_joint_positions.assert_not_called()
    assert robot.method_calls == [
        call.stop_head_tracking(),
        call.disable_wobbling(),
        call.get_current_head_pose(),
        call.enable_motors(),
        call.wake_up(),
        call.enable_motors(),
    ]


def test_startup_settles_non_sleep_head_pose_upright() -> None:
    """A partially lowered or tilted head must not become the tracking baseline."""
    robot = MagicMock()
    robot.get_current_head_pose.return_value = np.eye(4)

    assert not MovementManager(robot).prepare_for_start()

    robot.get_current_joint_positions.assert_not_called()
    assert robot.enable_motors.call_count == 2
    robot.wake_up.assert_not_called()
    np.testing.assert_array_equal(robot.goto_target.call_args.kwargs["head"], np.eye(4))
    assert robot.goto_target.call_args.kwargs["duration"] == 2.0
    assert robot.goto_target.call_args.kwargs["body_yaw"] == 0.0


def test_run_go_to_sleep_tool_uses_runtime_callback() -> None:
    """Synchronous lifecycle paths should enter through the go_to_sleep tool."""
    expected = {"status": "sleeping"}
    go_to_sleep = MagicMock(return_value=expected)
    deps = ToolDependencies(
        reachy_mini=MagicMock(),
        movement_manager=MagicMock(),
        go_to_sleep=go_to_sleep,
    )

    result = app_lifecycle.run_go_to_sleep_tool(deps, MagicMock())

    assert result == expected
    go_to_sleep.assert_called_once_with()


def test_request_stop_current_app_returns_false_on_urlerror(monkeypatch) -> None:
    """A daemon that is unreachable is reported as a failed stop, not an exception."""

    def fake_urlopen(request, timeout):
        raise daemon_api.urllib.error.URLError("connection refused")

    monkeypatch.setattr(daemon_api.urllib.request, "urlopen", fake_urlopen)
    robot = SimpleNamespace(client=SimpleNamespace(host="192.168.1.42", port=8000))

    assert not app_lifecycle.request_stop_current_app(robot, MagicMock())


def test_wake_up_if_sleeping_handles_pose_read_failure() -> None:
    """A robot that cannot report its pose skips the wake-up movement."""
    robot = MagicMock()
    robot.get_current_head_pose.side_effect = RuntimeError("no telemetry")

    assert not MovementManager(robot).prepare_for_start()
    robot.wake_up.assert_not_called()


def test_wake_up_if_sleeping_reports_wake_up_failure() -> None:
    """A wake-up movement that fails is reported without raising."""
    robot = MagicMock()
    robot.get_current_head_pose.return_value = SLEEP_HEAD_POSE.copy()
    robot.wake_up.side_effect = RuntimeError("motor fault")

    assert not MovementManager(robot).prepare_for_start()
    robot.wake_up.assert_called_once_with()


def test_wake_up_if_sleeping_ignores_malformed_pose() -> None:
    """Missing measured feedback prevents startup motion."""
    robot = MagicMock()
    robot.get_current_head_pose.return_value = "not-a-pose"

    assert not MovementManager(robot).prepare_for_start()
    robot.wake_up.assert_not_called()
    robot.goto_target.assert_not_called()


def test_wake_up_if_sleeping_ignores_wrong_shape_pose() -> None:
    """A malformed measured pose prevents startup motion."""
    robot = MagicMock()
    robot.get_current_head_pose.return_value = np.eye(3)

    assert not MovementManager(robot).prepare_for_start()
    robot.wake_up.assert_not_called()
    robot.goto_target.assert_not_called()


def test_run_go_to_sleep_tool_reports_tool_failure(monkeypatch) -> None:
    """A crash inside the go_to_sleep tool is surfaced as an error dict, not raised."""

    class _BoomTool:
        async def __call__(self, deps: object) -> dict[str, object]:
            raise RuntimeError("boom")

    monkeypatch.setattr(app_lifecycle, "GoToSleep", _BoomTool)
    deps = ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock())

    result = app_lifecycle.run_go_to_sleep_tool(deps, MagicMock())

    assert "error" in result
    assert "boom" in str(result["error"])
