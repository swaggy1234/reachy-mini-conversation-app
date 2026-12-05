from unittest.mock import MagicMock

import pytest

from reachy_mini_conversation_app.moves import MovementManager
from reachy_mini_conversation_app.tools.core_tools import ToolDependencies
from reachy_mini_conversation_app.tools.head_tracking import HeadTracking


@pytest.mark.asyncio
async def test_head_tracking_enables_and_disables() -> None:
    """The tool forwards the toggle to the movement manager."""
    deps = ToolDependencies(reachy_mini=MagicMock(), movement_manager=MagicMock())

    result = await HeadTracking()(deps, enabled=True)
    deps.movement_manager.set_head_tracking.assert_called_with(True)
    assert result == {"status": "following"}

    result = await HeadTracking()(deps, enabled=False)
    deps.movement_manager.set_head_tracking.assert_called_with(False)
    assert result == {"status": "stopped following"}


@pytest.mark.asyncio
async def test_head_tracking_reports_operator_rejection() -> None:
    """Operator Off cannot be silently rearmed by the conversation tool."""
    robot = MagicMock()
    manager = MovementManager(robot)
    manager.request_gaze_mode("off")
    manager._poll_signals(1.0)
    deps = ToolDependencies(reachy_mini=robot, movement_manager=manager)

    result = await HeadTracking()(deps, enabled=True)

    assert "error" in result
    assert not manager.head_tracking_enabled()
    robot.set_target.assert_not_called()
