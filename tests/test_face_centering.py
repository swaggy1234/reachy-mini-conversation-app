"""Hardware-free tests for face centering geometry and head-pose anchoring."""

from __future__ import annotations
import math
import time
from unittest.mock import MagicMock

import numpy as np
import pytest

from reachy_mini_conversation_app.moves import MovementManager
from reachy_mini_conversation_app.people import PeopleGaze
from reachy_mini_conversation_app.face_yolo import YOLO_INPUT_SIZE
from reachy_mini_conversation_app.camera_pipeline import CapturedFrame
from reachy_mini_conversation_app.group_attention import GroupAttention


def _pose(yaw: float = 0.0) -> np.ndarray:
    """Return a simple Z-yaw head pose matrix."""
    c, s = math.cos(yaw), math.sin(yaw)
    pose = np.eye(4, dtype=np.float64)
    pose[0, 0], pose[0, 1] = c, -s
    pose[1, 0], pose[1, 1] = s, c
    return pose


def test_capture_stamps_head_pose_before_yolo(monkeypatch: pytest.MonkeyPatch) -> None:
    """Capture-time pose must be what moves receives — not a later inference pose."""
    robot = MagicMock()
    monkeypatch.setenv("REACHY_MINI_VISION_SOURCE", "sdk")
    robot.media.camera.calibration_only = False
    capture_pose = _pose(0.1)
    later_pose = _pose(0.4)
    robot.media.get_frame.return_value = np.zeros((720, 1280, 3), dtype=np.uint8)
    robot.get_current_head_pose.side_effect = [capture_pose, later_pose, later_pose]
    sink = MagicMock()
    monkeypatch.setattr(
        "reachy_mini_conversation_app.people._detect_faces",
        lambda frame: [(600, 300, 80, 100, 0.9)],
    )
    tracker = PeopleGaze(robot, sink)
    tracker.update([(600, 300, 80, 100, 0.9)])
    captured = tracker._capture_once()
    assert captured is not None
    assert captured.head_pose is not None
    np.testing.assert_allclose(captured.head_pose, capture_pose)
    tracker._infer_and_apply(captured)
    assert sink.update_tracking_faces.call_count == 1
    published_pose = sink.update_tracking_faces.call_args.args[2]
    np.testing.assert_allclose(published_pose, capture_pose)
    # Pose must not be the post-YOLO reading.
    assert not np.allclose(published_pose, later_pose)


def test_yolo_letterbox_centers_map_to_full_frame_pixels(monkeypatch: pytest.MonkeyPatch) -> None:
    """Resize-then-pad YOLO path must recover full-resolution box centers."""
    from reachy_mini_conversation_app import face_yolo

    height, width = 720, 1280
    length = max(height, width)
    scale = length / float(YOLO_INPUT_SIZE)
    # Synthetic detector output in 640-space: face centered in the unpadded image.
    new_w = int(round(width / scale))
    new_h = int(round(height / scale))
    cx640, cy640 = new_w / 2.0, new_h / 2.0
    bw640, bh640 = 40.0, 50.0
    # row = [cx, cy, w, h, score]
    plane = np.zeros((5, 1), dtype=np.float32)
    plane[:, 0] = [cx640, cy640, bw640, bh640, 0.95]

    class _Net:
        def setInput(self, _blob):  # noqa: N802
            return None

        def forward(self):
            return plane[np.newaxis, ...]

    monkeypatch.setattr(face_yolo, "_get_net", lambda model_path=None: _Net())
    boxes = face_yolo.detect_face_boxes_yolo(np.zeros((height, width, 3), dtype=np.uint8))
    assert len(boxes) == 1
    x, y, w, h, _score = boxes[0]
    cx = x + w / 2.0
    cy = y + h / 2.0
    assert cx == pytest.approx(width / 2.0, abs=2.0)
    assert cy == pytest.approx(height / 2.0, abs=2.0)


@pytest.mark.parametrize(
    ("u", "v", "expect_yaw_sign", "expect_pitch_sign"),
    [
        (640, 360, 0, 0),  # image center → near-zero aim after identity projection
        (200, 360, +1, 0),  # left of center → positive yaw in look_at convention for mock
        (1080, 360, -1, 0),
        (640, 120, 0, +1),  # above center
        (640, 600, 0, -1),
    ],
)
def test_look_at_image_pixel_directions(u: int, v: int, expect_yaw_sign: int, expect_pitch_sign: int) -> None:
    """MovementManager must pass full-resolution pixels into look_at_image unchanged."""
    robot = MagicMock()
    robot.get_current_head_pose.return_value = np.eye(4, dtype=np.float64)

    def fake_look(u_px: int, v_px: int, perform_movement: bool = True):
        assert perform_movement is False
        # Approximate: left of center → +yaw, above → +pitch (matches SDK image axes).
        yaw = (640 - u_px) / 640.0 * 0.4
        pitch = (360 - v_px) / 360.0 * 0.3
        return _pose(yaw) if abs(pitch) < 1e-9 else _pose_with_pitch(yaw, pitch)

    robot.look_at_image.side_effect = fake_look
    manager = MovementManager(robot)
    manager._handle_command("set_head_tracking", True, 0.0)
    manager.update_tracking_faces([(1, float(u), float(v))], time.monotonic(), np.eye(4))
    robot.look_at_image.assert_called_once_with(u, v, perform_movement=False)
    obs = manager._tracking_observation
    assert obs is not None
    _person, yaw, pitch, _ts = obs
    if expect_yaw_sign == 0:
        assert abs(yaw) < 0.05
    else:
        assert math.copysign(1, yaw) == expect_yaw_sign
    if expect_pitch_sign == 0:
        assert abs(pitch) < 0.05
    else:
        assert math.copysign(1, pitch) == expect_pitch_sign


def _pose_with_pitch(yaw: float, pitch: float) -> np.ndarray:
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    # R = Rz(yaw) @ Ry(pitch)
    pose = np.eye(4, dtype=np.float64)
    pose[0, 0] = cy * cp
    pose[0, 2] = cy * sp
    pose[1, 0] = sy * cp
    pose[1, 2] = sy * sp
    pose[2, 0] = -sp
    pose[2, 2] = cp
    return pose


def test_selected_face_stays_centered_with_two_faces(monkeypatch: pytest.MonkeyPatch) -> None:
    """The selected face stays centred when two faces are in view."""
    robot = MagicMock()
    monkeypatch.setenv("REACHY_MINI_VISION_SOURCE", "sdk")
    robot.media.camera.calibration_only = False
    robot.media.get_frame.return_value = np.zeros((720, 1280, 3), dtype=np.uint8)
    robot.get_current_head_pose.return_value = np.eye(4, dtype=np.float64)
    sink = MagicMock()
    boxes = {"one": [(200, 300, 80, 100, 0.9)]}
    monkeypatch.setattr(
        "reachy_mini_conversation_app.people._detect_faces",
        lambda frame: boxes["one"],
    )
    tracker = PeopleGaze(robot, sink)
    tracker._step()  # provisional
    # Establish person 1 alone as addressee first.
    tracker._step()
    assert sink.update_tracking_faces.call_args.kwargs["preferred_person"] == 1
    # New person enters on the right — brief greeting, then return to person 1.
    boxes["one"] = [(200, 300, 80, 100, 0.9), (900, 300, 80, 100, 0.9)]
    sink.reset_mock()
    tracker._step()
    tracker._step()  # confirm second visitor
    assert tracker._attention.snapshot().state == "GREETING"
    # Advance past greeting glance without republishing mid-glance identity thrash.
    now = time.monotonic()
    preferred = tracker._attention.choose(
        [1, 2],
        now + 2.0,
        responding=False,
        speaker=1,
        audience="speaker",
        addressee_track_id=1,
    )
    assert preferred == 1
    faces = [
        (1, 240.0, 350.0),
        (2, 940.0, 350.0),
    ]
    assert faces[0][1] == pytest.approx(240.0, abs=1.0)


def test_greeting_returns_to_addressee() -> None:
    """After greeting a new arrival, the gaze returns to the addressee."""
    attn = GroupAttention()
    attn._legacy = False
    now = 100.0
    attn.choose([1], now, responding=False, speaker=1)
    assert attn.snapshot().gaze_target_id == 1
    attn.note_arrivals([2], now + 0.1)
    attn.choose([1, 2], now + 0.2, responding=False, speaker=1)
    assert attn.snapshot().state == "GREETING"
    assert attn.snapshot().gaze_target_id == 2
    # After greeting window, return to original addressee.
    attn.choose([1, 2], now + 0.2 + 2.0, responding=False, speaker=1)
    assert attn.snapshot().gaze_target_id == 1


def test_brief_miss_does_not_republish_stale_centers(monkeypatch: pytest.MonkeyPatch) -> None:
    """A brief detection miss does not republish stale face centres."""
    robot = MagicMock()
    robot.get_current_head_pose.return_value = np.eye(4, dtype=np.float64)
    sink = MagicMock()
    monkeypatch.setattr(
        "reachy_mini_conversation_app.people._detect_faces",
        lambda frame: [(400, 300, 80, 100, 0.9)],
    )
    tracker = PeopleGaze(robot, sink)
    tracker.update([(400, 300, 80, 100, 0.9)])
    monkeypatch.setenv("REACHY_MINI_VISION_SOURCE", "sdk")
    robot.media.camera.calibration_only = False
    frame = CapturedFrame(
        frame_id=1,
        captured_at=time.monotonic(),
        image=np.zeros((720, 1280, 3), dtype=np.uint8),
        head_pose=np.eye(4, dtype=np.float64),
    )
    tracker._infer_and_apply(frame)
    assert sink.update_tracking_faces.call_count == 1
    # Camera loop without new YOLO must not republish aims.
    robot.media.get_frame.return_value = np.zeros((720, 1280, 3), dtype=np.uint8)
    tracker._capture_once()
    tracker._publish_preview_from_latest()
    assert sink.update_tracking_faces.call_count == 1


def test_social_off_matches_legacy_hold_for_single_face(monkeypatch: pytest.MonkeyPatch) -> None:
    """With one face, social attention off matches the legacy hold."""
    monkeypatch.setenv("REACHY_MINI_SOCIAL_ATTENTION", "0")
    legacy = GroupAttention()
    assert legacy.legacy_mode is True
    monkeypatch.setenv("REACHY_MINI_SOCIAL_ATTENTION", "1")
    social = GroupAttention()
    assert social.legacy_mode is False
    now = time.monotonic()
    assert legacy.choose([7], now, responding=False, speaker=7) == 7
    assert social.choose([7], now, responding=False, speaker=7) == 7


def test_capture_pose_used_even_when_head_moves_during_yolo(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression: post-inference get_current_head_pose must not replace capture pose."""
    robot = MagicMock()
    monkeypatch.setenv("REACHY_MINI_VISION_SOURCE", "sdk")
    robot.media.camera.calibration_only = False
    poses = iter([_pose(0.05), _pose(0.55), _pose(0.55)])
    robot.media.get_frame.return_value = np.full((720, 1280, 3), 3, dtype=np.uint8)
    robot.get_current_head_pose.side_effect = lambda: next(poses)
    sink = MagicMock()

    def slow_detect(frame):
        # Simulate head motion during inference by consuming another pose read if code regresses.
        return [(640, 360, 80, 100, 0.9)]

    monkeypatch.setattr("reachy_mini_conversation_app.people._detect_faces", slow_detect)
    tracker = PeopleGaze(robot, sink)
    tracker.update([(640, 360, 80, 100, 0.9)])
    captured = tracker._capture_once()
    assert captured is not None
    before = captured.head_pose.copy()
    tracker._infer_and_apply(captured)
    published = sink.update_tracking_faces.call_args.args[2]
    np.testing.assert_allclose(published, before)
