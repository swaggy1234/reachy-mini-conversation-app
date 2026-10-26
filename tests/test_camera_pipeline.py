"""Hardware-free tests for latest-frame camera / YOLO handoff."""

from __future__ import annotations

import threading
import time
from unittest.mock import MagicMock

import numpy as np
import pytest

from reachy_mini_conversation_app.camera_pipeline import (
    CapturedFrame,
    DetectionResult,
    DetectionSequencer,
    LatestFrameSlot,
)
from reachy_mini_conversation_app.people import PeopleGaze


def _frame(frame_id: int, value: int = 0) -> CapturedFrame:
    image = np.full((8, 8, 3), value, dtype=np.uint8)
    return CapturedFrame(frame_id=frame_id, captured_at=float(frame_id), image=image)


def test_latest_frame_only_overwrites_pending() -> None:
    slot = LatestFrameSlot()
    slot.publish(_frame(1, 1))
    slot.publish(_frame(2, 2))
    claimed = slot.take_for_yolo()
    assert claimed is not None
    assert claimed.frame_id == 2
    assert int(claimed.image[0, 0, 0]) == 2
    # Idle overwrite is latest-only but not counted as busy-drop.
    assert slot.stats()["dropped_while_busy"] == 0


def test_drops_frames_while_yolo_busy() -> None:
    slot = LatestFrameSlot()
    slot.publish(_frame(1))
    first = slot.take_for_yolo()
    assert first is not None and first.frame_id == 1
    slot.publish(_frame(2))  # busy + pending empty → set pending, no drop yet
    slot.publish(_frame(3))  # busy + overwrite pending → one busy-drop
    assert slot.take_for_yolo() is None  # still busy
    slot.release_yolo()
    claimed = slot.take_for_yolo()
    assert claimed is not None and claimed.frame_id == 3
    assert slot.stats()["dropped_while_busy"] == 1


def test_detection_sequencer_rejects_out_of_order() -> None:
    seq = DetectionSequencer()
    newer = DetectionResult(frame_id=5, captured_at=1.0, inferred_at=1.1, boxes=())
    older = DetectionResult(frame_id=4, captured_at=0.9, inferred_at=1.2, boxes=())
    assert seq.accept(newer) is True
    assert seq.accept(older) is False
    assert seq.last_frame_id == 5
    assert seq.stats()["rejected_out_of_order"] == 1


def test_yolo_worker_exception_releases_busy_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    robot = MagicMock()
    robot.media.get_frame.return_value = np.zeros((32, 32, 3), dtype=np.uint8)
    robot.get_current_head_pose.return_value = np.eye(4, dtype=np.float64)
    tracker = PeopleGaze(robot, MagicMock())

    def boom(_image: np.ndarray) -> list:
        raise RuntimeError("yolo failed")

    monkeypatch.setattr("reachy_mini_conversation_app.people._detect_faces", boom)
    captured = tracker._capture_once()
    assert captured is not None
    claimed = tracker._frame_slot.take_for_yolo()
    assert claimed is not None
    with pytest.raises(RuntimeError):
        tracker._infer_and_apply(claimed)
    tracker._frame_slot.release_yolo()
    assert tracker._frame_slot.yolo_busy is False


def test_clean_worker_shutdown_joins_threads(monkeypatch: pytest.MonkeyPatch) -> None:
    robot = MagicMock()
    robot.media.get_frame.return_value = None
    monkeypatch.setattr("reachy_mini_conversation_app.people.warm_face_models", lambda: None)
    monkeypatch.setattr(
        "reachy_mini_conversation_app.face_yolo.warm_yolo_face_model", lambda model_path=None: None
    )
    tracker = PeopleGaze(robot, MagicMock())
    monkeypatch.setattr(tracker._preview, "start", lambda: None)
    tracker.start()
    assert tracker._thread is not None and tracker._thread.is_alive()
    assert tracker._yolo_thread is not None and tracker._yolo_thread.is_alive()
    tracker.stop()
    assert not tracker._thread.is_alive()
    assert not tracker._yolo_thread.is_alive()


def test_start_does_not_create_duplicate_camera_readers(monkeypatch: pytest.MonkeyPatch) -> None:
    robot = MagicMock()
    robot.media.get_frame.return_value = None
    monkeypatch.setattr("reachy_mini_conversation_app.people.warm_face_models", lambda: None)
    monkeypatch.setattr(
        "reachy_mini_conversation_app.face_yolo.warm_yolo_face_model", lambda model_path=None: None
    )
    tracker = PeopleGaze(robot, MagicMock())
    monkeypatch.setattr(tracker._preview, "start", lambda: None)
    tracker.start()
    first_cam, first_yolo = tracker._thread, tracker._yolo_thread
    tracker.start()
    assert tracker._thread is first_cam
    assert tracker._yolo_thread is first_yolo
    tracker.stop()


def test_update_tracking_faces_not_called_concurrently(monkeypatch: pytest.MonkeyPatch) -> None:
    """Serialize publishes via the tracking publish lock."""
    robot = MagicMock()
    sink = MagicMock()
    active = 0
    max_active = 0
    lock = threading.Lock()

    def slow_update(*_args, **_kwargs):
        nonlocal active, max_active
        with lock:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.05)
        with lock:
            active -= 1

    sink.update_tracking_faces.side_effect = slow_update
    tracker = PeopleGaze(robot, sink)

    def once(frame_id: int) -> None:
        image = np.zeros((64, 64, 3), dtype=np.uint8)
        result = DetectionResult(
            frame_id=frame_id,
            captured_at=float(frame_id),
            inferred_at=float(frame_id) + 0.01,
            boxes=((10, 10, 20, 20, 0.9),),
            head_pose=None,
        )
        # Bypass sequencer so this test isolates the publish lock.
        tracker._apply_detection_result(result, image)

    threads = [threading.Thread(target=once, args=(index + 1,)) for index in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)
    assert max_active == 1
    assert sink.update_tracking_faces.call_count == 4


def test_old_detection_does_not_overwrite_newer_tracking(monkeypatch: pytest.MonkeyPatch) -> None:
    robot = MagicMock()
    robot.get_current_head_pose.return_value = np.eye(4, dtype=np.float64)
    sink = MagicMock()
    boxes_by_id = {
        1: [(10, 10, 20, 20, 0.9)],
        2: [(100, 100, 20, 20, 0.9)],
    }

    def detect(image: np.ndarray):
        key = int(image[0, 0, 0])
        return boxes_by_id.get(key, [])

    monkeypatch.setattr("reachy_mini_conversation_app.people._detect_faces", detect)
    tracker = PeopleGaze(robot, sink)
    newer = CapturedFrame(frame_id=2, captured_at=2.0, image=np.full((240, 320, 3), 2, dtype=np.uint8))
    older = CapturedFrame(frame_id=1, captured_at=1.0, image=np.full((240, 320, 3), 1, dtype=np.uint8))
    tracker._infer_and_apply(newer)
    assert sink.update_tracking_faces.call_count == 1
    faces_newer = sink.update_tracking_faces.call_args.args[0]
    assert faces_newer[0][1] == 110.0  # center of 100+20/2

    before = sink.update_tracking_faces.call_count
    tracker._infer_and_apply(older)
    assert sink.update_tracking_faces.call_count == before
    assert tracker._detection_seq.last_frame_id == 2


def test_camera_loop_does_not_republish_aims_without_new_yolo(monkeypatch: pytest.MonkeyPatch) -> None:
    robot = MagicMock()
    robot.media.get_frame.return_value = np.zeros((32, 32, 3), dtype=np.uint8)
    robot.get_current_head_pose.return_value = np.eye(4, dtype=np.float64)
    sink = MagicMock()
    monkeypatch.setattr(
        "reachy_mini_conversation_app.people._detect_faces",
        lambda frame: [(8, 8, 16, 16, 0.9)],
    )
    tracker = PeopleGaze(robot, sink)
    tracker._step()
    assert sink.update_tracking_faces.call_count == 1
    # Preview / capture only — no second aim publish.
    tracker._capture_once()
    tracker._publish_preview_from_latest()
    assert sink.update_tracking_faces.call_count == 1


def test_existing_geometric_tracking_still_works() -> None:
    tracker = PeopleGaze()
    for step in range(8):
        tracker.update([(200, 200, 80, 80), (500, 220, 80, 80)], now=step * 0.1)
    assert [track.id for track in tracker.tracks()] == [1, 2]
