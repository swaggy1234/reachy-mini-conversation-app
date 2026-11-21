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


def test_detection_sequencer_rejects_duplicate_frame_id() -> None:
    seq = DetectionSequencer()
    first = DetectionResult(frame_id=3, captured_at=1.0, inferred_at=1.1, boxes=())
    duplicate = DetectionResult(frame_id=3, captured_at=1.0, inferred_at=1.2, boxes=())
    assert seq.accept(first) is True
    assert seq.accept(duplicate) is False
    assert seq.last_frame_id == 3


def test_stale_yolo_result_does_not_publish_aims(monkeypatch: pytest.MonkeyPatch) -> None:
    robot = MagicMock()
    sink = MagicMock()
    monkeypatch.setattr(
        "reachy_mini_conversation_app.people._detect_faces",
        lambda frame: [(10, 10, 20, 20, 0.9)],
    )
    tracker = PeopleGaze(robot, sink)
    old = CapturedFrame(
        frame_id=1,
        captured_at=time.monotonic() - 1.0,
        image=np.zeros((64, 64, 3), dtype=np.uint8),
    )
    tracker._infer_and_apply(old)
    assert sink.update_tracking_faces.call_count == 0


def test_preview_raw_and_annotated_share_sdk_frame() -> None:
    from reachy_mini_conversation_app.people import _FacePreview

    preview = _FacePreview()
    image = np.full((48, 64, 3), 40, dtype=np.uint8)
    preview.publish(image, [], frame_id=7, captured_at=time.monotonic())
    raw = preview.jpeg_snapshot(annotated=False)
    annotated = preview.jpeg_snapshot(annotated=True)
    assert raw.startswith(b"\xff\xd8")
    assert annotated.startswith(b"\xff\xd8")
    assert preview._frame_id == 7
    assert preview._image is not None
    assert preview._image.shape == (48, 64, 3)


def test_preview_page_defaults_to_h264_with_browser_overlay(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("REACHY_MINI_PREVIEW_MODE", raising=False)
    from reachy_mini_conversation_app.people import _FacePreview

    preview = _FacePreview()
    html = preview._page_html().decode("utf-8")
    assert preview._preview_mode == "h264"
    assert "GstWebRTCAPI" in html
    assert "8443" in html
    assert 'id="live"' in html and "<video" in html
    assert 'id="boxes"' in html
    assert "/overlay.json" in html
    assert "/vision_frame" in html
    # Default: video-only offer; Phase B flips this only when ROBOT_AUDIO=browser.
    assert "offerToReceiveAudio: !!ROBOT_AUDIO" in html or "offerToReceiveAudio: false" in html
    assert "ROBOT_AUDIO" in html


def test_preview_page_mjpeg_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REACHY_MINI_PREVIEW_MODE", "mjpeg")
    from reachy_mini_conversation_app.people import _FacePreview

    html = _FacePreview()._page_html().decode("utf-8")
    assert 'src="/raw.mjpg"' in html
    assert "GstWebRTCAPI" not in html


def test_overlay_json_uses_sdk_frame_dimensions_for_box_alignment() -> None:
    import json

    from reachy_mini_conversation_app.people import PersonTrack, _FacePreview

    preview = _FacePreview()
    image = np.full((720, 1280, 3), 40, dtype=np.uint8)
    now = time.monotonic()
    track = PersonTrack(
        id=1,
        bounding_box=(100, 200, 80, 100),
        raw_center=(140.0, 250.0),
        smoothed_center=(140.0, 250.0),
        confidence=0.9,
        first_seen=now,
        last_seen=now,
        track_age=0.0,
        missed_frames=0,
        visible=True,
        state="visible",
        identity_name="sraghvi",
        identity_id=1,
    )
    preview.publish(image, [track], frame_id=9, captured_at=time.monotonic())
    payload = json.loads(preview._overlay_json.decode("utf-8"))
    assert payload["width"] == 1280
    assert payload["height"] == 720
    assert payload["source"] == "sdk_get_frame"
    assert payload["tracks"][0]["box"] == [100, 200, 80, 100]
    assert payload["frame_id"] == 9


def test_yolo_uses_latest_frame_slot_not_second_get_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    robot = MagicMock()
    robot.media.get_frame.return_value = np.zeros((32, 32, 3), dtype=np.uint8)
    robot.get_current_head_pose.return_value = np.eye(4, dtype=np.float64)
    monkeypatch.setattr(
        "reachy_mini_conversation_app.people._detect_faces",
        lambda frame: [(8, 8, 16, 16, 0.9)],
    )
    tracker = PeopleGaze(robot, MagicMock())
    captured = tracker._capture_once()
    assert captured is not None
    calls_after_capture = robot.media.get_frame.call_count
    claimed = tracker._frame_slot.take_for_yolo()
    assert claimed is not None
    tracker._infer_and_apply(claimed)
    tracker._frame_slot.release_yolo()
    assert robot.media.get_frame.call_count == calls_after_capture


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
    now = time.monotonic()
    newer = CapturedFrame(
        frame_id=2,
        captured_at=now,
        image=np.full((240, 320, 3), 2, dtype=np.uint8),
        head_pose=np.eye(4, dtype=np.float64),
    )
    older = CapturedFrame(
        frame_id=1,
        captured_at=now - 0.05,
        image=np.full((240, 320, 3), 1, dtype=np.uint8),
        head_pose=np.eye(4, dtype=np.float64),
    )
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


def test_camera_gap_triggers_hard_webrtc_recover(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    robot = MagicMock()
    media = robot.media
    camera = MagicMock()
    camera._loop = MagicMock()
    media.camera = camera
    media.audio = camera
    media._daemon_url = "http://192.168.1.141:8000"
    media._init_webrtc = MagicMock()
    media.close = MagicMock()
    media.start_recording = MagicMock()
    media.start_playing = MagicMock()
    robot.media.get_frame.return_value = None
    monkeypatch.setenv("REACHY_MINI_CAMERA_HOST", "192.168.1.141")

    sink = MagicMock()
    tracker = PeopleGaze(robot, sink)
    tracker._last_capture_ok_at = time.monotonic() - 2.5
    tracker._capture_once()
    camera._loop.quit.assert_called()
    camera.close.assert_called()
    media._init_webrtc.assert_called()
    media.start_recording.assert_called()
    media.start_playing.assert_called()
    robot.enable_motors.assert_called()
    sink.update_tracking_faces.assert_called_with([])
    assert media.camera is not camera or media._init_webrtc.called


def test_camera_recover_respects_cooldown(monkeypatch: pytest.MonkeyPatch) -> None:
    robot = MagicMock()
    robot.media.get_frame.return_value = None
    robot.media._init_webrtc = MagicMock()
    tracker = PeopleGaze(robot, MagicMock())
    tracker._last_capture_ok_at = time.monotonic() - 3.0
    tracker._camera_recover_at = time.monotonic()
    tracker._capture_once()
    robot.media._init_webrtc.assert_not_called()
    robot.media.close.assert_not_called()
