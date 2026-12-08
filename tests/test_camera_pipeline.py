"""Hardware-free tests for latest-frame camera / YOLO handoff."""

from __future__ import annotations
import time
import threading
from unittest.mock import MagicMock

import numpy as np
import pytest

from reachy_mini_conversation_app.people import PeopleGaze
from reachy_mini_conversation_app.camera_pipeline import (
    CapturedFrame,
    DetectionResult,
    LatestFrameSlot,
    DetectionSequencer,
)


def _frame(frame_id: int, value: int = 0) -> CapturedFrame:
    image = np.full((8, 8, 3), value, dtype=np.uint8)
    return CapturedFrame(frame_id=frame_id, captured_at=float(frame_id), image=image)


def test_latest_frame_only_overwrites_pending() -> None:
    """The latest-frame slot keeps only the newest pending frame without counting idle overwrites as drops."""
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
    """Frames overwritten while YOLO is busy are counted as busy drops."""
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
    """The detection sequencer rejects results older than the last accepted frame."""
    seq = DetectionSequencer()
    newer = DetectionResult(frame_id=5, captured_at=1.0, inferred_at=1.1, boxes=())
    older = DetectionResult(frame_id=4, captured_at=0.9, inferred_at=1.2, boxes=())
    assert seq.accept(newer) is True
    assert seq.accept(older) is False
    assert seq.last_frame_id == 5
    assert seq.stats()["rejected_out_of_order"] == 1


def test_detection_sequencer_rejects_duplicate_frame_id() -> None:
    """The detection sequencer rejects a duplicate frame id."""
    seq = DetectionSequencer()
    first = DetectionResult(frame_id=3, captured_at=1.0, inferred_at=1.1, boxes=())
    duplicate = DetectionResult(frame_id=3, captured_at=1.0, inferred_at=1.2, boxes=())
    assert seq.accept(first) is True
    assert seq.accept(duplicate) is False
    assert seq.last_frame_id == 3


def test_stale_yolo_result_does_not_publish_aims(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stale YOLO result does not publish aim targets."""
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
    """Raw and annotated preview snapshots are both JPEGs of the same SDK frame."""
    from reachy_mini_conversation_app.face_preview import FacePreview

    preview = FacePreview()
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
    """The preview page defaults to H.264 WebRTC with a browser-drawn box overlay."""
    monkeypatch.delenv("REACHY_MINI_PREVIEW_MODE", raising=False)
    from reachy_mini_conversation_app.face_preview import FacePreview

    preview = FacePreview()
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
    """The MJPEG preview mode serves the raw stream and the attention mode controls."""
    monkeypatch.setenv("REACHY_MINI_PREVIEW_MODE", "mjpeg")
    from reachy_mini_conversation_app.face_preview import FacePreview

    html = FacePreview()._page_html().decode("utf-8")
    assert 'src="/raw.mjpg"' in html
    assert "GstWebRTCAPI" not in html
    for mode in ("off", "face", "voice", "social", "shadow"):
        assert f'<option value="{mode}">' in html
    assert 'id="offscreenVoice"' in html


def test_overlay_json_uses_sdk_frame_dimensions_for_box_alignment() -> None:
    """The overlay JSON reports SDK frame dimensions so boxes align with the video."""
    import json

    from reachy_mini_conversation_app.face_preview import FacePreview
    from reachy_mini_conversation_app.camera_pipeline import PersonTrack

    preview = FacePreview()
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
        provisional=False,
        identity_name="sraghvi",
        identity_id=1,
    )
    preview.set_vision_source("sdk_get_frame")
    preview.publish(image, [track], frame_id=9, captured_at=time.monotonic())
    payload = json.loads(preview._overlay_json.decode("utf-8"))
    assert payload["width"] == 1280
    assert payload["height"] == 720
    assert payload["source"] == "sdk_get_frame"
    assert payload["tracks"][0]["box"] == [100, 200, 80, 100]
    assert payload["frame_id"] == 9


def test_yolo_uses_latest_frame_slot_not_second_get_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    """YOLO consumes the latest-frame slot instead of calling get_frame a second time."""
    robot = MagicMock()
    monkeypatch.setenv("REACHY_MINI_VISION_SOURCE", "sdk")
    robot.media.camera.calibration_only = False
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
    """An exception in the YOLO worker releases the busy flag."""
    robot = MagicMock()
    monkeypatch.setenv("REACHY_MINI_VISION_SOURCE", "sdk")
    robot.media.camera.calibration_only = False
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


def test_frames_use_the_measured_pose_available_at_receipt(monkeypatch: pytest.MonkeyPatch) -> None:
    """A frame never borrows a later pose or a stale SDK cache entry."""
    monkeypatch.setenv("REACHY_MINI_VISION_SOURCE", "sdk")
    robot = MagicMock()
    robot.client.head_pose_received = threading.Event()
    robot.media.camera.calibration_only = False
    robot.media.get_frame.return_value = np.zeros((32, 32, 3), dtype=np.uint8)
    tracker = PeopleGaze(robot)
    stamp = 10.0
    monkeypatch.setattr("reachy_mini_conversation_app.people.time.monotonic", lambda: stamp)
    initial_pose = np.eye(4)
    subsequent_pose = initial_pose.copy()
    subsequent_pose[0, 3] = 0.01
    tracker._head_feedback.observe(9.95, initial_pose)
    tracker._head_feedback.observe(10.01, subsequent_pose)

    captured = tracker._capture_once()
    assert captured is not None
    np.testing.assert_array_equal(captured.head_pose, initial_pose)

    stamp = 10.3
    captured = tracker._capture_once()
    assert captured is not None
    assert captured.head_pose is None
    robot.get_current_head_pose.assert_not_called()


def test_clean_worker_shutdown_joins_threads(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stopping the tracker joins its worker threads cleanly."""
    robot = MagicMock()
    monkeypatch.setenv("REACHY_MINI_VISION_SOURCE", "sdk")
    robot.media.camera.calibration_only = False
    robot.media.get_frame.return_value = None
    monkeypatch.setattr("reachy_mini_conversation_app.people.warm_face_models", lambda: None)
    monkeypatch.setattr("reachy_mini_conversation_app.face_yolo.warm_yolo_face_model", lambda model_path=None: None)
    tracker = PeopleGaze(robot, MagicMock())
    monkeypatch.setattr(tracker._preview, "start", lambda: None)
    tracker.start()
    assert tracker._thread is not None and tracker._thread.is_alive()
    assert tracker._yolo_thread is not None and tracker._yolo_thread.is_alive()
    tracker.stop()
    assert not tracker._thread.is_alive()
    assert not tracker._yolo_thread.is_alive()


def test_start_does_not_create_duplicate_camera_readers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Starting the tracker twice does not create duplicate camera readers."""
    robot = MagicMock()
    monkeypatch.setenv("REACHY_MINI_VISION_SOURCE", "sdk")
    robot.media.camera.calibration_only = False
    robot.media.get_frame.return_value = None
    monkeypatch.setattr("reachy_mini_conversation_app.people.warm_face_models", lambda: None)
    monkeypatch.setattr("reachy_mini_conversation_app.face_yolo.warm_yolo_face_model", lambda model_path=None: None)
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
    tracker.update([(8, 8, 52, 52, 0.9)])

    def once(frame_id: int) -> None:
        image = np.zeros((64, 64, 3), dtype=np.uint8)
        captured_at = time.monotonic()
        result = DetectionResult(
            frame_id=frame_id,
            captured_at=captured_at,
            inferred_at=captured_at,
            boxes=((8, 8, 52, 52, 0.9),),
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
    """An older detection does not overwrite tracking from a newer frame."""
    robot = MagicMock()
    robot.get_current_head_pose.return_value = np.eye(4, dtype=np.float64)
    sink = MagicMock()
    boxes_by_id = {
        1: [(8, 8, 52, 52, 0.9)],
        2: [(100, 100, 60, 60, 0.9)],
    }

    def detect(image: np.ndarray):
        key = int(image[0, 0, 0])
        return boxes_by_id.get(key, [])

    monkeypatch.setattr("reachy_mini_conversation_app.people._detect_faces", detect)
    tracker = PeopleGaze(robot, sink)
    tracker.update(boxes_by_id[2])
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
    assert faces_newer[0][1] == 130.0  # center of 100+60/2

    before = sink.update_tracking_faces.call_count
    tracker._infer_and_apply(older)
    assert sink.update_tracking_faces.call_count == before
    assert tracker._detection_seq.last_frame_id == 2


def test_camera_loop_does_not_republish_aims_without_new_yolo(monkeypatch: pytest.MonkeyPatch) -> None:
    """The camera loop does not republish aims until a new YOLO result arrives."""
    robot = MagicMock()
    monkeypatch.setenv("REACHY_MINI_VISION_SOURCE", "sdk")
    robot.media.camera.calibration_only = False
    robot.media.get_frame.return_value = np.zeros((96, 96, 3), dtype=np.uint8)
    robot.get_current_head_pose.return_value = np.eye(4, dtype=np.float64)
    sink = MagicMock()
    monkeypatch.setattr(
        "reachy_mini_conversation_app.people._detect_faces",
        lambda frame: [(8, 8, 52, 52, 0.9)],
    )
    tracker = PeopleGaze(robot, sink)
    tracker._step()  # provisional
    tracker._step()  # confirmed
    assert sink.update_tracking_faces.call_count == 1
    # Preview / capture only — no second aim publish.
    tracker._capture_once()
    tracker._publish_preview_from_latest()
    assert sink.update_tracking_faces.call_count == 1


def test_existing_geometric_tracking_still_works() -> None:
    """Geometric multi-face tracking keeps stable track ids."""
    tracker = PeopleGaze()
    for step in range(8):
        tracker.update([(200, 200, 80, 80), (500, 220, 80, 80)], now=step * 0.1)
    assert [track.id for track in tracker.tracks()] == [1, 2]


def test_camera_gap_triggers_hard_webrtc_recover(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A camera frame gap triggers a hard WebRTC recovery."""
    robot = MagicMock()
    media = robot.media
    camera = MagicMock()
    monkeypatch.setenv("REACHY_MINI_VISION_SOURCE", "sdk")
    camera.calibration_only = False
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
    robot.enable_motors.assert_not_called()
    sink.clear_tracking_aim.assert_called_once()
    assert media.camera is not camera or media._init_webrtc.called


def test_camera_recover_respects_cooldown(monkeypatch: pytest.MonkeyPatch) -> None:
    """Camera recovery is not retried during its cooldown."""
    robot = MagicMock()
    monkeypatch.setenv("REACHY_MINI_VISION_SOURCE", "sdk")
    robot.media.camera.calibration_only = False
    robot.media.get_frame.return_value = None
    robot.media._init_webrtc = MagicMock()
    tracker = PeopleGaze(robot, MagicMock())
    tracker._last_capture_ok_at = time.monotonic() - 3.0
    tracker._camera_recover_at = time.monotonic()
    tracker._capture_once()
    robot.media._init_webrtc.assert_not_called()
    robot.media.close.assert_not_called()


def test_failed_signalling_rebuild_retries_with_no_camera_handle(monkeypatch: pytest.MonkeyPatch) -> None:
    """Recover from a timed-out producer lookup after the old peer has closed."""
    robot = MagicMock()
    media = robot.media
    old_camera, new_camera = MagicMock(), MagicMock()
    old_camera.calibration_only = new_camera.calibration_only = False
    media.camera = media.audio = old_camera
    media.get_frame.return_value = None
    monkeypatch.setenv("REACHY_MINI_VISION_SOURCE", "sdk")
    monkeypatch.setenv("REACHY_MINI_CAMERA_HOST", "127.0.0.1")
    clock = [12.0]
    monkeypatch.setattr("reachy_mini_conversation_app.people.time.monotonic", lambda: clock[0])
    tracker = PeopleGaze(robot, MagicMock())
    tracker._last_capture_ok_at = 9.0

    def connect(*args: object) -> None:
        assert media.camera is media.audio is None
        if media._init_webrtc.call_count == 1:
            clock[0] += 10.0
            raise TimeoutError("timed out while waiting for handshake response")
        media.camera = media.audio = new_camera

    media._init_webrtc.side_effect = connect
    assert tracker._capture_once() is None
    old_camera.close.assert_called_once()
    assert media.camera is None

    clock[0] += 2.9
    assert tracker._capture_once() is None
    media._init_webrtc.assert_called_once()
    clock[0] += 0.2
    assert tracker._capture_once() is None
    assert media.camera is new_camera
    assert media._init_webrtc.call_count == 2
    old_camera.close.assert_called_once()

    media.get_frame.return_value = np.zeros((16, 16, 3), dtype=np.uint8)
    frame = tracker._capture_once()
    assert frame is not None and frame.captured_at >= tracker._camera_recover_at


def test_failed_peer_close_keeps_old_handles(monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed shutdown cannot result in two active SDK media peers."""
    from reachy_mini_conversation_app.camera_pipeline import recover_sdk_webrtc

    media = MagicMock()
    camera = media.camera
    media.audio = camera
    camera.close.side_effect = RuntimeError("close failed")
    monkeypatch.setenv("REACHY_MINI_CAMERA_HOST", "127.0.0.1")

    with pytest.raises(RuntimeError, match="close failed"):
        recover_sdk_webrtc(media)

    assert media.camera is media.audio is camera
    media._init_webrtc.assert_not_called()


def test_failed_peer_open_closes_partially_published_handles(monkeypatch):
    """A retry must not inherit an SDK peer left behind by a failed open."""
    from reachy_mini_conversation_app.camera_pipeline import recover_sdk_webrtc

    media, old, partial = MagicMock(), MagicMock(), MagicMock()
    media.camera = media.audio = old
    monkeypatch.setenv("REACHY_MINI_CAMERA_HOST", "127.0.0.1")

    def fail(*_args):
        media.camera = media.audio = partial
        raise RuntimeError("open failed")

    media._init_webrtc.side_effect = fail
    with pytest.raises(RuntimeError, match="open failed"):
        recover_sdk_webrtc(media)
    old.close.assert_called_once()
    partial.close.assert_called_once()
    assert media.camera is media.audio is None
    assert media._init_webrtc.call_args.args[3] is old.camera_specs


@pytest.mark.parametrize("recovers_on_same_peer", (True, False))
def test_advancing_rtp_gets_one_video_keyframe_request_before_replacement(monkeypatch, recovers_on_same_peer):
    """A video-only resync gets one chance with the existing camera and audio peer."""
    monkeypatch.setenv("REACHY_MINI_VISION_SOURCE", "sdk")
    robot = MagicMock()
    peer = robot.media.camera
    peer.calibration_only = False
    robot.media.audio = peer
    tracker = PeopleGaze(robot, MagicMock())
    clock = [10.0]
    monkeypatch.setattr("reachy_mini_conversation_app.people.time.monotonic", lambda: clock[0])
    tracker._last_capture_ok_at = 7.8
    monkeypatch.setattr(tracker._peer_health, "incoming_video_active", lambda now: True)
    request = MagicMock(return_value=True)
    rebuild = MagicMock(return_value=True)
    monkeypatch.setattr("reachy_mini_conversation_app.people.request_sdk_video_keyframe", request)
    monkeypatch.setattr("reachy_mini_conversation_app.people.recover_sdk_webrtc", rebuild)
    robot.media.get_frame.return_value = None
    tracker._capture_once()
    clock[0] += 0.5
    tracker._capture_once()
    request.assert_called_once_with(peer)
    rebuild.assert_not_called()
    if recovers_on_same_peer:
        robot.media.get_frame.return_value = np.zeros((16, 16, 3), dtype=np.uint8)
        assert tracker._capture_once() is not None
        assert tracker._camera_keyframe_requested_at is None
    else:
        clock[0] += 0.51
        tracker._capture_once()
        rebuild.assert_called_once_with(robot.media)
    robot.client.disconnect.assert_not_called()


def test_video_stall_invalidates_aim_without_replacing_active_audio(monkeypatch):
    """A video stall clears the aim but defers WebRTC recovery while outgoing audio is active."""
    from reachy_mini_conversation_app.parcs.host import InteractionOrchestrator

    monkeypatch.setenv("REACHY_MINI_VISION_SOURCE", "sdk")
    robot = MagicMock()
    robot.media.camera.calibration_only = False
    robot.media.get_frame.return_value = None
    sink = MagicMock()
    tracker = PeopleGaze(robot, sink)
    tracker.parcs_host = InteractionOrchestrator()
    tracker.parcs_host.question("What is PARCS Lab?", 1)
    tracker.parcs_host.audio_submitted(2, duration_s=8)
    tracker._last_capture_ok_at = time.monotonic() - 3.0
    recover = MagicMock(return_value=True)
    monkeypatch.setattr("reachy_mini_conversation_app.people.recover_sdk_webrtc", recover)
    outgoing = MagicMock(return_value=True)
    monkeypatch.setattr(tracker._peer_health, "outgoing_audio_active", outgoing)

    tracker._capture_once()
    sink.clear_tracking_aim.assert_called_once()
    recover.assert_not_called()
    assert tracker.parcs_host.snapshot()["playback"] == "submitted"

    outgoing.return_value = False
    tracker._capture_once()
    recover.assert_called_once_with(robot.media)
    sink.clear_tracking_aim.assert_called_once()


def test_webrtc_stats_keep_unsupported_counters_unavailable():
    """WebRTC stats report counters missing from the structure as None."""
    from reachy_mini_conversation_app.webrtc_health import read_stats

    class Structure(dict):
        def n_fields(self):
            return len(self)

        def nth_field_name(self, index):
            return list(self)[index]

        def get_value(self, key):
            return self[key]

    output = read_stats(
        Structure(
            {
                "video": Structure({"type": "inbound-rtp", "codec-id": "codec", "packets-received": 432}),
                "codec": Structure({"mime-type": "video/H264"}),
                "audio": Structure({"type": "outbound-rtp", "kind": "audio", "packets-sent": 52}),
                "remote": Structure({"type": "remote-inbound-rtp", "local-id": "audio", "packets-lost": 1}),
                "transport": Structure({"type": "transport", "selected-candidate-pair-id": "pair"}),
                "pair": Structure({"type": "candidate-pair", "current-round-trip-time": 0.04}),
            }
        )
    )
    assert output["video_inbound"]["video"]["packets-received"] == 432
    assert output["video_inbound"]["video"]["frames-decoded"] is None
    assert output["audio_outbound"]["audio"]["packets-sent"] == 52
    assert output["remote_audio_inbound"]["remote"]["packets-lost"] == 1
    assert output["selected_candidates"]["pair"]["current-round-trip-time"] == 0.04


def test_h264_trace_identifies_parameter_sets_and_idr():
    """The H.264 trace finds SPS, PPS and IDR NAL units in Annex B and AVC streams."""
    from reachy_mini_conversation_app.webrtc_health import h264_nal_types

    annex = bytes.fromhex("00000001676400000168770000016544")
    assert h264_nal_types(annex, None) == {7, 8, 5}
    avc = bytes.fromhex("000000026764000000026877000000026544")
    assert h264_nal_types(avc, 4) == {7, 8, 5}
    assert h264_nal_types(avc[:-1], 4) == set()


def test_keyframe_is_requested_early_but_peer_replacement_keeps_its_timing(monkeypatch):
    """A 0.6 s video gap asks for a keyframe; the peer is replaced only after the existing ~3 s."""
    monkeypatch.setenv("REACHY_MINI_VISION_SOURCE", "sdk")
    robot = MagicMock()
    robot.media.camera.calibration_only = False
    robot.media.audio = robot.media.camera
    tracker = PeopleGaze(robot, MagicMock())
    clock = [10.0]
    monkeypatch.setattr("reachy_mini_conversation_app.people.time.monotonic", lambda: clock[0])
    tracker._last_capture_ok_at = 9.3
    monkeypatch.setattr(tracker._peer_health, "incoming_video_active", lambda now: True)
    request = MagicMock(return_value=True)
    rebuild = MagicMock(return_value=True)
    monkeypatch.setattr("reachy_mini_conversation_app.people.request_sdk_video_keyframe", request)
    monkeypatch.setattr("reachy_mini_conversation_app.people.recover_sdk_webrtc", rebuild)
    robot.media.get_frame.return_value = None
    tracker._capture_once()  # 0.7 s gap
    request.assert_called_once_with(robot.media.camera)
    for gap in (1.5, 2.2, 2.9):
        clock[0] = 9.3 + gap
        tracker._capture_once()
        rebuild.assert_not_called()
    clock[0] = 9.3 + 3.05
    tracker._capture_once()
    rebuild.assert_called_once_with(robot.media)


def test_webrtc_recovery_keeps_camera_specs_after_a_failed_attempt():
    """A failed reconnect leaves media.camera None; the retry must still pass the detected specs."""
    from types import SimpleNamespace

    from reachy_mini_conversation_app import camera_pipeline

    specs = object()
    calls = []

    class Media:
        _daemon_url = "http://robot:8000"

        def __init__(self):
            self.camera = SimpleNamespace(camera_specs=specs, close=lambda: None)
            self.audio = None

        def _init_webrtc(self, _level, _host, _port, camera_specs, _url):
            calls.append(camera_specs)
            if len(calls) == 1:
                raise TimeoutError("signalling timed out")
            self.camera = SimpleNamespace(camera_specs=camera_specs, close=lambda: None)

    media = Media()
    original = camera_pipeline._webrtc_signalling_host
    camera_pipeline._webrtc_signalling_host = lambda _media: "robot"
    try:
        with pytest.raises(TimeoutError):
            camera_pipeline.recover_sdk_webrtc(media)
        assert media.camera is None
        try:
            camera_pipeline.recover_sdk_webrtc(media)
        except Exception:
            pass  # Later resume steps need a real SDK client; only the specs passed matter here.
    finally:
        camera_pipeline._webrtc_signalling_host = original
    assert calls == [specs, specs]
