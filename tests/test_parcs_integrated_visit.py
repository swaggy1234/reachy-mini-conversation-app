"""Test live-path perception and the sole motion writer without touching hardware."""

import math
from unittest.mock import MagicMock

import numpy as np
import pytest

from reachy_mini.utils import create_head_pose
from reachy_mini_conversation_app.moves import MovementManager
from reachy_mini_conversation_app.people import PeopleGaze
from reachy_mini_conversation_app.parcs.host import VisitPhase, InteractionOrchestrator
from reachy_mini_conversation_app.head_control import TrackingSettings
from reachy_mini_conversation_app.camera_pipeline import CapturedFrame, DetectionResult
from reachy_mini_conversation_app.attention.group_gaze import select_group_gaze
from reachy_mini_conversation_app.attention.doa_history import DoAHistoryBuffer


def test_live_perception_drives_one_group_visit_with_center_anchor_and_no_motors(monkeypatch):
    """Live perception drives one group visit with a centre anchor and no motor writes."""
    monkeypatch.setenv("REACHY_MINI_SOCIAL_ATTENTION_SHADOW", "1")
    monkeypatch.setenv("REACHY_MINI_SPEECH_DIRECTION", "1")
    monkeypatch.setenv("REACHY_MINI_SOCIAL_ATTENTION_MOTORS", "0")
    clock = [10.0]
    monkeypatch.setattr("reachy_mini_conversation_app.people.time.monotonic", lambda: clock[0])
    history = DoAHistoryBuffer()
    monkeypatch.setattr("reachy_mini_conversation_app.people.get_doa_history", lambda: history)
    tracker = PeopleGaze(captured_face_bearing=lambda x, _y, _pose: (x - 320) / 300)
    host = tracker.parcs_host = InteractionOrchestrator()
    image = np.zeros((360, 640, 3), dtype=np.uint8)
    boxes = ((100, 120, 70, 90, 0.95), (285, 120, 70, 90, 0.95), (470, 120, 70, 90, 0.95))
    for index in range(12):
        at = 10 + index * 0.22
        clock[0] = at + 0.02
        tracker._apply_detection_result(DetectionResult(index + 1, at, clock[0], boxes, np.eye(4)), image)
    assert host.visit_phase(clock[0]) == VisitPhase.VISITORS_PRESENT
    assert tracker._last_multiparty["social_proposal"] == {"target": 2, "reason": "arrival_group_center"}
    assert "social_actuation" not in tracker._last_multiparty
    assert tracker._last_multiparty["speech_direction"]["track_id"] is None
    offer = host.reserve_greeting(clock[0], audio_ready=True, conversation_idle=True)
    assert offer is not None and offer.tracks == (1, 2, 3)
    assert host.dispatch_greeting(offer, clock[0], audio_ready=True)
    assert host.visit_phase(clock[0]) == VisitPhase.GREETING
    assert host.reserve_greeting(clock[0], audio_ready=True, conversation_idle=True) is None
    host.audio_submitted(clock[0], duration_s=0.1)
    host.output_finished(clock[0])
    host.settle_playback(clock[0] + 0.12)
    assert host.visit_phase(clock[0] + 0.12) == VisitPhase.AWAITING_RESPONSE
    assert host.question("yes", clock[0] + 0.13)
    assert host.visit_phase(clock[0] + 0.13) == VisitPhase.TOUR
    assert host.snapshot()["addressee"] is None

    # Feed the same production direction adapter a VAD-bounded turn at face 1.
    tracker._direction_vad_seen = True
    tracker._preview._vad_speech = True
    host.user_started(12.7, interrupt_playback=False)
    for index in range(10):
        at = 12.7 + index * 0.22
        clock[0] = at + 0.02
        history.push(
            angle_rad=math.pi / 2 - (135 - 320) / 300,
            speech_detected=True,
            status="LIVE",
            mono_ts=at,
        )
        # This fixture injects YOLO results directly, so also supply the SDK capture pose.
        tracker._speech_direction.observe_pose(at, np.eye(4))
        tracker._apply_detection_result(DetectionResult(20 + index, at, clock[0], boxes, np.eye(4)), image)
    snapshot = tracker._last_multiparty
    assert snapshot["speech_direction"]["track_id"] == 1
    assert snapshot["social_proposal"]["target"] == 1
    assert not snapshot["speaker_verified"]
    host.user_finished()
    host.question("Tell me about the robots", clock[0] + 0.1)
    assert host.snapshot()["addressee"] == 1
    tracker._preview._vad_speech = False
    for index in range(10):
        at = 15.0 + index * 0.22
        clock[0] = at + 0.02
        tracker._apply_detection_result(DetectionResult(40 + index, at, clock[0], boxes[:1], np.eye(4)), image)
    assert host.shadow_status()["visitor_count"] == 1
    last = tracker._social_attention.last
    group = select_group_gaze(last, {1}, {1}, now=clock[0], enabled=True, allow_single=True)
    assert group.owns_gaze and group.target == 1
    assert host.snapshot()["addressee"] == 1


def test_freeze_and_brief_occlusion_preserve_visit_but_fresh_empty_frames_close_it():
    """A freeze or brief occlusion preserves the visit, but fresh empty frames close it."""
    host = InteractionOrchestrator()
    for i in range(6):
        at = 1 + i * 0.4
        host.observe_faces(at, at, {1: None, 2: None, 3: None})
    assert host.question("What does PARCS Lab research?", 3.01)
    # Too large a time jump is a freeze, not evidence people left.
    host.clear_face_presence(6)
    host.observe_faces(9, 9, {})
    assert host.visit_phase(9) == VisitPhase.TOUR
    host.observe_faces(9.4, 9.4, {1: None})
    assert host.visit_phase(9.4) == VisitPhase.TOUR
    for i in range(12):
        at = 9.8 + i * 0.4
        host.observe_faces(at, at, {})
    assert host.visit_phase(at) == VisitPhase.COOLDOWN
    assert any(r["event"] == "visit_departed" for r in host.snapshot()["history"])


def test_group_authority_holds_with_one_or_zero_faces():
    """Group gaze authority holds with one face or none."""
    singleton = select_group_gaze(None, {1}, {1}, now=2, enabled=True, allow_single=True)
    empty = select_group_gaze(None, set(), set(), now=2, enabled=True, allow_single=True)
    assert singleton.owns_gaze and empty.owns_gaze
    assert singleton.target is None and empty.target is None

    robot = MagicMock()
    robot.get_current_head_pose.return_value = create_head_pose(yaw=15)
    manager = MovementManager(robot, TrackingSettings(settle_time=0))
    manager._handle_command("set_head_tracking", True, 1)
    manager._handle_command("exclusive_group_gaze", True, 1)
    manager._handle_command("search_for_face", None, 2)
    manager._manage_breathing(100)
    assert not manager.move_queue
    pose = manager._apply_head_tracking((np.eye(4), (0, 0), 0), 2)
    np.testing.assert_allclose(pose[0], manager._last_commanded_pose[0])
    assert manager._gaze_mode == "holding"
    robot.set_target.assert_not_called()


def test_slow_detection_cannot_publish_an_expired_frame(monkeypatch):
    """A slow detection cannot publish an expired frame."""
    clock = [10.0]
    monkeypatch.setattr("reachy_mini_conversation_app.people.time.monotonic", lambda: clock[0])
    tracker = PeopleGaze(movement_manager=MagicMock())
    image = np.zeros((360, 640, 3), dtype=np.uint8)

    def delayed_detection(_image):
        clock[0] = 10.8
        return [(270, 115, 80, 100, 0.95)]

    monkeypatch.setattr("reachy_mini_conversation_app.people._detect_faces", delayed_detection)
    tracker._infer_and_apply(CapturedFrame(1, 10.0, image, np.eye(4)))
    tracker._movement_manager.update_tracking_faces.assert_not_called()


@pytest.mark.parametrize("reconnect", [False, True])
def test_stale_or_pre_reconnect_projection_cannot_install_an_aim(reconnect):
    """A stale or pre-reconnect projection cannot install an aim."""
    robot = MagicMock()
    robot.get_current_head_pose.return_value = np.eye(4)
    clock = [10.05]
    manager = MovementManager(robot)
    manager._now = lambda: clock[0]
    manager._handle_command("set_head_tracking", True, 10.0)

    def delayed_projection(*_args, **_kwargs):
        if reconnect:
            manager.clear_tracking_aim()
        else:
            clock[0] += 0.7
        return create_head_pose(yaw=30)

    robot.look_at_image.side_effect = delayed_projection
    manager.update_tracking_faces([(1, 320, 180)], 10.0, np.eye(4))
    assert manager._tracking_observation is None
    robot.set_target.assert_not_called()


@pytest.mark.parametrize("invalidate", [False, True])
def test_worker_holds_last_pose_if_aim_expires_or_is_invalidated_before_write(invalidate):
    """The worker holds the last pose if the aim expires or is invalidated before the write."""
    robot = MagicMock()
    robot.get_current_head_pose.return_value = np.eye(4)
    robot.look_at_image.return_value = create_head_pose(yaw=25)
    manager = MovementManager(robot, TrackingSettings(settle_time=0))
    clock = [10.1]
    manager._now = lambda: clock[0]
    manager._handle_command("set_head_tracking", True, 10.0)
    manager._handle_command("exclusive_group_gaze", True, 10.0)
    manager.update_tracking_faces([(1, 310, 180)], 10.0, np.eye(4), preferred_person=1, group_selected=True)
    assert manager._tracking_observation[3] == 10.0
    manager._apply_head_tracking(manager._get_primary_pose(10.1), 10.1)
    clock[0] = 10.3
    pose = manager._apply_head_tracking(manager._get_primary_pose(10.3), 10.3)
    assert not np.allclose(pose[0], np.eye(4))
    if invalidate:
        manager.clear_tracking_aim()
    else:
        clock[0] = 10.61
    manager._issue_control_command(*pose)
    np.testing.assert_allclose(robot.set_target.call_args.kwargs["head"], np.eye(4))


def test_social_selector_rejects_cached_decision_even_with_a_fresh_face():
    """The social selector rejects a cached decision even with a fresh face."""
    from reachy_mini_conversation_app.attention.social_attention import SocialAttentionDecision

    decision = SocialAttentionDecision(
        10.5,
        "group_listening",
        1,
        None,
        "attentive_listen",
        "provisional_direction",
        1.0,
        (),
        observation_at=10.0,
    )
    group = select_group_gaze(decision, {1}, {1}, now=10.7, enabled=True, allow_single=True)
    assert group.owns_gaze and group.target is None
    assert group.reason == "stale_social_observation"


@pytest.mark.parametrize(
    ("angle", "phrase", "flagged", "frame_age", "expected", "camera_gap", "feedback_gap", "mode"),
    (
        (0.7, "Hey Richie", True, 0.02, 1, False, False, "voice"),
        (0.7, "Hey Richie", True, 0.02, 1, False, False, "face"),
        (0.7, "Hey Richie", True, 0.02, 0, False, False, "face_only"),
        (2.4, "Hey Reachy", True, 0.02, -1, False, False, "voice"),
        (2.4, "Hey.", True, 0.02, -1, False, False, "voice"),
        ((155, 150, 148, 140, 97), "Hey.", True, 0.02, -1, False, False, "voice"),
        (2.4, "Hey.", True, 0.02, -1, "stale_sdk", False, "voice"),
        (2.4, "Hey.", True, 0.02, -1, "stale_detection", False, "voice"),
        (0.7, "Hey Reachy", True, 0.02, 1, "same_peer_recovers", False, "face"),
        (0.7, "Hey Reachy", True, 0.02, 0, "same_peer_too_late", False, "face"),
        (2.4, "Hey.", True, 0.8, 0, "stale_detection", False, "voice"),
        (2.4, "Hey.", True, 0.02, 0, False, False, "off"),
        (2.4, "Hey.", False, 0.02, 0, False, False, "voice"),
        (2.4, "Hey everybody", True, 0.02, 0, False, False, "voice"),
        (2.4, "Hi.", True, 0.02, 0, False, False, "voice"),
        (0.7, "We are here", True, 0.02, 0, False, False, "voice"),
        (0.7, "Hey Richie", False, 0.02, 0, False, False, "voice"),
        (0.7, "Hey Richie", True, 0.8, 0, False, False, "voice"),
        (0.7, "Hey Richie", True, 0.02, 0, True, False, "voice"),
        (0.7, "Hey Richie", True, 0.02, 0, False, True, "voice"),
    ),
)
def test_off_camera_wake_reaches_existing_motion_owner_once(
    monkeypatch, angle, phrase, flagged, frame_age, expected, camera_gap, feedback_gap, mode
):
    """A real-path wake can seek with zero faces and cannot reuse a turn."""
    from reachy_mini.io.protocol import MotorControlMode

    monkeypatch.setenv("REACHY_MINI_VOICE_ATTENTION", "1")
    monkeypatch.setenv("REACHY_MINI_VOICE_ORIENT_MOTORS", "1")
    monkeypatch.setenv("REACHY_MINI_VOICE_ORIENT_MAX_STEP_DEG", "5")
    monkeypatch.setenv("REACHY_MINI_SPEECH_DIRECTION", "1")
    monkeypatch.setenv("REACHY_MINI_SOCIAL_ATTENTION_SHADOW", "1")
    clock = [21.0]
    monkeypatch.setattr("reachy_mini_conversation_app.people.time.monotonic", lambda: clock[0])
    history = DoAHistoryBuffer()
    if isinstance(angle, tuple):
        for index, degrees in enumerate(angle):
            history.push(
                angle_rad=math.radians(degrees), speech_detected=index == 2, status="LIVE", mono_ts=20.1 + index * 0.15
            )
    else:
        for stamp in (20.1, 20.35, 20.6):
            history.push(angle_rad=angle, speech_detected=flagged, status="LIVE", mono_ts=stamp)
    monkeypatch.setattr("reachy_mini_conversation_app.people.get_doa_history", lambda: history)
    monkeypatch.setattr("reachy_mini_conversation_app.attention.voice_attention.get_doa_history", lambda: history)
    robot = MagicMock()
    robot.get_current_head_pose.return_value = np.eye(4)
    robot.client.get_status.return_value.state = "running"
    robot.client.get_status.return_value.backend_status.motor_control_mode = MotorControlMode.Enabled
    manager = MovementManager(robot, TrackingSettings(settle_time=0))
    manager._now = lambda: clock[0]
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    robot.media.get_frame.return_value = image
    robot.media.camera.calibration_only = False
    tracker = PeopleGaze(robot=robot, movement_manager=manager)
    tracker._peer_health = MagicMock()
    monkeypatch.setattr(tracker, "_browser_vision_enabled", lambda: False)
    manager.set_motion_feedback_source(tracker.measured_motor_feedback)
    clock[0] = 20.0
    tracker._head_feedback.observe(clock[0], robot.get_current_head_pose(), body_yaw=0.0, antennas=(0.0, 0.0))
    try:
        assert tracker.set_operator_gaze_mode(
            "face" if mode == "face_only" else mode,
            offscreen=mode in {"face", "voice"},
        )["ok"]
        manager._poll_signals(clock[0])
        tracker._voice_attention.mark_speech_started(20.0)
        tracker._voice_attention.mark_speech_stopped(20.8)
        # SDK feedback arrives independently, without a camera frame or YOLO completion.
        for index in range(21):
            clock[0] = 20.0 + index * 0.05
            tracker._head_feedback.observe(clock[0], robot.get_current_head_pose(), body_yaw=0.0, antennas=(0.0, 0.0))
        assert tracker._frame_slot.latest() is None
        clock[0] = 21.0
        if camera_gap is True:
            tracker._camera_recover_at = 20.7
            tracker._invalidate_camera_evidence(20.7)
        elif camera_gap:
            tracker._invalidate_camera_evidence(20.7)
            if camera_gap == "stale_sdk":
                assert tracker._capture_once() is not None
            else:
                tracker._frame_slot.publish(CapturedFrame(0, 20.4, image, np.eye(4)))
            if camera_gap in {"same_peer_recovers", "same_peer_too_late"}:
                tracker._last_capture_ok_at = 20.0
        tracker.observe_voice_attention(phrase, speech_window=(20.0, 20.8))
        if camera_gap is True:
            assert tracker._doa_shadow["reason"] == "no_matching_face"
            assert tracker._doa_shadow["world_yaw_rad"] > 0
            assert tracker._wake_behavior.pending is None
        elif camera_gap == "stale_detection":
            assert tracker.wake_seek_pending()
            assert manager._tracking_observation is None
        elif camera_gap in {"same_peer_recovers", "same_peer_too_late"}:
            assert tracker.wake_seek_pending()
            assert manager._tracking_observation is None
            for _ in range(15 if expected else 21):
                clock[0] += 0.05
                tracker._head_feedback.observe(
                    clock[0], robot.get_current_head_pose(), body_yaw=0.0, antennas=(0.0, 0.0)
                )
            # The first post-gap SDK frame arrives after the ordinary wake deadline.
            assert tracker._capture_once() is not None
            assert tracker._camera_recover_at == 0.0
            assert (manager._tracking_observation is not None) == bool(expected)
            assert not tracker.wake_seek_pending()
            robot.set_target.assert_not_called()
            return
        if feedback_gap:
            assert tracker._wake_behavior.pending is not None
            clock[0] += 0.24
        else:
            clock[0] += 0.05
            tracker._head_feedback.observe(clock[0], robot.get_current_head_pose(), body_yaw=0.0, antennas=(0.0, 0.0))
        tracker._apply_detection_result(DetectionResult(1, clock[0] - frame_age, clock[0], (), np.eye(4)), image)
        if feedback_gap:
            assert tracker._wake_seek_reason == "stale_head_feedback"
            assert tracker._last_multiparty["audio_orientation_yaw_rad"] is None
        if expected:
            if camera_gap == "stale_sdk":
                assert tracker._last_wake_proposal["decision"] == "audio_first_orientation"
            elif mode == "voice":
                assert tracker._last_multiparty["social_actuation"]["reason"] == "audio_first_orientation"
            else:
                assert tracker._last_multiparty["social_proposal"]["reason"] == "audio_first_orientation"
                assert not manager.get_status()["exclusive_group_gaze_active"]
            assert tracker._offscreen_result == "published_step"
            observation = manager._tracking_observation
            assert observation[1] == pytest.approx(expected * math.radians(5))
            assert not tracker.wake_seek_pending()
            clock[0] += 0.2
            tracker.observe_voice_attention(phrase)
            tracker._apply_detection_result(DetectionResult(2, clock[0] - 0.02, clock[0], (), np.eye(4)), image)
            assert manager._tracking_observation is observation
            acquisition = tracker._wake_behavior.acquisition
            started, bearing = acquisition.started_at, acquisition.caller_bearing
            if isinstance(angle, tuple):
                assert tracker._last_wake_proposal["side_only"]
                assert bearing is None
                robot.set_target.assert_not_called()
                return
            tracker._captured_face_bearing = lambda x, _y, _pose: bearing if x > 160 else bearing + 1
            robot.look_at_image.return_value = create_head_pose(yaw=math.degrees(bearing))
            bystander = (30, 70, 55, 80, 0.95)
            caller = (240, 70, 55, 80, 0.95)
            clock[0] = started + 0.25
            tracker._apply_detection_result(
                DetectionResult(3, clock[0] - 0.02, clock[0], (bystander,), np.eye(4)), image
            )
            assert tracker._last_multiparty["interaction_state"] == "FACE_ACQUIRE"
            assert manager._tracking_observation is observation
            for index in range(18):
                clock[0] = started + 0.3 + index * 0.1
                tracker._apply_detection_result(
                    DetectionResult(4 + index, clock[0] - 0.02, clock[0], (bystander, caller), np.eye(4)), image
                )
                if manager._tracking_observation[0] == 2:
                    break
            if mode == "voice":
                assert tracker._last_multiparty["social_actuation"] == {"target": 2, "reason": "primary"}
            elif mode == "face":
                assert tracker._last_multiparty["social_proposal"] == {"target": 2, "reason": "primary"}
            assert manager._tracking_observation[0] == 2
            assert not manager.get_status()["voice_orientation_active"]
        else:
            assert manager._tracking_observation is None
        robot.set_target.assert_not_called()
    finally:
        tracker.stop()


@pytest.mark.parametrize(
    ("mode", "caller_visible", "side_only", "sdk_frame_age"),
    (
        ("shadow", False, False, None),
        ("voice", False, False, None),
        ("voice", True, False, None),
        ("face", True, False, None),
        ("face", False, False, 0.43),
        ("face_only", False, False, None),
        ("shadow", False, True, None),
        ("voice", False, True, None),
        ("shadow", False, False, 0.43),
        ("voice", False, False, 0.43),
        ("shadow", False, False, 0.61),
    ),
)
def test_right_wake_with_visible_face_through_movement_manager(
    monkeypatch,
    caplog,
    mode,
    caller_visible,
    side_only,
    sdk_frame_age,
) -> None:
    """Use the recorded right bearing with a visible face and held aim."""
    from reachy_mini.io.protocol import MotorControlMode

    monkeypatch.setenv("REACHY_MINI_VOICE_ATTENTION", "1")
    monkeypatch.setenv("REACHY_MINI_VOICE_ORIENT_MOTORS", "1")
    monkeypatch.setenv("REACHY_MINI_SPEECH_DIRECTION", "1")
    monkeypatch.setenv("REACHY_MINI_SPEECH_DIRECTION_REFLECT", "1")
    monkeypatch.delenv("REACHY_MINI_VOICE_ORIENT_MAX_STEP_DEG", raising=False)
    clock = [20.0]
    monkeypatch.setattr("reachy_mini_conversation_app.people.time.monotonic", lambda: clock[0])
    history = DoAHistoryBuffer()
    observations = (
        ((20.1, 15, False), (20.25, 26, False), (20.4, 33, True), (20.55, 51, False), (20.7, 60, False))
        if side_only
        else ((20.1, 52, True), (20.35, 52, True), (20.6, 52, True))
    )
    for stamp, angle, flagged in observations:
        history.push(angle_rad=math.radians(angle), speech_detected=flagged, status="LIVE", mono_ts=stamp)
    monkeypatch.setattr("reachy_mini_conversation_app.people.get_doa_history", lambda: history)
    monkeypatch.setattr("reachy_mini_conversation_app.attention.voice_attention.get_doa_history", lambda: history)

    head = create_head_pose(yaw=4.4)
    robot = MagicMock()
    robot.get_current_head_pose.return_value = head
    robot.look_at_image.return_value = head.copy()
    robot.client.get_status.return_value.state = "running"
    robot.client.get_status.return_value.backend_status.motor_control_mode = MotorControlMode.Enabled
    manager = MovementManager(robot, TrackingSettings(settle_time=0))
    manager._now = lambda: clock[0]
    face_bearing = math.radians(-33.6) if caller_visible else 0.25
    tracker = PeopleGaze(
        robot=robot,
        movement_manager=manager,
        face_bearing=lambda _x, _y: face_bearing,
        captured_face_bearing=lambda _x, _y, _pose: face_bearing,
    )
    tracker._peer_health = MagicMock()
    monkeypatch.setattr(tracker, "_browser_vision_enabled", lambda: False)
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    bystander = ((30, 70, 55, 80, 0.95),)
    caplog.set_level("INFO")
    manager.set_motion_feedback_source(tracker.measured_motor_feedback)
    clock[0] = 20.0
    tracker._head_feedback.observe(clock[0], robot.get_current_head_pose(), body_yaw=0.0, antennas=(0.0, 0.0))
    try:
        assert tracker.set_operator_gaze_mode(
            "face" if mode == "face_only" else mode,
            offscreen=mode in {"face", "voice"},
        )["ok"]
        manager._poll_signals(clock[0])
        tracker._voice_attention.mark_speech_started(20.0)
        tracker._voice_attention.mark_speech_stopped(20.8)
        for index in range(21):
            clock[0] = 20.0 + index * 0.05
            tracker._head_feedback.observe(clock[0], robot.get_current_head_pose(), body_yaw=0.0, antennas=(0.0, 0.0))
            if index % 4 == 0:
                tracker._apply_detection_result(
                    DetectionResult(index + 1, clock[0] - 0.02, clock[0], bystander, head), frame
                )
        assert tracker._last_multiparty["visible_track_ids"] == [1]
        if mode == "voice":
            manager.update_tracking_faces(
                [(1, 57, 110)], clock[0], preferred_person=1, group_selected=True, operator_mode=mode
            )
            assert manager._tracking_observation[0] == 1
        elif mode in {"face", "face_only"}:
            assert manager._tracking_observation[0] == 1
        if sdk_frame_age is not None:
            tracker._frame_id = 22
            tracker._frame_slot.publish(CapturedFrame(22, clock[0] - sdk_frame_age, frame, head))
        tracker.observe_voice_attention("Hey Richie", speech_window=(20.0, 20.8))
        if mode == "face_only":
            assert not tracker.wake_seek_pending()
            tracker._apply_detection_result(DetectionResult(22, clock[0] - 0.01, clock[0], bystander, head), frame)
            assert manager._tracking_observation[0] == 1
            assert not manager.get_status()["voice_orientation_active"]
            return
        if caller_visible:
            assert tracker._wake_seek_reason == "matched_caller_face"
            assert tracker._wake_behavior.pending is None
            assert manager._tracking_observation[0] == 1
            return
        if side_only:
            assert tracker._doa_shadow["reason"] == "speech_side_supported"
            assert "world_yaw_rad" not in tracker._doa_shadow
        else:
            assert tracker._doa_shadow["reason"] == "no_matching_face"
            assert math.degrees(tracker._doa_shadow["world_yaw_rad"]) == pytest.approx(-33.6)
        if sdk_frame_age is None:
            assert tracker.wake_seek_pending()
            for _ in range(3):
                clock[0] += 0.07
                tracker._head_feedback.observe(
                    clock[0], robot.get_current_head_pose(), body_yaw=0.0, antennas=(0.0, 0.0)
                )
            tracker._apply_detection_result(DetectionResult(22, clock[0] - 0.02, clock[0], bystander, head), frame)
            assert tracker._last_multiparty["interaction_state"] == "AUDIO_SEEK"
            assert tracker._last_multiparty["social_proposal"] == {"target": None, "reason": "audio_first_orientation"}
        else:
            if sdk_frame_age > 0.6:
                assert tracker.wake_seek_pending()
                assert tracker._last_wake_proposal is None
                assert "Wake target at MovementManager" not in caplog.text
            else:
                assert tracker._last_wake_proposal is not None
                assert f"frame_age_ms={sdk_frame_age * 1000:.0f}" in caplog.text
            # SDK delivery may recover while the detector is still busy. One wake may publish only once.
            clock[0] += 0.04
            robot.media.camera.calibration_only = False
            robot.media.get_frame.return_value = frame
            assert tracker._capture_once() is not None
            assert caplog.text.count("Wake target at MovementManager") == 1
            assert "source=sdk_frame" in caplog.text
        assert not tracker.wake_seek_pending()
        expected_target = -5.6 if side_only else -33.6  # Start at +4.4°, take a 10° right step when side-only.
        assert tracker._last_wake_proposal["bounded_yaw_deg"] == pytest.approx(expected_target)
        if side_only:
            assert tracker._wake_behavior.acquisition.caller_bearing is None
            assert tracker._offscreen_prediction is None
            assert tracker._av_attempt is None
        if mode == "shadow":
            assert tracker._offscreen_result == "shadow_target_validated"
            assert "published=False" in caplog.text
            assert manager._tracking_observation is None
            robot.set_target.assert_not_called()
        else:
            assert tracker._offscreen_result == "published_step"
            observation = manager._tracking_observation
            assert math.degrees(observation[1]) == pytest.approx(expected_target)
            if sdk_frame_age is not None:
                assert observation[3] == pytest.approx(21.0 - sdk_frame_age)
                tracker._apply_detection_result(DetectionResult(22, observation[3], clock[0], bystander, head), frame)
                assert manager._tracking_observation is observation
            manager._apply_head_tracking(manager._get_primary_pose(clock[0]), clock[0])
            clock[0] += 0.02
            pose = manager._apply_head_tracking(manager._get_primary_pose(clock[0]), clock[0])
            manager._issue_control_command(*pose)
            assert manager._tracking_observation is observation
            assert manager.get_status()["last_gaze_command"]["track_id"] == observation[0]
            submitted = robot.set_target.call_args.kwargs["head"]
            assert math.atan2(submitted[1, 0], submitted[0, 0]) < math.radians(4.4)
    finally:
        tracker.stop()


def test_measured_pose_resumes_after_feedback_loss_without_reusing_old_epoch(monkeypatch) -> None:
    """A new SDK pose restores future wakes but cannot revive a pre-gap turn."""
    monkeypatch.setenv("REACHY_MINI_SPEECH_DIRECTION", "1")
    clock = [10.0]
    monkeypatch.setattr("reachy_mini_conversation_app.people.time.monotonic", lambda: clock[0])
    robot = MagicMock()
    robot.get_current_head_pose.return_value = np.eye(4)
    tracker = PeopleGaze(robot=robot)
    feedback = MagicMock()
    feedback.wait.side_effect = (True, False, True, True)
    try:
        tracker._head_feedback.sample(feedback, robot.get_current_head_pose)
        initial_epoch = tracker._head_feedback.epoch
        assert tracker._head_feedback.current_yaw(initial_epoch, clock[0]) is not None
        clock[0] = 10.2
        tracker._head_feedback.sample(feedback, robot.get_current_head_pose)
        assert tracker._head_feedback.current_yaw(initial_epoch, clock[0]) is None
        assert robot.get_current_head_pose.call_count == 1
        clock[0] = 10.3
        tracker._head_feedback.sample(feedback, robot.get_current_head_pose)
        clock[0] = 10.4
        tracker._head_feedback.sample(feedback, robot.get_current_head_pose)
        epoch = tracker._head_feedback.epoch
        assert tracker._head_feedback.current_yaw(epoch, clock[0]) is not None
        # A new receipt can arrive between recording the decision time and locking the history.
        assert tracker._head_feedback.current_yaw(epoch, 10.35) is not None
        assert tracker._head_feedback.current_yaw(initial_epoch, clock[0]) is None
        assert tracker._speech_direction.pose_near(10.0, after=epoch) is None
        assert tracker._speech_direction.pose_near(10.3, after=epoch) is not None
        assert tracker._frame_slot.latest() is None
    finally:
        tracker.stop()


@pytest.mark.parametrize(
    ("feedback_interruption", "expected_reason"),
    [
        ("brief_after_turn", "wake_direction_confirmed"),
        ("long_after_turn", "wake_direction_confirmed"),
        # Operator decision (2026-12-06): a feedback gap during the utterance is irrelevant while the head is still.
        ("during_turn", "wake_direction_confirmed"),
    ],
)
def test_reflected_right_wake_uses_historical_pose_epoch(monkeypatch, feedback_interruption, expected_reason) -> None:
    """A delayed transcript must preserve the measured endpoints of the live right-side interval."""
    monkeypatch.setenv("REACHY_MINI_SPEECH_DIRECTION", "1")
    monkeypatch.setenv("REACHY_MINI_SPEECH_DIRECTION_REFLECT", "1")
    monkeypatch.setenv("REACHY_MINI_VOICE_ATTENTION", "1")
    start, end, transcript_at = 176314.250732083, 176315.57270450002, 176316.567237
    clock = [start]
    monkeypatch.setattr("reachy_mini_conversation_app.people.time.monotonic", lambda: clock[0])
    history = DoAHistoryBuffer()
    for index, angle_deg in enumerate((44, 42, 43, 43, 44, 43)):
        history.push(
            angle_rad=math.radians(angle_deg),
            speech_detected=index in (1, 2),
            status="LIVE",
            mono_ts=start + 0.1 + index * 0.2,
        )
    monkeypatch.setattr("reachy_mini_conversation_app.people.get_doa_history", lambda: history)
    monkeypatch.setattr("reachy_mini_conversation_app.attention.voice_attention.get_doa_history", lambda: history)
    robot = MagicMock()
    robot.get_current_head_pose.return_value = np.eye(4)
    tracker = PeopleGaze(robot=robot)
    feedback = MagicMock()
    try:
        tracker._voice_attention.mark_speech_started(start + 0.69)
        tracker._voice_attention.mark_speech_stopped(transcript_at - 0.001)
        # Keep every control socket sample independent of the camera.
        for stamp in (start, *(start + 0.05 * i for i in range(1, 37))):
            if feedback_interruption == "during_turn" and start + 0.5 < stamp < start + 0.8:
                continue
            clock[0] = stamp
            tracker._head_feedback.sample(feedback, robot.get_current_head_pose)
        after_turn = clock[0]
        clock[0] = after_turn + (0.15 if feedback_interruption == "brief_after_turn" else 0.24)
        feedback.wait.return_value = False
        tracker._head_feedback.sample(feedback, robot.get_current_head_pose)
        feedback.wait.return_value = True
        clock[0] += 0.01
        while clock[0] < transcript_at:
            tracker._head_feedback.sample(feedback, robot.get_current_head_pose)
            clock[0] += 0.05
        clock[0] = transcript_at
        tracker.observe_voice_attention("Hey Richie", speech_window=(start, end))

        assert tracker._frame_slot.latest() is None
        assert tracker._doa_shadow["pose_start_skew_ms"] == 0
        assert abs(tracker._doa_shadow["pose_end_skew_ms"]) < 30
        assert tracker._wake_seek_reason == expected_reason
        assert tracker._doa_shadow["world_yaw_rad"] == pytest.approx(math.radians(-47))
        assert tracker._wake_behavior.pending is not None
        robot.set_target.assert_not_called()
    finally:
        tracker.stop()


@pytest.mark.parametrize("recovery", ["pose_only", "already_fresh", "sdk_control", "media", "too_late"])
def test_recorded_right_wake_waits_for_fresh_control_feedback(monkeypatch, recovery) -> None:
    """Replay the December 5 right wake through the production selector and movement worker."""
    for key in ("VOICE_ATTENTION", "SPEECH_DIRECTION", "SPEECH_DIRECTION_REFLECT"):
        monkeypatch.setenv(f"REACHY_MINI_{key}", "1")
    monkeypatch.delenv("REACHY_MINI_VOICE_ORIENT_MAX_STEP_DEG", raising=False)
    start, end, transcript_at = 244966.917071041, 244968.454586625, 244969.354881291
    clock = [start - 0.0218]
    monkeypatch.setattr("reachy_mini_conversation_app.people.time.monotonic", lambda: clock[0])
    history = DoAHistoryBuffer()
    # The capture retained interval bounds, median and counts, without individual poll timestamps.
    for i in range(6):
        history.push(
            angle_rad=math.radians(11), speech_detected=i in (2, 3), status="LIVE", mono_ts=start + 0.05 + i * 0.22
        )
    monkeypatch.setattr("reachy_mini_conversation_app.people.get_doa_history", lambda: history)
    monkeypatch.setattr("reachy_mini_conversation_app.attention.voice_attention.get_doa_history", lambda: history)
    robot = MagicMock()
    robot.media.camera.calibration_only = False
    robot.media.get_frame.return_value = np.zeros((120, 160, 3), dtype=np.uint8)
    manager = MovementManager(robot, TrackingSettings(settle_time=0), supervised_shadow=True)
    tracker = PeopleGaze(robot=robot, movement_manager=manager)
    tracker._peer_health = MagicMock()
    monkeypatch.setattr(tracker, "_browser_vision_enabled", lambda: False)
    monkeypatch.setattr(manager, "_now", lambda: clock[0])
    historical = np.eye(4)
    yaw = math.radians(0.19)
    historical[:2, :2] = ((math.cos(yaw), -math.sin(yaw)), (math.sin(yaw), math.cos(yaw)))
    recovered = np.eye(4)
    try:
        assert tracker.set_operator_gaze_mode("shadow")["ok"]
        manager._poll_signals(clock[0])
        tracker._voice_attention.mark_speech_started(start + 0.3)
        tracker._voice_attention.mark_speech_stopped(end + 0.16)
        stamps = [clock[0], *(start + 0.04 + 0.05 * i for i in range(28)), end + 0.0007]
        for stamp in stamps:
            tracker._head_feedback.observe(stamp, historical)
        if recovery == "already_fresh":
            tracker._head_feedback.observe(transcript_at - 0.02, recovered)
        clock[0] = transcript_at
        assert tracker._frame_slot.latest() is None
        tracker.observe_voice_attention("Hey Richie.", speech_window=(start, end))

        assert tracker._doa_shadow["pose_feedback_continuous"]
        assert tracker._doa_shadow["pose_start_skew_ms"] == -21.8
        assert tracker._doa_shadow["pose_end_skew_ms"] == 0.7
        assert tracker._doa_shadow["world_yaw_rad"] == pytest.approx(-1.3755, abs=0.0001)
        assert tracker.wake_seek_pending()
        if recovery != "already_fresh":
            assert tracker._wake_seek_reason == "stale_head_feedback"
            assert tracker._capture_once() is not None
            assert tracker._last_wake_proposal is None

        clock[0] += 0.61 if recovery == "too_late" else 0.07
        if recovery == "sdk_control":
            robot.set_target.side_effect = [ConnectionError("control socket disconnected"), None]
            pose = (np.eye(4), (0.0, 0.0), 0.0)
            manager._issue_control_command(*pose)
            manager._issue_control_command(*pose)
            robot.set_target.reset_mock()
        if recovery == "media":
            tracker._camera_recover_at = clock[0] - 0.01
        tracker._head_feedback.observe(clock[0], recovered)
        assert tracker._capture_once() is not None
        if recovery in {"pose_only", "already_fresh"}:
            assert tracker._offscreen_result == "shadow_target_validated"
            assert tracker._last_wake_proposal["bounded_yaw_deg"] == pytest.approx(math.degrees(-0.85))
            assert tracker._last_wake_proposal["predicted_yaw_deg"] == pytest.approx(-78.81)
            assert not tracker.wake_seek_pending()
        else:
            assert tracker._last_wake_proposal is None
            if recovery == "sdk_control":
                assert tracker._offscreen_result == "reject_wake_before_sdk_control_recovery"
        assert manager._tracking_observation is None
        robot.set_target.assert_not_called()
    finally:
        tracker.stop()
