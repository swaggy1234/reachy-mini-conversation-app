"""Offline integration of social gaze selection and the existing movement owner."""

from unittest.mock import MagicMock

import numpy as np
import pytest

from reachy_mini.utils import create_head_pose
from reachy_mini_conversation_app.moves import MovementManager
from reachy_mini_conversation_app.head_control import TrackingSettings
from reachy_mini_conversation_app.attention.group_gaze import GlanceLease, select_group_gaze, group_gaze_enabled
from reachy_mini_conversation_app.simulation.crowd_sim import build_people
from reachy_mini_conversation_app.simulation.parcs_demo import run_demo
from reachy_mini_conversation_app.attention.social_attention import Role, PersonSocialState, SocialAttentionDecision


def _decision(
    *, primary=1, glance=2, role=Role.SIDE, mode="group_speaking", reason="engaged_participant_at_topic_boundary"
):
    return SocialAttentionDecision(
        4.0,
        mode,
        primary,
        glance,
        "glance",
        reason,
        0,
        (PersonSocialState(2, role, "visible", 4.0, 4.0, 0, "fixture", None, None),),
        glance_started=4.0,
        glance_expires=4.6,
    )


def test_disabled_and_single_person_use_existing_arbitration(monkeypatch) -> None:
    """A disabled adapter or a true singleton never takes tracking ownership."""
    monkeypatch.delenv("REACHY_MINI_SOCIAL_ATTENTION_MOTORS", raising=False)
    assert not group_gaze_enabled()
    assert not select_group_gaze(_decision(), {1, 2}, {1, 2}, now=4.2, enabled=False).owns_gaze
    assert not select_group_gaze(_decision(), {1}, {1}, now=4.2, enabled=True).owns_gaze
    assert len(build_people(10, named=True)) == 10


def test_group_glance_is_bounded_and_returns_to_primary() -> None:
    """Only engaged faces with an unexpired lease take temporary attention."""
    ids = {1, 2}
    decision = _decision()
    assert select_group_gaze(decision, ids, ids, now=4.2, enabled=True).target == 1
    active = select_group_gaze(decision, ids, ids, now=4.2, enabled=True, audible_boundary_confirmed=True)
    assert active.target == 2 and active.glance == GlanceLease(4.0, 4.6)
    for now, allowed in ((4.6, True), (4.2, False)):
        result = select_group_gaze(
            decision, ids, ids, now=now, enabled=True, allow_glance=allowed, audible_boundary_confirmed=True
        )
        assert result.target == 1 and result.glance is None
    bypass = select_group_gaze(
        _decision(role=Role.BYSTANDER), ids, ids, now=4.2, enabled=True, audible_boundary_confirmed=True
    )
    assert bypass.target == 1


def test_primary_loss_never_falls_back_to_bystander() -> None:
    """Missing or filtered primary aims suppress the group handoff."""
    occluded = select_group_gaze(_decision(mode="temporary_face_loss"), {2}, {2}, now=4.2, enabled=True)
    assert occluded.owns_gaze and occluded.target is None
    filtered = select_group_gaze(_decision(), {1, 2}, {2}, now=4.2, enabled=True)
    assert filtered.owns_gaze and filtered.target is None


def test_existing_motion_owner_limits_and_cancels_glance(monkeypatch) -> None:
    """Exercise the real control step without emitting a motor command."""
    robot = MagicMock()
    robot.get_current_head_pose.return_value = np.eye(4)
    robot.look_at_image.side_effect = lambda u, v, **kwargs: create_head_pose(
        yaw=0.9 if u > 300 else 0.0, degrees=False
    )
    config = TrackingSettings(settle_time=0)
    manager = MovementManager(robot, config)
    manager._handle_command("set_head_tracking", True, 4.0)
    lease = GlanceLease(4.01, 4.6)
    clock = [4.0]
    monkeypatch.setattr("reachy_mini_conversation_app.moves.time.monotonic", lambda: clock[0])
    manager._now = lambda: clock[0]
    previous_velocity = 0.0
    primary = (1, 200.0, 200.0)
    side = (2, 400.0, 200.0)
    tick_s = 1 / 60
    for tick in range(54):
        now = clock[0] = 4.0 + tick * tick_s
        if 4.01 <= now < 4.4:
            manager.update_tracking_faces([side], now, preferred_person=2, group_glance=lease)
        elif now >= 4.4:
            if tick == 24:
                manager.cancel_group_glance()
                manager.update_tracking_faces([side], now, preferred_person=2, group_glance=lease)
                assert manager._tracking_observation is None
            manager.update_tracking_faces([primary], now, preferred_person=1)
        pose = manager._apply_head_tracking(manager._get_primary_pose(now), now)
        velocity = manager._tracking_yaw.velocity
        assert abs(velocity) <= config.max_speed + 1e-8
        assert abs(velocity - previous_velocity) <= config.max_acceleration * tick_s + 1e-8
        assert abs(manager._tracking_yaw.position) <= config.yaw_limit
        assert pose[2] == pytest.approx(0)
        previous_velocity = velocity
    assert manager._tracking_applied_person == 1
    robot.set_target.assert_not_called()
    robot.goto_target.assert_not_called()


def test_parcs_replay_handoffs_occlusion_and_glance_return() -> None:
    """The same adapter selects the simulated conversation's physical proposals."""
    rows = run_demo()
    by_time = {row["t"]: row for row in rows}
    for now, visitor in ((5.0, 1), (10.0, 2), (15.0, 3)):
        assert by_time[now]["gaze"]["adapter_target"] == visitor
    lost = next(row for row in rows if row["gaze"]["adapter_reason"] == "no_fresh_primary" and 10.6 <= row["t"] < 10.9)
    assert lost["gaze"]["primary"] == 2 and lost["gaze"]["adapter_target"] is None
    glanced = next(row for row in rows if row["gaze"]["adapter_reason"] == "engaged_glance")
    assert glanced["gaze"]["adapter_target"] != glanced["gaze"]["primary"]
    assert by_time[20.0]["gaze"]["adapter_target"] == glanced["gaze"]["primary"]
    assert all(not row["gaze"]["movement_eligible"] for row in rows)


def test_glance_deadline_and_gesture_priority_without_a_new_frame(monkeypatch) -> None:
    """An expired lease cannot continue even if its last camera observation is fresh."""
    robot = MagicMock()
    robot.get_current_head_pose.return_value = np.eye(4)
    robot.look_at_image.return_value = create_head_pose(yaw=0.5, degrees=False)
    manager = MovementManager(robot, TrackingSettings(settle_time=0))
    manager._handle_command("set_head_tracking", True, 4.0)
    now = [4.59]
    monkeypatch.setattr("reachy_mini_conversation_app.moves.time.monotonic", lambda: now[0])
    manager._now = lambda: now[0]
    side = (2, 400.0, 200.0)
    lease = GlanceLease(4.1, 4.6)
    manager.update_tracking_faces([side], now[0], preferred_person=2, group_glance=lease)
    manager._apply_head_tracking(manager._get_primary_pose(now[0]), now[0])
    assert manager._gaze_mode == "tracking"
    now[0] = 4.61
    manager._apply_head_tracking(manager._get_primary_pose(now[0]), now[0])
    assert manager._gaze_mode == "holding"
    manager.state.current_move = MagicMock()
    manager.update_tracking_faces([side], now[0], preferred_person=2, group_glance=GlanceLease(4.61, 5.0))
    assert manager._group_glance == lease
    robot.set_target.assert_not_called()


def test_speaker_face_and_group_arrival_use_distinct_fresh_aims():
    """Speaker-face and group-arrival selections resolve to distinct fresh aims."""
    from reachy_mini_conversation_app.attention.group_gaze import GroupGazeSelection, selected_face_aim

    faces = {1: (1, 120.0, 100.0), 2: (2, 400.0, 160.0)}
    assert selected_face_aim(GroupGazeSelection(True, 1, "primary"), faces) == faces[1]
    assert selected_face_aim(GroupGazeSelection(True, 1, "arrival_group_center"), faces) == (1, 260.0, 130.0)
    assert selected_face_aim(GroupGazeSelection(True, 3, "primary"), faces) is None


def test_voice_mode_waits_for_speaker_instead_of_following_single_visible_face():
    """Voice mode waits for a supported speaker face instead of following a single visible face."""
    from dataclasses import replace

    decision = _decision(primary=1, glance=None, mode="single_person", reason="available_participant")
    still = select_group_gaze(decision, {1}, {1}, now=4, enabled=True, allow_single=True, require_speech_face=True)
    assert still.owns_gaze and still.target is None
    assert still.reason == "waiting_for_supported_speaker_face"
    engaged = replace(decision, speech_aim_track_id=1)
    match = select_group_gaze(engaged, {1}, {1}, now=4, enabled=True, allow_single=True, require_speech_face=True)
    assert match.target == 1
    unavailable = select_group_gaze(
        engaged, {2}, {2}, now=4, enabled=True, allow_single=True, require_speech_face=True
    )
    assert unavailable.owns_gaze and unavailable.target is None


def test_group_selector_keeps_audio_orientation_separate_from_face_target():
    """The group selector keeps audio orientation separate from the face target."""
    from dataclasses import replace

    decision = replace(
        _decision(primary=None, glance=None),
        observation_at=4,
        audio_orientation_yaw_rad=0.2,
        interaction_state="AUDIO_SEEK",
    )
    options = {"enabled": True, "allow_single": True, "require_speech_face": True, "allow_audio_orientation": True}
    staged = select_group_gaze(decision, set(), set(), now=4.1, **options)
    assert staged.owns_gaze and staged.target is None and staged.orientation_yaw_rad == 0.2
    assert select_group_gaze(decision, set(), set(), now=4.7, **options).orientation_yaw_rad is None
    bystander = select_group_gaze(decision, {3}, {3}, now=4.1, **options)
    assert bystander.target is None and bystander.orientation_yaw_rad == 0.2
    acquired = replace(
        decision,
        primary=3,
        speech_aim_track_id=3,
        interaction_state="SPEAKER_ATTENTION",
        audio_orientation_yaw_rad=None,
    )
    result = select_group_gaze(acquired, {3}, {3}, now=4.1, **options)
    assert result.target == 3 and result.orientation_yaw_rad is None
