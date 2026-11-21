"""Hardware-free voice-orient safety policy tests."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from reachy_mini_conversation_app.attention.voice_orient_policy import (
    evaluate_motor_evidence,
    plan_clamped_voice_yaw,
    voice_orient_max_step_rad,
    wrap_pi,
)


def test_max_step_default_about_fifteen_degrees(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("REACHY_MINI_VOICE_ORIENT_MAX_STEP_DEG", raising=False)
    assert voice_orient_max_step_rad() == pytest.approx(math.radians(15), abs=1e-6)


def test_reject_weak_interval_doa() -> None:
    event = SimpleNamespace(
        target_kind="offscreen_voice",
        reason="wake_phrase+weak_interval_doa",
        correlation_reason="doa_angle_in_interval_without_speech_flag",
        doa_fresh_for_speech=False,
        speech_detected_doa=False,
        doa_angle_rad=3.142,
        doa_sample_count=5,
        speech_sample_count=0,
        doa_angle_span_rad=0.1,
    )
    ev = evaluate_motor_evidence(event)
    assert ev["accepted"] is False
    assert ev["decision"] == "reject_weak_interval_doa"
    assert ev["raw_doa_rad"] == pytest.approx(3.142)


def test_accept_speech_correlated_fresh() -> None:
    event = SimpleNamespace(
        target_kind="offscreen_voice",
        reason="wake_phrase+speech_interval_doa+offscreen",
        correlation_reason="doa_matched_speech_interval",
        doa_fresh_for_speech=True,
        speech_detected_doa=True,
        doa_angle_rad=3.0,
        doa_sample_count=6,
        speech_sample_count=4,
        doa_angle_span_rad=0.2,
    )
    ev = evaluate_motor_evidence(event)
    assert ev["accepted"] is True
    assert ev["decision"] == "accept_speech_correlated"


def test_reject_visible_face_uses_face_follow() -> None:
    event = SimpleNamespace(
        target_kind="visible_face",
        reason="wake_phrase+speech_interval_doa+visible_face",
        correlation_reason="doa_matched_speech_interval",
        doa_fresh_for_speech=True,
        speech_detected_doa=True,
        doa_angle_rad=1.1,
        doa_sample_count=4,
        speech_sample_count=3,
        doa_angle_span_rad=0.1,
    )
    assert evaluate_motor_evidence(event)["decision"] == "reject_not_offscreen"


def test_reject_inconsistent_span() -> None:
    event = SimpleNamespace(
        target_kind="offscreen_voice",
        reason="wake_phrase+speech_interval_doa+offscreen",
        correlation_reason="doa_matched_speech_interval",
        doa_fresh_for_speech=True,
        speech_detected_doa=True,
        doa_angle_rad=2.0,
        doa_sample_count=5,
        speech_sample_count=5,
        doa_angle_span_rad=1.2,
    )
    assert evaluate_motor_evidence(event)["decision"] == "reject_inconsistent_doa_span"


def test_right_90_proposed_clamps_to_15_step_from_center() -> None:
    plan = plan_clamped_voice_yaw(
        current_yaw_rad=0.0,
        proposed_world_yaw_rad=-math.pi / 2,
        max_step_rad=math.radians(15),
        yaw_limit_rad=0.85,
    )
    assert plan["ok"] is True
    assert plan["clamped_to_step"] is True
    assert plan["step_deg"] == pytest.approx(-15.0, abs=0.05)
    assert plan["commanded_yaw_rad"] == pytest.approx(-math.radians(15), abs=1e-4)
    # Still inside hardware yaw limit.
    assert abs(plan["commanded_yaw_rad"]) < 0.85


def test_yaw_limit_still_enforced_after_step() -> None:
    # Current already near limit; proposed further right must not exceed 0.85.
    plan = plan_clamped_voice_yaw(
        current_yaw_rad=-0.80,
        proposed_world_yaw_rad=-math.pi / 2,
        max_step_rad=math.radians(15),
        yaw_limit_rad=0.85,
    )
    assert plan["commanded_yaw_rad"] == pytest.approx(-0.85, abs=1e-6)
    assert plan["clamped_to_limit"] is True


def test_wrap_pi_signed() -> None:
    assert wrap_pi(math.pi + 0.1) == pytest.approx(-math.pi + 0.1, abs=1e-6)
