"""Operator decision 2026-12-07: turn to the best-guess bearing without acoustic evidence checks."""

import math
from types import SimpleNamespace

from reachy_mini_conversation_app.attention.voice_orient_policy import evaluate_motor_evidence


def _weak_event():
    return SimpleNamespace(
        target_kind="offscreen_voice",
        reason="weak_interval_doa",
        correlation_reason="without_speech_flag",
        doa_fresh_for_speech=False,
        speech_detected_doa=False,
        doa_angle_rad=math.radians(40),
        doa_sample_count=1,
        speech_sample_count=0,
        doa_angle_span_rad=1.2,
    )


def test_weak_bearing_is_rejected_by_default(monkeypatch):
    """A weak bearing is rejected by default."""
    monkeypatch.delenv("REACHY_MINI_VOICE_NO_HESITATION", raising=False)
    assert not evaluate_motor_evidence(_weak_event())["accepted"]


def test_no_hesitation_takes_the_best_guess(monkeypatch):
    """No-hesitation mode accepts the best-guess bearing."""
    monkeypatch.setenv("REACHY_MINI_VOICE_NO_HESITATION", "1")
    verdict = evaluate_motor_evidence(_weak_event())
    assert verdict["accepted"] and verdict["decision"] == "accept_best_guess_no_hesitation"


def test_no_hesitation_still_needs_some_direction(monkeypatch):
    """No-hesitation mode still needs some direction."""
    monkeypatch.setenv("REACHY_MINI_VOICE_NO_HESITATION", "1")
    event = _weak_event()
    event.doa_angle_rad = None
    assert not evaluate_motor_evidence(event)["accepted"]
