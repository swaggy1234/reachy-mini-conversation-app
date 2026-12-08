"""Attention policy modes: hybrid stays disabled pending validation (operator 2026-12-08)."""

import json
import time

from reachy_mini_conversation_app.attention import policy_mode


def test_default_is_rule(monkeypatch) -> None:
    """Without the env var the rule policy owns gaze."""
    monkeypatch.delenv("REACHY_MINI_ATTENTION_POLICY", raising=False)
    mode = policy_mode.resolve()
    assert mode.effective == "rule" and not mode.learned_controls_motion


def test_shadow_is_allowed_and_never_controls_motion() -> None:
    """Shadow mode observes only."""
    mode = policy_mode.resolve("shadow")
    assert mode.effective == "shadow" and not mode.learned_controls_motion


def test_hybrid_and_unknown_fall_back_to_rule() -> None:
    """Hybrid is refused until validated and approved."""
    hybrid = policy_mode.resolve("hybrid")
    assert hybrid.requested == "hybrid" and hybrid.effective == "rule"
    assert "pending validation" in (hybrid.reason or "")
    assert policy_mode.resolve("neural-yolo").effective == "rule"


def test_neural_status_reads_the_shadow_file(tmp_path) -> None:
    """The dashboard status reads the shadow file and never enables control."""
    path = tmp_path / "status.json"
    assert policy_mode.neural_status(path=path)["shadow_error"] == "shadow process not running"
    path.write_text(json.dumps({"written_at": time.time(), "rule": "Crowd pan", "models": {}}))
    status = policy_mode.neural_status(policy_mode.resolve("hybrid"), path=path)
    assert status["shadow"]["rule"] == "Crowd pan" and not status["shadow"]["stale"]
    assert status["learned_controls_motion"] is False and status["hybrid_enabled"] is False
    assert status["policy_mode"]["effective"] == "rule"
